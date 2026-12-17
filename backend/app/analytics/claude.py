import json
import logging
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Optional

import anthropic

from backend.app import config
from backend.app.analytics.job_kind import FACT_SHEET_MARK, JobKind

SDK_LOGGERS = ("anthropic", "anthropic._base_client")


class DropFactSheets(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:
            return False
        return FACT_SHEET_MARK not in message


def guard_sdk_logs() -> None:
    for name in SDK_LOGGERS:
        logger = logging.getLogger(name)
        if not any(isinstance(existing, DropFactSheets) for existing in logger.filters):
            logger.addFilter(DropFactSheets())


guard_sdk_logs()

FALLBACK_BETA = "server-side-fallback-2026-07-01"
REQUEST_TIMEOUT_SECONDS = 300.0
MAX_RETRIES = 2
MILLION = Decimal(1_000_000)
PRICES_PER_MILLION = {
    "claude-opus-5-5": (Decimal("4"), Decimal("20")),
    "claude-opus-5": (Decimal("5"), Decimal("25")),
    "claude-opus-4-8": (Decimal("5"), Decimal("25")),
    "claude-sonnet-5-5": (Decimal("2"), Decimal("10")),
    "claude-sonnet-5": (Decimal("2"), Decimal("10")),
    "claude-haiku-5-5": (Decimal("0.10"), Decimal("0.50")),
}
ERROR_TEXT_LIMIT = 200


@dataclass
class Outcome:
    model: str
    data: Optional[dict] = None
    error: Optional[str] = None
    detail: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    input_cost: Decimal = field(default_factory=Decimal)
    output_cost: Decimal = field(default_factory=Decimal)
    request_id: str = ""

    @property
    def billed(self) -> bool:
        return self.input_tokens > 0 or self.output_tokens > 0


def is_configured() -> bool:
    return bool(config.ANALYTICS_ANTHROPIC_API_KEY)


def make_client() -> anthropic.Anthropic:
    return anthropic.Anthropic(
        api_key=config.ANALYTICS_ANTHROPIC_API_KEY,
        timeout=REQUEST_TIMEOUT_SECONDS,
        max_retries=MAX_RETRIES,
    )


def price_for(model: str) -> tuple:
    return PRICES_PER_MILLION.get(model) or PRICES_PER_MILLION.get(config.ANALYTICS_MODEL) or (Decimal(0), Decimal(0))


def _brief(value: Any) -> str:
    return str(value)[:ERROR_TEXT_LIMIT]


def run(kind: JobKind, payload: dict, client: Optional[Any] = None) -> Outcome:
    model = config.ANALYTICS_MODEL
    if client is None:
        if not is_configured():
            return Outcome(model=model, error="not_configured")
        client = make_client()

    try:
        response = client.beta.messages.create(
            model=model,
            max_tokens=kind.max_tokens,
            betas=[FALLBACK_BETA],
            fallbacks="default",
            system=kind.system,
            output_config={
                "effort": kind.effort,
                "format": {"type": "json_schema", "schema": kind.schema_for(payload)},
            },
            messages=[{"role": "user", "content": kind.build_message(payload)}],
        )
    except anthropic.RateLimitError:
        return Outcome(model=model, error="rate_limited")
    except anthropic.AuthenticationError:
        return Outcome(model=model, error="authentication")
    except anthropic.PermissionDeniedError:
        return Outcome(model=model, error="permission")
    except anthropic.BadRequestError as exc:
        return Outcome(model=model, error="bad_request", detail=_brief(exc.message))
    except anthropic.APIStatusError as exc:
        return Outcome(model=model, error="api_error", detail=f"HTTP {exc.status_code}")
    except anthropic.APIConnectionError:
        return Outcome(model=model, error="connection")

    served = getattr(response, "model", None) or model
    usage = getattr(response, "usage", None)
    input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
    input_price, output_price = price_for(served)
    outcome = Outcome(
        model=served,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        input_cost=Decimal(input_tokens) * input_price / MILLION,
        output_cost=Decimal(output_tokens) * output_price / MILLION,
        request_id=str(getattr(response, "_request_id", "") or ""),
    )

    if response.stop_reason == "refusal":
        category = getattr(getattr(response, "stop_details", None), "category", None)
        outcome.error = "refused"
        outcome.detail = _brief(category or "")
        return outcome
    if response.stop_reason == "max_tokens":
        outcome.error = "truncated"
        return outcome

    text = next((block.text for block in response.content if getattr(block, "type", None) == "text"), None)
    if text is None:
        outcome.error = "invalid_output"
        outcome.detail = "no text block"
        return outcome
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        outcome.error = "invalid_output"
        outcome.detail = "not JSON"
        return outcome
    if not isinstance(data, dict):
        outcome.error = "invalid_output"
        outcome.detail = "not an object"
        return outcome

    outcome.data = data
    return outcome
