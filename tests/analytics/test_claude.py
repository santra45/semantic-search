import json
from decimal import Decimal
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from backend.app import config
from backend.app.analytics import claude, kinds

PAYLOAD = {"facts": [{"id": "a"}, {"id": "b"}]}
REQUEST = httpx.Request("POST", "https://api.anthropic.com/v1/messages")


class FakeClient:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


def response(text=None, stop_reason="end_turn", model="claude-opus-5-5", input_tokens=1000, output_tokens=500, category=None):
    content = [SimpleNamespace(type="thinking", thinking="")]
    if text is not None:
        content.append(SimpleNamespace(type="text", text=text))
    return SimpleNamespace(
        model=model,
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
        stop_reason=stop_reason,
        stop_details=SimpleNamespace(category=category) if category else None,
        content=content,
        _request_id="req_test",
    )


@pytest.fixture(autouse=True)
def model(monkeypatch):
    monkeypatch.setattr(config, "ANALYTICS_MODEL", "claude-opus-5-5")


def test_request_uses_structured_output_effort_and_fallback():
    client = FakeClient(response(json.dumps({"fact_count": 2, "sample_fact_ids": ["a"]})))
    outcome = claude.run(kinds.CHECK, PAYLOAD, client=client)
    call = client.calls[0]
    assert outcome.error is None
    assert outcome.data == {"fact_count": 2, "sample_fact_ids": ["a"]}
    assert call["model"] == "claude-opus-5-5"
    assert call["output_config"]["effort"] == "low"
    assert call["output_config"]["format"] == {"type": "json_schema", "schema": kinds.CHECK.schema}
    assert call["betas"] == [claude.FALLBACK_BETA]
    assert call["fallbacks"] == "default"
    assert call["messages"][0]["content"] == kinds.fact_sheet_message(PAYLOAD)
    assert "thinking" not in call and "temperature" not in call


def test_cost_follows_the_model_that_served():
    outcome = claude.run(kinds.CHECK, PAYLOAD, client=FakeClient(response("{}", input_tokens=1_000_000, output_tokens=1_000_000)))
    assert outcome.input_cost == Decimal(4)
    assert outcome.output_cost == Decimal(20)
    fallback = claude.run(kinds.CHECK, PAYLOAD, client=FakeClient(response("{}", model="claude-opus-4-8", input_tokens=1_000_000, output_tokens=0)))
    assert fallback.model == "claude-opus-4-8"
    assert fallback.input_cost == Decimal(5)


@pytest.mark.parametrize(
    "fake, error",
    [
        (response(stop_reason="refusal", category="cyber"), "refused"),
        (response('{"fact_count":', stop_reason="max_tokens"), "truncated"),
        (response(None), "invalid_output"),
        (response("not json"), "invalid_output"),
        (response("[1, 2]"), "invalid_output"),
    ],
)
def test_bad_answers_become_errors_but_keep_usage(fake, error):
    outcome = claude.run(kinds.CHECK, PAYLOAD, client=FakeClient(fake))
    assert outcome.error == error
    assert outcome.data is None
    assert outcome.billed


@pytest.mark.parametrize(
    "exc, error",
    [
        (anthropic.RateLimitError("slow down", response=httpx.Response(429, request=REQUEST), body=None), "rate_limited"),
        (anthropic.AuthenticationError("bad key", response=httpx.Response(401, request=REQUEST), body=None), "authentication"),
        (anthropic.BadRequestError("bad", response=httpx.Response(400, request=REQUEST), body=None), "bad_request"),
        (anthropic.InternalServerError("boom", response=httpx.Response(500, request=REQUEST), body=None), "api_error"),
        (anthropic.APIConnectionError(request=REQUEST), "connection"),
    ],
)
def test_api_errors_map_to_codes_without_usage(exc, error):
    outcome = claude.run(kinds.CHECK, PAYLOAD, client=FakeClient(error=exc))
    assert outcome.error == error
    assert not outcome.billed


def test_missing_key_is_not_configured(monkeypatch):
    monkeypatch.setattr(config, "ANALYTICS_ANTHROPIC_API_KEY", "")
    assert not claude.is_configured()
    assert claude.run(kinds.CHECK, PAYLOAD).error == "not_configured"


def test_fact_sheets_never_reach_the_sdk_debug_log(caplog):
    import logging

    claude.guard_sdk_logs()
    claude.guard_sdk_logs()
    sdk = logging.getLogger("anthropic._base_client")
    assert sum(isinstance(f, claude.DropFactSheets) for f in sdk.filters) == 1
    with caplog.at_level(logging.DEBUG):
        sdk.debug("Request options: %s", {"json_data": {"messages": [{"content": kinds.fact_sheet_message(PAYLOAD)}]}})
        sdk.debug("Request options: %s", {"json_data": {"messages": [{"content": "a chatbot question"}]}})
    messages = [record.getMessage() for record in caplog.records]
    assert not any(claude.FACT_SHEET_MARK in message for message in messages)
    assert any("a chatbot question" in message for message in messages)
