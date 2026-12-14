import json
import logging
from typing import Callable, Optional

from backend.app.analytics import claude, jobs, kinds
from backend.app.services import usage_service
from backend.app.services.database import SessionLocal

logger = logging.getLogger("analytics")

USAGE_KIND = usage_service.KIND_SERVE
PROVIDER = "anthropic"


def _record_usage(job: dict, outcome: claude.Outcome) -> None:
    tenant = {name: job.get(name) for name in jobs.TENANT_FIELDS}
    if not jobs.is_tenant_complete(tenant):
        logger.info("analytics: job %s spent %s+%s tokens on a key without a v2 tenant; no usage row", job["job_id"], outcome.input_tokens, outcome.output_tokens)
        return
    usage_service.track(
        f"analytics_{job['kind']}",
        PROVIDER,
        outcome.model,
        outcome.input_tokens,
        outcome.output_tokens,
        outcome.input_cost,
        outcome.output_cost,
        USAGE_KIND,
        ctx=tenant,
        billable=False,
    )


def process(job_id: str, session_factory: Callable = SessionLocal, client: Optional[object] = None) -> None:
    db = session_factory()
    try:
        job = jobs.claim(db, job_id)
        if job is None:
            return
        kind = kinds.get_kind(job["kind"])
        if kind is None:
            jobs.fail(db, job_id, "unknown_kind")
            return
        try:
            payload = json.loads(job["payload"] or "{}")
        except json.JSONDecodeError:
            jobs.fail(db, job_id, "bad_payload")
            return

        outcome = claude.run(kind, payload, client=client)
        if outcome.billed:
            _record_usage(job, outcome)
        cost = outcome.input_cost + outcome.output_cost

        if outcome.error is None:
            try:
                kind.validate_result(payload, outcome.data)
            except ValueError as exc:
                outcome.error = "invalid_output"
                outcome.detail = str(exc)

        if outcome.error is not None:
            logger.warning("analytics: job %s (%s) failed: %s %s request=%s", job_id, job["kind"], outcome.error, outcome.detail, outcome.request_id)
            jobs.fail(db, job_id, outcome.error, outcome.detail, outcome.model, outcome.input_tokens, outcome.output_tokens, cost)
            return

        jobs.finish(
            db,
            job_id,
            json.dumps(outcome.data, ensure_ascii=False, separators=(",", ":")),
            outcome.model,
            outcome.input_tokens,
            outcome.output_tokens,
            cost,
        )
        logger.info("analytics: job %s (%s) done on %s, %s+%s tokens, cost %s", job_id, job["kind"], outcome.model, outcome.input_tokens, outcome.output_tokens, cost)
    except Exception as exc:
        logger.error("analytics: job %s crashed: %s", job_id, type(exc).__name__)
        try:
            db.rollback()
            jobs.fail(db, job_id, "server_error", type(exc).__name__)
        except Exception:
            logger.error("analytics: job %s could not be marked failed", job_id)
    finally:
        db.close()
