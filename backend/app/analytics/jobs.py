import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

TENANT_FIELDS = ("client_id", "site_id", "subscription_id", "product_code", "platform", "key_owner")

STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_FAILED = "failed"
STATUS_COLLECTED = "collected"

STALE_MINUTES = 20
RESULT_DAYS = 7
KEEP_DAYS = 90
MAX_OPEN_JOBS = 3
MAX_JOBS_PER_DAY = 50
ERROR_DETAIL_LIMIT = 255


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def tenant_from(license_data: dict) -> dict:
    return {name: (str(license_data[name]) if license_data.get(name) else None) for name in TENANT_FIELDS}


def is_tenant_complete(tenant: dict) -> bool:
    return all(tenant.get(name) for name in TENANT_FIELDS)


def create(db: Session, tenant: dict, kind: str, prompt_version: str, payload_json: str) -> str:
    job_id = str(uuid.uuid4())
    db.execute(
        text(
            "INSERT INTO analytics_jobs (job_id, client_id, site_id, subscription_id, product_code, platform, "
            "key_owner, kind, prompt_version, status, payload, created_at) VALUES (:job_id, :client_id, :site_id, "
            ":subscription_id, :product_code, :platform, :key_owner, :kind, :prompt_version, :status, :payload, :now)"
        ),
        {
            **tenant,
            "job_id": job_id,
            "kind": kind,
            "prompt_version": prompt_version,
            "status": STATUS_QUEUED,
            "payload": payload_json,
            "now": utcnow(),
        },
    )
    db.commit()
    return job_id


def counts(db: Session, client_id: str) -> tuple:
    row = db.execute(
        text(
            "SELECT SUM(status IN ('queued', 'running')) AS open_jobs, SUM(created_at >= :day) AS today "
            "FROM analytics_jobs WHERE client_id = :client_id"
        ),
        {"client_id": client_id, "day": utcnow() - timedelta(days=1)},
    ).mappings().first()
    return int((row or {}).get("open_jobs") or 0), int((row or {}).get("today") or 0)


def expire_stale(db: Session) -> int:
    cutoff = utcnow() - timedelta(minutes=STALE_MINUTES)
    result = db.execute(
        text(
            "UPDATE analytics_jobs SET status = 'failed', error = 'interrupted', payload = NULL, finished_at = :now "
            "WHERE (status = 'queued' AND created_at < :cutoff) OR (status = 'running' AND started_at < :cutoff)"
        ),
        {"now": utcnow(), "cutoff": cutoff},
    )
    db.commit()
    return result.rowcount


def purge(db: Session) -> None:
    now = utcnow()
    db.execute(
        text("UPDATE analytics_jobs SET result = NULL WHERE result IS NOT NULL AND finished_at < :cutoff"),
        {"cutoff": now - timedelta(days=RESULT_DAYS)},
    )
    db.execute(
        text("DELETE FROM analytics_jobs WHERE created_at < :cutoff"),
        {"cutoff": now - timedelta(days=KEEP_DAYS)},
    )
    db.commit()


def claim(db: Session, job_id: str) -> Optional[dict]:
    result = db.execute(
        text("UPDATE analytics_jobs SET status = 'running', started_at = :now WHERE job_id = :job_id AND status = 'queued'"),
        {"job_id": job_id, "now": utcnow()},
    )
    db.commit()
    if result.rowcount != 1:
        return None
    row = db.execute(
        text(
            "SELECT job_id, kind, payload, client_id, site_id, subscription_id, product_code, platform, key_owner "
            "FROM analytics_jobs WHERE job_id = :job_id"
        ),
        {"job_id": job_id},
    ).mappings().first()
    return dict(row) if row else None


def _usage_values(model: Optional[str], input_tokens: int, output_tokens: int, cost: Decimal) -> dict:
    return {"model": model, "input_tokens": input_tokens, "output_tokens": output_tokens, "cost": cost}


def finish(db: Session, job_id: str, result_json: str, model: str, input_tokens: int, output_tokens: int, cost: Decimal) -> None:
    db.execute(
        text(
            "UPDATE analytics_jobs SET status = 'done', result = :result, payload = NULL, model = :model, "
            "input_tokens = :input_tokens, output_tokens = :output_tokens, cost = :cost, finished_at = :now "
            "WHERE job_id = :job_id"
        ),
        {"job_id": job_id, "result": result_json, "now": utcnow(), **_usage_values(model, input_tokens, output_tokens, cost)},
    )
    db.commit()


def fail(
    db: Session,
    job_id: str,
    error: str,
    detail: str = "",
    model: Optional[str] = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cost: Decimal = Decimal(0),
) -> None:
    db.execute(
        text(
            "UPDATE analytics_jobs SET status = 'failed', error = :error, error_detail = :detail, payload = NULL, "
            "model = :model, input_tokens = :input_tokens, output_tokens = :output_tokens, cost = :cost, "
            "finished_at = :now WHERE job_id = :job_id"
        ),
        {
            "job_id": job_id,
            "error": error,
            "detail": (detail or "")[:ERROR_DETAIL_LIMIT] or None,
            "now": utcnow(),
            **_usage_values(model, input_tokens, output_tokens, cost),
        },
    )
    db.commit()


def get(db: Session, job_id: str, client_id: str) -> Optional[dict]:
    row = db.execute(
        text(
            "SELECT job_id, kind, prompt_version, status, result, error, error_detail, model, input_tokens, "
            "output_tokens, cost, created_at, started_at, finished_at, collected_at "
            "FROM analytics_jobs WHERE job_id = :job_id AND client_id = :client_id"
        ),
        {"job_id": job_id, "client_id": client_id},
    ).mappings().first()
    return dict(row) if row else None


def collect(db: Session, job_id: str, client_id: str) -> bool:
    result = db.execute(
        text(
            "UPDATE analytics_jobs SET status = 'collected', result = NULL, collected_at = :now "
            "WHERE job_id = :job_id AND client_id = :client_id AND status = 'done'"
        ),
        {"job_id": job_id, "client_id": client_id, "now": utcnow()},
    )
    db.commit()
    return result.rowcount == 1
