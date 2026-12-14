import json
from typing import Any, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.app.analytics import claude, jobs, kinds, sealed, worker
from backend.app.services.database import get_db
from backend.app.services.request_auth import authorize_request

PRODUCT_CODE = "magento_analytics"
MAX_PAYLOAD_BYTES = 2_000_000
MAX_SEALED_CHARS = 2_800_000

router = APIRouter(prefix="/magento/analytics", tags=["analytics"])


class JobRequest(BaseModel):
    kind: str
    payload_encrypted: str
    license_key: Optional[str] = None


def _authorize(request: Request, db: Session, authorization: Optional[str], x_api_key: Optional[str], license_key: Optional[str]) -> dict:
    return authorize_request(
        request=request,
        db=db,
        authorization=authorization,
        x_api_key=x_api_key,
        request_license=license_key,
        allowed_products=PRODUCT_CODE,
    )


def _iso(value: Any) -> Optional[str]:
    return value.isoformat() + "Z" if value is not None else None


def _open_payload(blob: str, license_key: str) -> dict:
    if len(blob) > MAX_SEALED_CHARS:
        raise HTTPException(status_code=413, detail="The fact sheet is too large.")
    plaintext = sealed.open_sealed(blob, license_key)
    if plaintext is None:
        raise HTTPException(status_code=422, detail="The fact sheet could not be decrypted with this licence key.")
    if len(plaintext.encode("utf-8")) > MAX_PAYLOAD_BYTES:
        raise HTTPException(status_code=413, detail="The fact sheet is too large.")
    try:
        payload = json.loads(plaintext)
    except json.JSONDecodeError:
        raise HTTPException(status_code=422, detail="The fact sheet is not valid JSON.")
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="The fact sheet must be a JSON object.")
    return payload


def _job_view(job: dict) -> dict:
    view = {
        "job_id": job["job_id"],
        "kind": job["kind"],
        "prompt_version": job["prompt_version"],
        "status": job["status"],
        "model": job["model"],
        "usage": {
            "input_tokens": int(job["input_tokens"] or 0),
            "output_tokens": int(job["output_tokens"] or 0),
            "cost_usd": str(job["cost"] or 0),
        },
        "created_at": _iso(job["created_at"]),
        "finished_at": _iso(job["finished_at"]),
    }
    if job["status"] == jobs.STATUS_DONE and job["result"]:
        view["result_encrypted"] = job["result"]
    if job["status"] == jobs.STATUS_FAILED:
        view["error"] = job["error"]
        view["error_detail"] = job["error_detail"]
    return view


@router.post("/jobs", status_code=202)
def submit_job(
    req: JobRequest,
    request: Request,
    background: BackgroundTasks,
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    db: Session = Depends(get_db),
) -> dict:
    license_data = _authorize(request, db, authorization, x_api_key, req.license_key)
    license_key = str(license_data.get("license_key") or "")

    kind = kinds.get_kind(req.kind)
    if kind is None:
        raise HTTPException(status_code=400, detail=f"Unknown job kind: {req.kind[:40]}")
    if not claude.is_configured():
        raise HTTPException(status_code=503, detail="AI analytics is not configured on this server.")

    payload = _open_payload(req.payload_encrypted, license_key)
    try:
        kind.validate_payload(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    jobs.expire_stale(db)
    jobs.purge(db)
    tenant = jobs.tenant_from(license_data)
    open_jobs, today = jobs.counts(db, tenant["client_id"])
    if open_jobs >= jobs.MAX_OPEN_JOBS or today >= jobs.MAX_JOBS_PER_DAY:
        raise HTTPException(status_code=429, detail="Too many analytics jobs for this store right now.")

    job_id = jobs.create(db, tenant, kind.code, kind.prompt_version)
    background.add_task(worker.process, job_id, payload, license_key)
    return {"job_id": job_id, "status": jobs.STATUS_QUEUED}


@router.get("/jobs/{job_id}")
def get_job(
    job_id: str,
    request: Request,
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    db: Session = Depends(get_db),
) -> dict:
    license_data = _authorize(request, db, authorization, x_api_key, None)
    jobs.expire_stale(db)
    job = jobs.get(db, job_id, str(license_data["client_id"]))
    if job is None:
        raise HTTPException(status_code=404, detail="No such job.")
    return _job_view(job)


@router.post("/jobs/{job_id}/collected")
def mark_collected(
    job_id: str,
    request: Request,
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    db: Session = Depends(get_db),
) -> dict:
    license_data = _authorize(request, db, authorization, x_api_key, None)
    client_id = str(license_data["client_id"])
    if jobs.collect(db, job_id, client_id):
        return {"job_id": job_id, "status": jobs.STATUS_COLLECTED}
    job = jobs.get(db, job_id, client_id)
    if job is None:
        raise HTTPException(status_code=404, detail="No such job.")
    raise HTTPException(status_code=409, detail=f"The job is {job['status']}, not done.")
