import json
from datetime import datetime
from decimal import Decimal

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from backend.app.analytics import claude, jobs, sealed, worker
from backend.app.analytics import router as analytics_router
from backend.app.services.database import get_db

LICENCE_KEY = "czg_test_mana_example"
LICENCE = {
    "client_id": "c1",
    "site_id": "s1",
    "subscription_id": "sub1",
    "product_code": "magento_analytics",
    "platform": "magento",
    "key_owner": "czargroup",
    "license_key": LICENCE_KEY,
}
PAYLOAD = {"facts": [{"id": "a"}]}
URL = "/api/magento/analytics/jobs"
AUTH = {"Authorization": "Bearer good"}


def body(payload=PAYLOAD, kind="check", key=LICENCE_KEY):
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return {"kind": kind, "payload_encrypted": sealed.seal(text, key)}


def stored_job(status, result=None, error=None):
    return {
        "job_id": "j1",
        "kind": "check",
        "prompt_version": "check-1",
        "status": status,
        "result": result,
        "error": error,
        "error_detail": None,
        "model": "claude-opus-5-5",
        "input_tokens": 10,
        "output_tokens": 5,
        "cost": Decimal("0.000140"),
        "created_at": datetime(2026, 12, 14, 9, 0, 0),
        "started_at": None,
        "finished_at": datetime(2026, 12, 14, 9, 1, 0),
        "collected_at": None,
    }


@pytest.fixture
def env(monkeypatch):
    state = {"auth": [], "created": [], "processed": [], "counts": (0, 0), "job": None, "collect": False}

    def authorize(**kwargs):
        state["auth"].append(kwargs)
        if kwargs.get("authorization") != "Bearer good":
            raise HTTPException(status_code=401, detail="Missing Authorization header")
        return dict(LICENCE)

    monkeypatch.setattr(analytics_router, "authorize_request", authorize)
    monkeypatch.setattr(claude, "is_configured", lambda: True)
    monkeypatch.setattr(jobs, "expire_stale", lambda db: 0)
    monkeypatch.setattr(jobs, "purge", lambda db: None)
    monkeypatch.setattr(jobs, "counts", lambda db, client_id: state["counts"])
    monkeypatch.setattr(jobs, "create", lambda db, tenant, kind, version: state["created"].append((tenant, kind, version)) or "j1")
    monkeypatch.setattr(jobs, "get", lambda db, job_id, client_id: state["job"] if client_id == "c1" and job_id == "j1" else None)
    monkeypatch.setattr(jobs, "collect", lambda db, job_id, client_id: state["collect"])
    monkeypatch.setattr(worker, "process", lambda job_id, payload, license_key: state["processed"].append((job_id, payload, license_key)))

    app = FastAPI()
    app.include_router(analytics_router.router, prefix="/api")
    app.dependency_overrides[get_db] = lambda: object()
    state["client"] = TestClient(app)
    return state


def post(env, request_body=None, headers=AUTH):
    return env["client"].post(URL, json=request_body if request_body is not None else body(), headers=headers)


def test_submit_opens_the_fact_sheet_and_hands_it_to_the_worker(env):
    reply = post(env)
    assert reply.status_code == 202
    assert reply.json() == {"job_id": "j1", "status": "queued"}
    tenant, kind, version = env["created"][0]
    assert tenant["subscription_id"] == "sub1" and "license_key" not in tenant
    assert (kind, version) == ("check", "check-1")
    assert env["processed"] == [("j1", PAYLOAD, LICENCE_KEY)]
    assert env["auth"][0]["allowed_products"] == "magento_analytics"


def test_submit_needs_a_licence(env):
    assert post(env, headers={}).status_code == 401
    assert not env["created"]


@pytest.mark.parametrize(
    "request_body, status",
    [
        (body(kind="rewrite"), 400),
        (body(key="another licence"), 422),
        ({"kind": "check", "payload_encrypted": "not base64 !!"}, 422),
        (body(payload="not json"), 422),
        (body(payload=[1, 2]), 422),
        (body(payload={"facts": []}), 422),
        (body(payload={"facts": [{"id": "a", "value": "x" * (analytics_router.MAX_PAYLOAD_BYTES + 10)}]}), 413),
        ({"kind": "check", "payload_encrypted": "A" * (analytics_router.MAX_SEALED_CHARS + 1)}, 413),
        ({"kind": "check", "payload": PAYLOAD}, 422),
    ],
)
def test_submit_rejects_bad_requests(env, request_body, status):
    assert post(env, request_body).status_code == status
    assert not env["created"]


def test_submit_refuses_when_not_configured(env, monkeypatch):
    monkeypatch.setattr(claude, "is_configured", lambda: False)
    assert post(env).status_code == 503


@pytest.mark.parametrize("counts", [(jobs.MAX_OPEN_JOBS, 0), (0, jobs.MAX_JOBS_PER_DAY)])
def test_submit_limits_jobs_per_store(env, counts):
    env["counts"] = counts
    assert post(env).status_code == 429


def test_get_returns_the_sealed_result_only_when_done(env):
    blob = sealed.seal('{"fact_count":1,"sample_fact_ids":["a"]}', LICENCE_KEY)
    env["job"] = stored_job("done", result=blob)
    reply = env["client"].get(f"{URL}/j1", headers=AUTH).json()
    assert reply["status"] == "done"
    assert reply["result_encrypted"] == blob and "result" not in reply
    assert json.loads(sealed.open_sealed(reply["result_encrypted"], LICENCE_KEY)) == {"fact_count": 1, "sample_fact_ids": ["a"]}
    assert reply["usage"] == {"input_tokens": 10, "output_tokens": 5, "cost_usd": "0.000140"}
    assert reply["finished_at"] == "2026-12-14T09:01:00Z"

    env["job"] = stored_job("failed", error="refused")
    reply = env["client"].get(f"{URL}/j1", headers=AUTH).json()
    assert reply["error"] == "refused" and "result_encrypted" not in reply


def test_get_hides_other_stores_jobs(env):
    env["job"] = stored_job("done", result="x")
    assert env["client"].get(f"{URL}/other", headers=AUTH).status_code == 404


def test_collected_clears_a_done_job_and_refuses_others(env):
    env["collect"] = True
    reply = env["client"].post(f"{URL}/j1/collected", headers=AUTH)
    assert reply.json() == {"job_id": "j1", "status": "collected"}

    env["collect"] = False
    env["job"] = stored_job("running")
    assert env["client"].post(f"{URL}/j1/collected", headers=AUTH).status_code == 409
    env["job"] = None
    assert env["client"].post(f"{URL}/j1/collected", headers=AUTH).status_code == 404
