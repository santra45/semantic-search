import json
from decimal import Decimal

import pytest

from backend.app.analytics import claude, jobs, sealed, worker

TENANT = {
    "client_id": "c1",
    "site_id": "s1",
    "subscription_id": "sub1",
    "product_code": "magento_analytics",
    "platform": "magento",
    "key_owner": "czargroup",
}
PAYLOAD = {"facts": [{"id": "a"}, {"id": "b"}]}
LICENCE = "czg_test_mana_example"


class FakeSession:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True

    def rollback(self):
        pass


@pytest.fixture
def recorder(monkeypatch):
    calls = {"finish": [], "fail": [], "track": []}
    state = {"job": {"job_id": "j1", "kind": "check", **TENANT}}
    monkeypatch.setattr(jobs, "claim", lambda db, job_id: state["job"])
    monkeypatch.setattr(jobs, "finish", lambda db, job_id, *args: calls["finish"].append((job_id, args)))
    monkeypatch.setattr(jobs, "fail", lambda db, job_id, *args: calls["fail"].append((job_id, args)))
    monkeypatch.setattr(worker.usage_service, "track", lambda *args, **kwargs: calls["track"].append((args, kwargs)))
    calls["state"] = state
    return calls


def outcome(data=None, error=None, tokens=(100, 50)):
    return claude.Outcome(
        model="claude-opus-5-5",
        data=data,
        error=error,
        input_tokens=tokens[0],
        output_tokens=tokens[1],
        input_cost=Decimal("0.0004"),
        output_cost=Decimal("0.001"),
    )


def run(**kwargs):
    worker.process("j1", PAYLOAD, LICENCE, **kwargs)


def test_a_good_answer_is_stored_sealed_and_usage_recorded(recorder, monkeypatch):
    seen = {}
    monkeypatch.setattr(claude, "run", lambda kind, payload, client=None: seen.update(payload=payload) or outcome({"fact_count": 2, "sample_fact_ids": ["a"]}))
    session = FakeSession()
    run(session_factory=lambda: session)
    assert session.closed
    assert seen["payload"] == PAYLOAD
    assert not recorder["fail"]
    job_id, (sealed_result, model, input_tokens, output_tokens, cost) = recorder["finish"][0]
    assert "fact_count" not in sealed_result
    assert json.loads(sealed.open_sealed(sealed_result, LICENCE)) == {"fact_count": 2, "sample_fact_ids": ["a"]}
    assert (model, input_tokens, output_tokens, cost) == ("claude-opus-5-5", 100, 50, Decimal("0.0014"))
    args, kwargs = recorder["track"][0]
    assert args[0] == "analytics_check" and args[1] == "anthropic"
    assert kwargs == {"ctx": TENANT, "billable": False}


def test_an_answer_naming_unsent_ids_fails_as_invalid_output(recorder, monkeypatch):
    monkeypatch.setattr(claude, "run", lambda kind, payload, client=None: outcome({"fact_count": 2, "sample_fact_ids": ["zzz"]}))
    run(session_factory=FakeSession)
    assert not recorder["finish"]
    assert recorder["fail"][0][1][0] == "invalid_output"
    assert recorder["track"]


def test_an_api_error_fails_without_usage(recorder, monkeypatch):
    monkeypatch.setattr(claude, "run", lambda kind, payload, client=None: outcome(error="rate_limited", tokens=(0, 0)))
    run(session_factory=FakeSession)
    assert recorder["fail"][0][1][0] == "rate_limited"
    assert not recorder["track"]


def test_a_key_without_a_v2_tenant_records_no_usage_row(recorder, monkeypatch):
    recorder["state"]["job"] = {**recorder["state"]["job"], "site_id": None, "subscription_id": None}
    monkeypatch.setattr(claude, "run", lambda kind, payload, client=None: outcome({"fact_count": 2, "sample_fact_ids": []}))
    run(session_factory=FakeSession)
    assert recorder["finish"]
    assert not recorder["track"]


def test_a_job_already_claimed_is_left_alone(recorder, monkeypatch):
    recorder["state"]["job"] = None
    monkeypatch.setattr(claude, "run", lambda *args, **kwargs: pytest.fail("must not call Claude"))
    run(session_factory=FakeSession)
    assert not recorder["finish"] and not recorder["fail"]


def test_a_crash_marks_the_job_failed(recorder, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("payload text must not reach the log")

    monkeypatch.setattr(claude, "run", boom)
    run(session_factory=FakeSession)
    assert recorder["fail"][0][1][:2] == ("server_error", "RuntimeError")
