import pytest

from backend.app.analytics import kinds


def test_check_kind_is_registered():
    assert kinds.get_kind("check") is kinds.CHECK
    assert kinds.get_kind("nope") is None


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"facts": []},
        {"facts": "x"},
        {"facts": [{"value": "1"}]},
        {"facts": [{"id": "  "}]},
        {"facts": [{"id": f"f{i}"} for i in range(kinds.MAX_CHECK_FACTS + 1)]},
    ],
)
def test_check_payload_rejects_bad_fact_sheets(payload):
    with pytest.raises(ValueError):
        kinds.CHECK.validate_payload(payload)


def test_check_payload_accepts_a_fact_list():
    kinds.CHECK.validate_payload({"facts": [{"id": "a", "value": "1"}, {"id": "b"}]})


def test_check_result_must_only_name_sent_ids():
    payload = {"facts": [{"id": "a"}, {"id": "b"}]}
    kinds.CHECK.validate_result(payload, {"fact_count": 2, "sample_fact_ids": ["a", "b"]})
    with pytest.raises(ValueError):
        kinds.CHECK.validate_result(payload, {"fact_count": 2, "sample_fact_ids": ["a", "z"]})
    with pytest.raises(ValueError):
        kinds.CHECK.validate_result(payload, {"fact_count": -1, "sample_fact_ids": []})
    with pytest.raises(ValueError):
        kinds.CHECK.validate_result(payload, {"fact_count": 2, "sample_fact_ids": ["a"] * 6})


def test_fact_sheet_message_is_stable_json():
    first = kinds.fact_sheet_message({"facts": [{"value": "1", "id": "a"}]})
    second = kinds.fact_sheet_message({"facts": [{"id": "a", "value": "1"}]})
    assert first == second
    assert first.startswith("Fact sheet (JSON):")


def test_check_schema_is_strict():
    assert kinds.CHECK.schema["additionalProperties"] is False
    assert set(kinds.CHECK.schema["required"]) == set(kinds.CHECK.schema["properties"])
