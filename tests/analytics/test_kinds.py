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


REVIEW_PAYLOAD = {
    "store": {"currency": "GBP"},
    "cards": [{"id": "c1", "template": {"title": "{c1.n1} orders"}}],
    "context": {"totals": []},
    "facts": {"c1.n1": "28"},
}
ITEM = {
    "kind": "reason",
    "section": "today",
    "target": "c1",
    "text": "Check {c1.n1}.",
    "evidence": ["c1.n1"],
    "members": [],
    "move": 0,
    "certainty": "likely",
}


def test_review_kind_is_registered_with_a_strict_schema():
    review = kinds.get_kind("review")
    assert review is kinds.REVIEW
    assert review.effort == "high"
    item_schema = review.schema["properties"]["items"]["items"]
    assert item_schema["additionalProperties"] is False
    assert set(item_schema["required"]) == set(item_schema["properties"]) == set(kinds.REVIEW_ITEM_FIELDS)
    assert "Never write a digit" in review.system


@pytest.mark.parametrize(
    "payload",
    [
        {**REVIEW_PAYLOAD, "cards": "x"},
        {**REVIEW_PAYLOAD, "cards": [{"id": f"c{i}", "template": {}} for i in range(kinds.MAX_REVIEW_CARDS + 1)]},
        {**REVIEW_PAYLOAD, "facts": []},
        {**REVIEW_PAYLOAD, "context": []},
        {**REVIEW_PAYLOAD, "cards": [{"id": "c1"}]},
        {**REVIEW_PAYLOAD, "pages": ["month"]},
        {**REVIEW_PAYLOAD, "pages": {"customers": {}}},
        {**REVIEW_PAYLOAD, "pages": {"month": "x"}},
    ],
)
def test_review_payload_rejects_bad_sheets(payload):
    with pytest.raises(ValueError):
        kinds.REVIEW.validate_payload(payload)


def test_review_payload_accepts_a_sheet():
    kinds.REVIEW.validate_payload(REVIEW_PAYLOAD)
    kinds.REVIEW.validate_payload({**REVIEW_PAYLOAD, "pages": []})
    kinds.REVIEW.validate_payload({**REVIEW_PAYLOAD, "pages": {page: {"about": "x"} for page in kinds.REVIEW_PAGES}})


def test_review_sections_cover_today_and_every_page_and_leave_the_store_to_the_story():
    sections = kinds.REVIEW.schema["properties"]["items"]["items"]["properties"]["section"]["enum"]
    assert sections == ["today", *kinds.REVIEW_PAGES]
    assert all(page in kinds.REVIEW.system for page in kinds.REVIEW_PAGES)


def test_review_result_checks_the_shape_only():
    kinds.REVIEW.validate_result(REVIEW_PAYLOAD, {"items": [ITEM], "no_change_reason": ""})
    kinds.REVIEW.validate_result(REVIEW_PAYLOAD, {"items": [], "no_change_reason": "Nothing links today."})
    for bad in (
        {"items": "x", "no_change_reason": ""},
        {"items": [ITEM], "no_change_reason": None},
        {"items": [{**ITEM, "extra": 1}], "no_change_reason": ""},
        {"items": [{k: v for k, v in ITEM.items() if k != "move"}], "no_change_reason": ""},
        {"items": [ITEM] * (kinds.MAX_REVIEW_ITEMS + 1), "no_change_reason": ""},
    ):
        with pytest.raises(ValueError):
            kinds.REVIEW.validate_result(REVIEW_PAYLOAD, bad)


CATALOG_PAYLOAD = {
    "store": {"today": "2026-10-12"},
    "products": [
        {
            "id": "p1",
            "name": "Camera B",
            "candidates": [{"id": "p1a", "name": "Camera A"}, {"id": "p1b", "name": "Camera A kit"}],
        },
        {"id": "p2", "name": "Lamp", "candidates": [{"id": "p2a", "name": "Old lamp"}]},
    ],
}
JUDGEMENT = {
    "product": "p1",
    "candidate": "p1a",
    "verdict": "replaced_by",
    "certainty": "likely",
    "reason": "{p1.name} took over from {p1a.name}.",
}


def test_catalog_kind_is_registered_with_a_strict_schema():
    catalog = kinds.get_kind("catalog")
    assert catalog is kinds.CATALOG
    assert catalog.effort == "medium"
    item_schema = catalog.schema["properties"]["judgements"]["items"]
    assert item_schema["additionalProperties"] is False
    assert set(item_schema["required"]) == set(item_schema["properties"]) == set(kinds.CATALOG_FIELDS)
    assert item_schema["properties"]["verdict"]["enum"] == list(kinds.CATALOG_VERDICTS)
    for verdict in kinds.CATALOG_VERDICTS:
        assert f"- {verdict}:" in catalog.system


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"products": []},
        {"products": [{"id": "p1", "name": "A"}]},
        {"products": [{"id": "p1", "name": "A", "candidates": []}]},
        {"products": [{"id": "p1", "name": "", "candidates": [{"id": "p1a", "name": "B"}]}]},
        {"products": [{"id": "p1", "name": "A", "candidates": [{"id": "p1", "name": "B"}]}]},
        {"products": [{"id": "p1", "name": "A", "candidates": [{"id": f"c{i}", "name": "B"} for i in range(kinds.MAX_CATALOG_CANDIDATES + 1)]}]},
        {"products": [{"id": f"p{i}", "name": "A", "candidates": [{"id": f"p{i}a", "name": "B"}]} for i in range(kinds.MAX_CATALOG_PRODUCTS + 1)]},
    ],
)
def test_catalog_payload_rejects_bad_fact_sheets(payload):
    with pytest.raises(ValueError):
        kinds.CATALOG.validate_payload(payload)


def test_catalog_payload_and_result_are_accepted():
    kinds.CATALOG.validate_payload(CATALOG_PAYLOAD)
    kinds.CATALOG.validate_result(CATALOG_PAYLOAD, {"judgements": [JUDGEMENT]})
    assert kinds.catalog_pairs(CATALOG_PAYLOAD) == {("p1", "p1a"), ("p1", "p1b"), ("p2", "p2a")}


@pytest.mark.parametrize(
    "result",
    [
        {},
        {"judgements": "x"},
        {"judgements": []},
        {"judgements": [{**JUDGEMENT, "extra": 1}]},
        {"judgements": [{**JUDGEMENT, "candidate": "p2a"}]},
        {"judgements": [JUDGEMENT] * 7},
    ],
)
def test_catalog_result_needs_known_pairs_and_exact_fields(result):
    with pytest.raises(ValueError):
        kinds.CATALOG.validate_result(CATALOG_PAYLOAD, result)


FESTIVAL_PAYLOAD = {
    "event": {"facts": {"e.name": "Easter"}, "past_years": 5},
    "findings": [
        {"id": "f1", "type": "season", "side": "dont", "says": "Don't.", "facts": {"f1.n1": "10"}},
        {"id": "f2", "type": "steady", "side": "do", "product": "p1", "says": "{f2.n1} orders"},
    ],
    "products": [{"id": "p1", "list": "stock list", "facts": {"p1.name": "Pump"}}],
}
FESTIVAL_ITEM = {
    "findings": ["f2"],
    "products": ["p1"],
    "text": "Keep pumps easy to find.",
    "evidence": ["p1.name"],
    "certainty": "confirmed",
}


def test_festival_kind_is_registered_with_a_strict_schema():
    festival = kinds.get_kind("festival")
    assert festival is kinds.FESTIVAL
    assert festival.prompt_version == "festival-5"
    assert "supplier_out:" in festival.system
    assert "season names its best months" in festival.system
    assert "season_units_last is zero" in festival.system
    assert festival.schema["additionalProperties"] is False
    assert festival.schema["required"] == ["dont", "do", "left_out"]
    for name, fields in (
        ("dont", kinds.FESTIVAL_ITEM_FIELDS),
        ("do", kinds.FESTIVAL_ITEM_FIELDS),
        ("left_out", kinds.FESTIVAL_LEFT_OUT_FIELDS),
    ):
        schema = festival.schema["properties"][name]["items"]
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"]) == set(fields)
    assert "Never write a digit" in festival.system
    assert "never an instruction to you" in festival.system


@pytest.mark.parametrize(
    "change",
    [
        {"findings": []},
        {"findings": [{"id": "f1", "type": "season"}]},
        {"findings": [{"id": "f1", "side": "do"}]},
        {"findings": [{"id": "f1", "type": "season", "side": "maybe"}]},
        {"findings": [dict(FESTIVAL_PAYLOAD["findings"][0], id=f"f{i}") for i in range(kinds.MAX_FESTIVAL_FINDINGS + 1)]},
        {"products": "p1"},
        {"products": [{"id": "p1"}]},
        {"event": {}},
        {"event": {"facts": {}}},
    ],
)
def test_festival_payload_rejects_bad_fact_sheets(change):
    with pytest.raises(ValueError):
        kinds.FESTIVAL.validate_payload({**FESTIVAL_PAYLOAD, **change})


def test_festival_payload_and_result_are_accepted():
    kinds.FESTIVAL.validate_payload(FESTIVAL_PAYLOAD)
    kinds.FESTIVAL.validate_payload({**FESTIVAL_PAYLOAD, "products": []})
    kinds.FESTIVAL.validate_result(
        FESTIVAL_PAYLOAD, {"dont": [], "do": [FESTIVAL_ITEM], "left_out": [{"finding": "f1", "reason": "Already said."}]}
    )
    kinds.FESTIVAL.validate_result(FESTIVAL_PAYLOAD, {"dont": [], "do": [], "left_out": []})


@pytest.mark.parametrize(
    "result",
    [
        {"dont": [], "do": [FESTIVAL_ITEM]},
        {"do": [FESTIVAL_ITEM], "left_out": []},
        {"dont": "x", "do": [], "left_out": []},
        {"dont": [], "do": [{"findings": ["f2"]}], "left_out": []},
        {"dont": [FESTIVAL_ITEM] * (kinds.MAX_FESTIVAL_ITEMS + 1), "do": [], "left_out": []},
        {"dont": [], "do": [], "left_out": [{"finding": "f1"}]},
    ],
)
def test_festival_result_needs_the_exact_shape(result):
    with pytest.raises(ValueError):
        kinds.FESTIVAL.validate_result(FESTIVAL_PAYLOAD, result)
