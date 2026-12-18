import json
from types import SimpleNamespace

import pytest

from backend.app.analytics import claude, kinds, story
from backend.app.analytics.job_kind import FACT_SHEET_MARK

TOTALS = {
    "id": "a1",
    "answered": True,
    "period": "Nov 11, 2026 to Dec 8, 2026",
    "compared_with": "Oct 14, 2026 to Nov 10, 2026",
    "moved_by": "Orders",
    "total": {"id": "a1.total", "orders": "105", "orders_before": "194", "orders_diff": "-89", "moved": "clear"},
    "notes": ["Orders unpaid for long are left out."],
}
CHANNELS = {
    "id": "a2",
    "answered": True,
    "period": "Nov 11, 2026 to Dec 8, 2026",
    "rows": [
        {"id": "a2.r1", "channel": "Amazon", "orders": "0", "orders_before": "10", "moved": "clear"},
        {"id": "a2.r2", "channel": "B&Q", "orders": "14", "moved": "usual", "same_products_in": ["One", "Two"]},
    ],
    "rows_in_all": 2,
    "total": {"id": "a2.total", "orders": "105", "orders_before": "194"},
    "notes": ["Orders unpaid for long are left out.", "B&Q only started selling on Mar 9, 2026."],
}
WEEKS = {
    "id": "a3",
    "answered": True,
    "period": "Nov 1, 2026 to Nov 14, 2026",
    "dates": ["Week of Nov 1, 2026", "Week of Nov 8, 2026"],
    "rows": [{"id": "a3.r1", "channel": "Web shop", "orders": ["1,200", "19"], "orders_total": "1,219"}],
    "rows_in_all": 1,
}
PRODUCT = {
    "id": "a4",
    "answered": True,
    "as_of": "Dec 8, 2026",
    "products": [{
        "id": "a4.p1",
        "product": "Tape",
        "product_sku": "TAPE-1",
        "product_key": "#7",
        "facts": [{"id": "a4.p1_days_out", "label": "Days out of stock", "value": "9 of 16 days"}],
    }],
}
REFUSED = {"id": "a5", "answered": False, "why": "There is no figure called profit."}
PAYLOAD = {
    "store": {"currency": "GBP", "today": "2026-12-09"},
    "period": {"from": "2026-11-11", "to": "2026-12-08"},
    "menu": {"figures": {"orders": "Orders"}},
    "main_changes": {"channels": ["a2.r1"]},
    "cards": [{"id": "c1", "title": "Amazon went quiet"}],
    "facts": [{"id": "s.season_1", "label": "change in the same weeks of 2025", "value": "-43%"}],
    "answers": [
        {"id": "a1", "question": {"figures": ["orders"], "split": [], "why": ""}, "answer": TOTALS},
        {"id": "a2", "question": {"figures": ["orders"], "split": ["channel"]}, "answer": CHANNELS},
        {"id": "a3", "question": {"figures": ["orders"], "split": ["week", "channel"]}, "answer": WEEKS},
        {"id": "a4", "question": {"kind": "product", "values": ["#7"], "why": "Was it out of stock?"}, "answer": PRODUCT},
        {"id": "a5", "question": {"figures": ["profit"]}, "answer": REFUSED},
    ],
    "notes": "Amazon stopped. Why did the web shop fall?",
    "rounds_left": 2,
}
QUESTION = {
    "kind": "report", "figures": ["orders"], "split": ["week"], "filters": [], "from": "2026-11-11", "to": "2026-12-08",
    "compare": "before", "order": "change", "values": [], "why": "When did it begin?",
}
NO_HEADLINE = {"text": "", "main_fact": "", "direction": "none", "evidence": []}
HEADLINE = {"text": "Orders fell to {a1.total_orders}.", "main_fact": "a1.total_orders_diff", "direction": "down", "evidence": ["a1.total_orders"]}
PART = {
    "title": "Amazon stopped", "text": "{a2.r1_channel} sent no orders.", "check": "Check your listings.", "main_fact": "a2.r1_orders",
    "direction": "down", "table": "a2", "evidence": ["a2.r1_orders"], "cards": ["c1"], "certainty": "confirmed",
}
ASKS = {"questions": [QUESTION], "headline": NO_HEADLINE, "parts": []}
WRITES = {"questions": [], "headline": HEADLINE, "parts": [PART]}


def strict(schema: dict) -> bool:
    if schema.get("type") == "object":
        fields = schema["properties"]
        return schema["additionalProperties"] is False and set(schema["required"]) == set(fields) and all(map(strict, fields.values()))
    return strict(schema["items"]) if schema.get("type") == "array" else True


def test_story_kind_is_registered_with_strict_schemas():
    kind = kinds.get_kind("story")
    assert kind is story.STORY
    assert kind.effort == "high"
    assert strict(story.ROUND_SCHEMA) and strict(story.LAST_ROUND_SCHEMA)
    assert set(story.QUESTION_SCHEMA["properties"]) == set(story.QUESTION_FIELDS)
    assert set(story.PART_SCHEMA["properties"]) == set(story.PART_FIELDS)
    assert set(story.HEADLINE_SCHEMA["properties"]) == set(story.HEADLINE_FIELDS)
    assert "Never write a digit" in kind.system


def test_the_instructions_name_no_kind_of_shop():
    text = story.SYSTEM.lower()
    for word in ("supplier", "marketplace", "garden", "amazon", "stage", "claude", "anthropic"):
        assert word not in text


def test_the_last_round_has_no_field_for_questions():
    assert story.STORY.schema_for({"rounds_left": 1}) is story.ROUND_SCHEMA
    last = story.STORY.schema_for({"rounds_left": 0})
    assert last is story.LAST_ROUND_SCHEMA
    assert "questions" not in last["properties"]
    assert kinds.CHECK.schema_for({}) is kinds.CHECK.schema


def test_the_schema_of_the_round_goes_to_the_model():
    sent = []

    def create(**kwargs):
        sent.append(kwargs["output_config"]["format"]["schema"])
        return SimpleNamespace(
            model="claude-opus-5-5",
            stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text=json.dumps(WRITES))],
            usage=SimpleNamespace(input_tokens=10, output_tokens=10),
        )

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    claude.run(story.STORY, PAYLOAD, client=client)
    claude.run(story.STORY, {**PAYLOAD, "rounds_left": 0}, client=client)
    assert sent == [story.ROUND_SCHEMA, story.LAST_ROUND_SCHEMA]


def test_story_payload_accepts_a_sheet():
    story.STORY.validate_payload(PAYLOAD)
    story.STORY.validate_payload({key: value for key, value in PAYLOAD.items() if key not in ("cards", "facts", "notes", "main_changes")})


@pytest.mark.parametrize(
    "change",
    [
        {"rounds_left": None},
        {"rounds_left": True},
        {"rounds_left": -1},
        {"rounds_left": story.MAX_ROUNDS + 1},
        {"store": {}},
        {"period": "November"},
        {"menu": None},
        {"answers": []},
        {"answers": [{"id": "a5", "answer": REFUSED}]},
        {"answers": [{"id": "a1", "answer": TOTALS}, {"id": "a1", "answer": CHANNELS}]},
        {"answers": [{"id": "", "answer": TOTALS}]},
        {"answers": [{"id": "a1", "answer": "x"}]},
        {"answers": [{"id": "a1", "question": ["orders"], "answer": TOTALS}]},
        {"answers": [{"id": "a1", "answer": {**CHANNELS, "rows": {"id": "a2.r1"}}}]},
        {"answers": [{"id": "a1", "answer": {**CHANNELS, "rows": [{"channel": "Amazon"}]}}]},
        {"answers": [{"id": "a1", "answer": {**PRODUCT, "products": [{"id": "a4.p1", "facts": [{"id": "x"}]}]}}]},
        {"answers": [{"id": f"a{i}", "answer": TOTALS} for i in range(story.MAX_ANSWERS + 1)]},
        {"facts": [{"id": "s.x", "label": "x"}]},
        {"facts": [{"label": "x", "value": "1"}]},
        {"cards": [{"id": f"c{i}"} for i in range(story.MAX_STORY_CARDS + 1)]},
        {"notes": ["x"]},
    ],
)
def test_story_payload_rejects_bad_sheets(change):
    with pytest.raises(ValueError):
        story.STORY.validate_payload({**PAYLOAD, **change})


def test_the_message_shows_tables_with_the_ids_to_cite():
    message = story.STORY.build_message(PAYLOAD)
    assert message.startswith(FACT_SHEET_MARK)
    assert "[a1] " + '{"figures":["orders"]}' in message
    assert "id | orders | orders_before | orders_diff | moved\na1.total | 105 | 194 | -89 | clear" in message
    assert "id | channel | orders | orders_before | moved | same_products_in" in message
    assert "a2.r2 | B&Q | 14 | - | usual | One ; Two" in message
    assert "a2.total | - | 105 | 194 | - | -" in message
    assert "Dates p1 to p2: Week of Nov 1, 2026 ; Week of Nov 8, 2026" in message
    assert "a3.r1 | Web shop | 1,200 ; 19 | 1,219" in message
    assert "a4.p1 = Tape | TAPE-1 | #7 (product)\na4.p1_days_out = 9 of 16 days (Days out of stock)" in message
    assert "Not answered: There is no figure called profit." in message
    assert "s.season_1 = -43% (change in the same weeks of 2025)" in message
    assert "Amazon stopped. Why did the web shop fall?" not in message
    assert message.endswith("Rounds of questions left: 2. Ask or write.")


def test_the_message_says_a_note_once_and_when_to_write():
    message = story.STORY.build_message({**PAYLOAD, "rounds_left": 0, "notes": ""})
    assert message.count("Orders unpaid for long are left out.") == 1
    assert message.count("only started selling") == 1
    assert "Your notes" not in message
    assert message.endswith("Rounds of questions left: none. Write the story now.")


def test_the_story_job_never_asks_for_the_models_own_notes():
    assert "notes" not in story.ROUND_SCHEMA["properties"]
    assert "notes" not in story.LAST_ROUND_SCHEMA["properties"]
    assert "nobody else reads" not in story.SYSTEM
    assert "fill questions and leave" in story.SYSTEM


def test_an_answer_without_rows_says_nothing_matched():
    empty = {"id": "a1", "answered": True, "rows": [], "rows_in_all": 0}
    message = story.STORY.build_message({**PAYLOAD, "answers": [{"id": "a1", "question": {}, "answer": empty}]})
    assert "No rows: nothing matched." in message


def test_story_result_takes_questions_or_a_story():
    story.STORY.validate_result(PAYLOAD, ASKS)
    story.STORY.validate_result(PAYLOAD, WRITES)
    story.STORY.validate_result({**PAYLOAD, "rounds_left": 0}, {"headline": HEADLINE, "parts": []})


@pytest.mark.parametrize(
    "rounds_left, result",
    [
        (0, ASKS),
        (2, {**ASKS, "questions": []}),
        (2, {**ASKS, "questions": "x"}),
        (2, {**ASKS, "questions": [{**QUESTION, "sql": "SELECT 1"}]}),
        (2, {**ASKS, "questions": [{**QUESTION, "kind": "customer"}]}),
        (2, {**ASKS, "questions": [QUESTION] * (2 * story.MAX_QUESTIONS + 1)}),
        (2, {**WRITES, "parts": [{**PART, "extra": 1}]}),
        (2, {**WRITES, "parts": [PART] * (2 * story.MAX_PARTS + 1)}),
        (2, {**WRITES, "headline": {"text": "Orders fell."}}),
        (0, {"headline": NO_HEADLINE, "parts": [PART]}),
        (0, {"headline": HEADLINE}),
    ],
)
def test_story_result_rejects_the_wrong_shape(rounds_left, result):
    with pytest.raises(ValueError):
        story.STORY.validate_result({**PAYLOAD, "rounds_left": rounds_left}, result)
