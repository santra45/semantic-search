import json

from backend.app.analytics.job_kind import FACT_SHEET_MARK

EMPTY = "-"
CELL = " | "
POINT = " ; "
TABLE_PARTS = ("rows", "total", "others_together")
LOOK_UPS = {"products": "product", "channels": "channel"}


def story_message(payload: dict) -> str:
    start = {key: payload[key] for key in ("store", "period", "menu", "main_changes", "cards") if payload.get(key)}
    blocks = [
        FACT_SHEET_MARK,
        json.dumps(start, ensure_ascii=False, separators=(",", ":")),
        _facts("Facts about the time of year, nearby events and silent sales channels", payload.get("facts") or []),
        "Answers so far:",
    ]
    said = set()
    for entry in payload["answers"]:
        blocks.append(_answer(entry, said))
    if payload.get("notes"):
        blocks.append("Your notes from the last round:\n" + payload["notes"])
    left = payload["rounds_left"]
    blocks.append(
        "Rounds of questions left: none. Write the story now."
        if left == 0
        else f"Rounds of questions left: {left}. Ask or write."
    )
    return "\n\n".join(block for block in blocks if block)


def _facts(title: str, facts: list) -> str:
    return title + ":\n" + "\n".join(_line(fact) for fact in facts) if facts else ""


def _line(fact: dict) -> str:
    return f"{fact['id']} = {fact['value']} ({fact['label']})"


def _answer(entry: dict, said: set) -> str:
    answer = entry["answer"]
    question = {key: value for key, value in (entry.get("question") or {}).items() if value not in (None, "", [])}
    lines = [f"[{entry['id']}] " + json.dumps(question, ensure_ascii=False, separators=(",", ":"))]
    if not answer.get("answered"):
        return "\n".join([*lines, "Not answered: " + str(answer.get("why", ""))])
    for key, label in (("period", "Period"), ("compared_with", "Compared with"), ("as_of", "As of"), ("moved_by", "moved is judged on")):
        if answer.get(key):
            lines.append(f"{label}: {answer[key]}")
    if answer.get("dates"):
        lines.append("Dates p1 to p" + str(len(answer["dates"])) + ": " + POINT.join(answer["dates"]))
    lines.extend(_table(answer))
    if "rows_in_all" in answer:
        lines.append(f"Rows in all: {answer['rows_in_all']}")
    for key, name in LOOK_UPS.items():
        for item in answer.get(key) or []:
            lines.append(f"{item['id']} = " + CELL.join(str(value) for field, value in item.items() if field not in ("id", "facts")) + f" ({name})")
            lines.extend(_line(fact) for fact in item.get("facts") or [])
    for note in answer.get("notes") or []:
        if note not in said:
            said.add(note)
            lines.append("Note: " + note)
    return "\n".join(lines)


def _table(answer: dict) -> list:
    rows = []
    for part in TABLE_PARTS:
        value = answer.get(part)
        rows.extend(value if isinstance(value, list) else [value] if isinstance(value, dict) else [])
    if not rows:
        return ["No rows: nothing matched."] if "rows" in answer or "rows_in_all" in answer else []
    columns = list(dict.fromkeys(key for row in rows for key in row))
    return [CELL.join(columns), *(CELL.join(_cell(row.get(column)) for column in columns) for row in rows)]


def _cell(value: object) -> str:
    if value is None or value == "":
        return EMPTY
    return POINT.join(str(item) for item in value) if isinstance(value, list) else str(value)
