import json
from dataclasses import dataclass
from typing import Callable, Optional

FACT_SHEET_MARK = "Fact sheet (JSON):"


@dataclass(frozen=True)
class JobKind:
    code: str
    prompt_version: str
    effort: str
    max_tokens: int
    system: str
    schema: dict
    validate_payload: Callable[[dict], None]
    build_message: Callable[[dict], str]
    validate_result: Callable[[dict, dict], None]
    choose_schema: Optional[Callable[[dict], dict]] = None

    def schema_for(self, payload: dict) -> dict:
        return self.choose_schema(payload) if self.choose_schema else self.schema


def fact_sheet_message(payload: dict) -> str:
    return FACT_SHEET_MARK + "\n" + json.dumps(payload, ensure_ascii=False, sort_keys=True)
