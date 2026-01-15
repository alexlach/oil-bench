"""Dataset loading and validation."""
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Question:
    id: str
    q: str
    a: str
    type: str
    meta: dict | None = None
    notes: str | None = None


def load_dataset(path: Path) -> list[Question]:
    """Load and validate dataset from JSONL file."""
    questions = []
    seen_ids: set[str] = set()

    with open(path, encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Line {line_num}: Invalid JSON - {e}")

            # Validate required fields
            if "id" not in obj:
                raise ValueError(f"Line {line_num}: Missing required field 'id'")
            if "q" not in obj:
                raise ValueError(f"Line {line_num}: Missing required field 'q'")
            if "a" not in obj:
                raise ValueError(f"Line {line_num}: Missing required field 'a'")
            if "type" not in obj:
                raise ValueError(f"Line {line_num}: Missing required field 'type'")

            qid = obj["id"]
            if not isinstance(qid, str) or not qid:
                raise ValueError(f"Line {line_num}: 'id' must be a non-empty string")
            if qid in seen_ids:
                raise ValueError(f"Line {line_num}: Duplicate id '{qid}'")
            seen_ids.add(qid)

            if not isinstance(obj["q"], str) or not obj["q"].strip():
                raise ValueError(f"Line {line_num}: 'q' must be a non-empty string")
            if not isinstance(obj["a"], str) or not obj["a"].strip():
                raise ValueError(f"Line {line_num}: 'a' must be a non-empty string")

            if obj["type"] != "exact_text":
                raise ValueError(f"Line {line_num}: MVP only supports type='exact_text'")

            questions.append(Question(
                id=obj["id"],
                q=obj["q"],
                a=obj["a"],
                type=obj["type"],
                meta=obj.get("meta"),
                notes=obj.get("notes"),
            ))

    if not questions:
        raise ValueError("Dataset is empty")

    return questions

