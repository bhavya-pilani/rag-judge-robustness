import json
from datetime import datetime, timezone
from pathlib import Path


def load_completed_keys(log_path: str) -> set[tuple[str, str, str, str]]:
    path = Path(log_path)
    if not path.exists():
        return set()
    completed = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            completed.add(
                (row["example_id"], row["variant"], row["pipeline"], row["model"])
            )
    return completed


def append_log_row(log_path: str, record: dict) -> None:
    record["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


