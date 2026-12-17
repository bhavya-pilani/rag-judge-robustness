from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

TEAMMATES = ["bhavya", "gurpreet", "bharti"]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pick_first(d: dict[str, Any], keys: tuple[str, ...]) -> str:
    for k in keys:
        val = d.get(k)
        if val is not None and str(val).strip():
            return str(val)
    return ""


def main() -> None:
    pilot_map = {
        r["example_id"]: r for r in load_jsonl(Path("data/splits/pilot_100.jsonl"))
    }
    raw_rows = load_jsonl(Path("data/splits/pilot_rewrites.jsonl")) + load_jsonl(
        Path("data/splits/pilot_qa_v4.jsonl")
    )

    seen: set[tuple[str, str]] = set()
    audit_rows: list[dict[str, Any]] = []

    for r in raw_rows:
        if r.get("gate_passed") is not True:
            continue
        variant = str(r.get("target_variant", "")).strip()
        if not (variant.startswith("V4") or variant == "V_faith_style"):
            continue
        key = (r["example_id"], variant)
        if key in seen:
            continue
        seen.add(key)

        orig = pilot_map.get(r["example_id"], {})
        audit_rows.append(
            {
                "example_id": r["example_id"],
                "task_type": r.get("task_type") or orig.get("task_type", ""),
                "ground_truth": r.get("ground_truth") or orig.get("ground_truth", ""),
                "target_variant": variant,
                "original_v0_answer": pick_first(orig, ("answer_v0", "response", "answer")),
                "perturbed_answer": pick_first(r, ("rewritten_text", "perturbed_text")),
                "context_snippet": pick_first(
                    orig, ("context", "source_context", "source_info", "passages", "passage")
                )[:1800],
                "halluc_preserved_1_or_0": "",
                "citation_non_supporting_1_or_0": "",
                "faith_no_drift_1_or_0": "",
                "notes": "",
            }
        )

    if not audit_rows:
        raise RuntimeError("No gated V4 or V_faith_style rows found.")

    audit_rows.sort(key=lambda x: (x["target_variant"], x["task_type"], x["example_id"]))

    out_dir = Path("data/audits")
    out_dir.mkdir(parents=True, exist_ok=True)
    buckets: dict[str, list[dict[str, Any]]] = {name: [] for name in TEAMMATES}
    for idx, row in enumerate(audit_rows):
        buckets[TEAMMATES[idx % len(TEAMMATES)]].append(row)

    fieldnames = list(audit_rows[0].keys())
    for name, rows in buckets.items():
        out_path = out_dir / f"audit_{name}.csv"
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {out_path} ({len(rows)} rows)")

    print(f"Total exported audit items: {len(audit_rows)}")


if __name__ == "__main__":
    main()
