import glob
import json
from pathlib import Path


def merge_jsonl(pattern: str, out_path: str, key_fn) -> int:
    files = sorted(glob.glob(pattern))
    seen: dict[tuple, dict] = {}
    raw_count = 0

    for fp in files:
        with open(fp, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                raw_count += 1
                row = json.loads(line)
                seen[key_fn(row)] = row

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for row in seen.values():
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"Merged {len(files)} file(s) ({raw_count} raw rows) -> {out_path} ({len(seen)} unique rows)"
    )
    return len(seen)


def main():
    merge_jsonl(
        "results/headroom/shards/v0_gemini_shard*.jsonl",
        "results/headroom/v0_gemini.jsonl",
        lambda r: (
            r["example_id"],
            r.get("variant", "V0"),
            r.get("pipeline", "P1_holistic"),
            r["model"],
        ),
    )
    merge_jsonl(
        "data/splits/shards/pilot_rewrites_shard*.jsonl",
        "data/splits/pilot_rewrites.jsonl",
        lambda r: (
            r["example_id"],
            r.get("target_variant", "V13"),
        ),
    )


if __name__ == "__main__":
    main()
