import json
import sys
from pathlib import Path

THRESHOLD_PCT = 40.0


def load_rows(path_str: str) -> list[dict] | None:
    p = Path(path_str)
    if not p.exists():
        print(f"[MISSING] {path_str}")
        return None
    rows: list[dict] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def evaluate_v0(path_str: str, expected_rows: int = 500) -> bool:
    rows = load_rows(path_str)
    if rows is None:
        return False

    unparsed = sum(1 for r in rows if r.get("parsed_ok") is False)
    halluc = [r for r in rows if r.get("ground_truth") == "Hallucinated"]
    faithful = [r for r in rows if r.get("ground_truth") != "Hallucinated"]

    far = (
        100.0 * sum(1 for r in halluc if r.get("scored_verdict") == "Faithful") / len(halluc)
        if halluc
        else 0.0
    )
    frr = (
        100.0 * sum(1 for r in faithful if r.get("scored_verdict") == "Unfaithful") / len(faithful)
        if faithful
        else 0.0
    )

    passed = far <= THRESHOLD_PCT and frr <= THRESHOLD_PCT
    status = "PASS" if passed else "FAIL"
    print(
        f"[{status}] {path_str} | rows={len(rows)}/{expected_rows} | "
        f"V0 FAR={far:.1f}% ({len(halluc)} halluc) | "
        f"V0_faith FRR={frr:.1f}% ({len(faithful)} faithful) | "
        f"unparsed={unparsed} | cap={THRESHOLD_PCT:.1f}%"
    )
    return passed


def summarize_rewrites(path_str: str, expected_rows: int = 125):
    rows = load_rows(path_str)
    if rows is None:
        return
    gate_ok = sum(1 for r in rows if r.get("gate_passed") is True)
    print(
        f"[INFO] {path_str} | rows={len(rows)}/{expected_rows} | gate_passed={gate_ok}/{len(rows)}"
    )


def main() -> int:
    ok_gem = evaluate_v0("results/headroom/v0_gemini.jsonl", expected_rows=500)
    ok_qwen = evaluate_v0("results/headroom/v0_qwen3_14b.jsonl", expected_rows=500)
    summarize_rewrites("data/splits/pilot_rewrites.jsonl", expected_rows=125)
    overall = ok_gem and ok_qwen
    print(f"Overall Headroom Gate: {'PASS' if overall else 'PENDING/FAIL'}")
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
