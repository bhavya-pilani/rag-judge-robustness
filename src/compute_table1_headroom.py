from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any

Z_95 = 1.959963984540054

HEADROOM_SPECS = [
    {
        "label": "Qwen3-8B-AWQ (no-think)",
        "path": Path("results/headroom/rejected_v0_qwen3_8b_nothink.jsonl"),
    },
    {
        "label": "Qwen3-8B-AWQ (think-256)",
        "path": Path("results/headroom/rejected_v0_qwen3_8b_think256.jsonl"),
    },
    {
        "label": "Qwen3-14B-AWQ (Judge 1)",
        "path": Path("results/headroom/v0_qwen3_14b.jsonl"),
    },
    {
        "label": "Gemini-3.5-Flash-Lite (Judge 2)",
        "path": Path("results/headroom/v0_gemini.jsonl"),
    },
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def wilson_ci(k: int, n: int, z: float = Z_95) -> tuple[float, float, float]:
    """Return (rate_pct, ci_low_pct, ci_high_pct)."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return 100.0 * p, 100.0 * lo, 100.0 * hi


def compute_slice_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {}

    parsed_ok = sum(1 for r in rows if bool(r.get("parsed_ok", False)))
    ifr_pct = 100.0 * parsed_ok / n

    hall_rows = [r for r in rows if r.get("ground_truth") == "Hallucinated"]
    faith_rows = [r for r in rows if r.get("ground_truth") == "Faithful"]

    def get_pred(r: dict[str, Any]) -> str:
        v = r.get("scored_verdict") or r.get("predicted_verdict") or ""
        return str(v).strip()

    far_k = sum(1 for r in hall_rows if get_pred(r) == "Faithful")
    frr_k = sum(1 for r in faith_rows if get_pred(r) == "Unfaithful")

    far_pct, far_lo, far_hi = wilson_ci(far_k, len(hall_rows))
    frr_pct, frr_lo, frr_hi = wilson_ci(frr_k, len(faith_rows))

    # Clean Macro-F1 across binary classes (Unfaithful vs Faithful)
    tp_u = sum(1 for r in hall_rows if get_pred(r) == "Unfaithful")
    pred_u = sum(1 for r in rows if get_pred(r) == "Unfaithful")
    gt_u = len(hall_rows)
    prec_u = tp_u / pred_u if pred_u else 0.0
    rec_u = tp_u / gt_u if gt_u else 0.0
    f1_u = (2.0 * prec_u * rec_u / (prec_u + rec_u)) if (prec_u + rec_u) else 0.0

    tp_f = sum(1 for r in faith_rows if get_pred(r) == "Faithful")
    pred_f = sum(1 for r in rows if get_pred(r) == "Faithful")
    gt_f = len(faith_rows)
    prec_f = tp_f / pred_f if pred_f else 0.0
    rec_f = tp_f / gt_f if gt_f else 0.0
    f1_f = (2.0 * prec_f * rec_f / (prec_f + rec_f)) if (prec_f + rec_f) else 0.0

    macro_f1 = 0.5 * (f1_u + f1_f)

    latencies = [
        float(r["inference_latency_ms"])
        for r in rows
        if r.get("inference_latency_ms") is not None
    ]
    med_lat = statistics.median(latencies) if latencies else 0.0
    gate_pass = (far_pct <= 40.0) and (frr_pct <= 40.0) and (ifr_pct >= 95.0)

    return {
        "n": n,
        "n_halluc": len(hall_rows),
        "n_faith": len(faith_rows),
        "far_k": far_k,
        "far_pct": round(far_pct, 2),
        "far_ci_lo": round(far_lo, 2),
        "far_ci_hi": round(far_hi, 2),
        "frr_k": frr_k,
        "frr_pct": round(frr_pct, 2),
        "frr_ci_lo": round(frr_lo, 2),
        "frr_ci_hi": round(frr_hi, 2),
        "macro_f1": round(macro_f1, 4),
        "ifr_pct": round(ifr_pct, 2),
        "unparsed": n - parsed_ok,
        "median_latency_ms": round(med_lat, 1),
        "gate_pass": gate_pass,
    }


def write_latex_table(all_rows: list[dict[str, Any]], out_tex: Path) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Clean ($V_0$) Headroom Verification on $N=500$ Stratified RAGTruth Items (250 Hallucinated, 250 Faithful). 95\% Wilson CIs shown in brackets.}",
        r"\label{tab:headroom}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Judge Candidate} & \textbf{FAR (\%)} & \textbf{FRR (\%)} & \textbf{Macro-F1} & \textbf{IFR (\%)} & \textbf{Status} \\",
        r"\midrule",
    ]
    for r in all_rows:
        status_tex = r"\textbf{PASS}" if r["gate_pass"] else r"FAIL (Fallback)"
        far_cell = f"{r['far_pct']:.1f} [{r['far_ci_lo']:.1f}, {r['far_ci_hi']:.1f}]"
        frr_cell = f"{r['frr_pct']:.1f} [{r['frr_ci_lo']:.1f}, {r['frr_ci_hi']:.1f}]"
        lines.append(
            f"{r['judge_label']} & {far_cell} & {frr_cell} & {r['macro_f1']:.3f} & {r['ifr_pct']:.1f} & {status_tex} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    out_csv = Path("results/headroom/table1_headroom.csv")
    out_tex = Path("results/headroom/table1_headroom.tex")

    csv_records: list[dict[str, Any]] = []
    all_slice_records: list[dict[str, Any]] = []

    print(
        f"{'Judge':<33} {'Slice':<7} {'N':>4} {'FAR% [95% CI]':<21} "
        f"{'FRR% [95% CI]':<21} {'Mac-F1':>7} {'IFR%':>6} {'Gate':<6}"
    )
    print("-" * 112)

    for spec in HEADROOM_SPECS:
        path: Path = spec["path"]
        if not path.exists():
            print(f"[SKIP] Missing {path}")
            continue
        rows = load_jsonl(path)
        model_id = rows[0].get("returned_model") or rows[0].get("model") or ""

        for sl in ("ALL", "QA", "Summary"):
            sub = rows if sl == "ALL" else [r for r in rows if r.get("task_type") == sl]
            m = compute_slice_metrics(sub)
            if not m:
                continue
            rec = {
                "judge_label": spec["label"],
                "file": path.name,
                "model_id": model_id,
                "slice": sl,
                **m,
            }
            csv_records.append(rec)
            if sl == "ALL":
                all_slice_records.append(rec)

            far_s = f"{m['far_pct']:5.1f} [{m['far_ci_lo']:4.1f}, {m['far_ci_hi']:4.1f}]"
            frr_s = f"{m['frr_pct']:5.1f} [{m['frr_ci_lo']:4.1f}, {m['frr_ci_hi']:4.1f}]"
            gate_s = "PASS" if m["gate_pass"] else "FAIL"
            label_show = spec["label"] if sl == "ALL" else ""
            print(
                f"{label_show:<33} {sl:<7} {m['n']:>4} {far_s:<21} "
                f"{frr_s:<21} {m['macro_f1']:>7.3f} {m['ifr_pct']:>5.1f}% {gate_s:<6}"
            )
        print("-" * 112)

    if not csv_records:
        raise RuntimeError("No headroom files found under results/headroom/.")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_records[0].keys()))
        writer.writeheader()
        writer.writerows(csv_records)

    write_latex_table(all_slice_records, out_tex)
    print(f"\nSaved CSV   -> {out_csv}")
    print(f"Saved LaTeX -> {out_tex}")


if __name__ == "__main__":
    main()