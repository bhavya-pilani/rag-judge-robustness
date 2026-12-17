from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def make_fig2_headroom_asymmetry() -> None:
    """Single-column or two-panel clean V0 QA vs Summary FAR & FRR with 40% gate line."""
    rows = list(csv.DictReader(open("results/headroom/table1_headroom.csv", encoding="utf-8")))
    specs = [
        ("Qwen3-8B-AWQ (no-think)", "Qwen3-8B\n(Fallback)"),
        ("Qwen3-14B-AWQ (Judge 1)", "Qwen3-14B\n(Judge 1)"),
        ("Gemini-3.5-Flash-Lite (Judge 2)", "Gemini-3.5\n(Judge 2)"),
    ]
    lookup = {(r["judge_label"], r["slice"]): r for r in rows}

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), sharey=True)
    x = np.arange(len(specs))
    w = 0.34

    for ax, metric_key, title in [
        (axes[0], "far_pct", "Clean ($V_0$) FAR (%) — Hallucinated"),
        (axes[1], "frr_pct", "Clean ($V_0$) FRR (%) — Faithful"),
    ]:
        qa_vals = [float(lookup[(k, "QA")][metric_key]) for k, _ in specs]
        sum_vals = [float(lookup[(k, "Summary")][metric_key]) for k, _ in specs]

        b1 = ax.bar(x - w / 2, qa_vals, width=w, color="#2980b9", edgecolor="black", linewidth=0.45, label="QA ($N=250$)")
        b2 = ax.bar(x + w / 2, sum_vals, width=w, color="#e67e22", edgecolor="black", linewidth=0.45, label="Summary ($N=250$)")

        for bars in (b1, b2):
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2)

        ax.axhline(40.0, color="#c0392b", linestyle="--", linewidth=1.0, label="Headroom Gate (40%)")
        ax.set_title(title, fontsize=9.2, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in specs], fontsize=8.0)
        ax.set_ylim(0, 82)
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Error Rate (%)  [Lower is Better]", fontsize=8.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8.0, bbox_to_anchor=(0.5, 1.03))
    plt.tight_layout(rect=[0, 0, 1, 0.90])

    out_pdf = Path("results/headroom/fig2_headroom_asymmetry.pdf")
    out_png = Path("results/headroom/fig2_headroom_asymmetry.png")
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_pdf} and {out_png}")


def make_fig4_task_deltas() -> None:
    """Two-panel task-stratified attack delta (dP1 vs dP5) for QA vs Summary on V4 and V_faith_style."""
    judges = [
        (
            "Qwen3-14B-AWQ",
            Path("results/headroom/v0_qwen3_14b.jsonl"),
            Path("results/pilot/pilot_qwen3_14b.jsonl"),
            Path("results/pilot/p5_qwen3_14b.jsonl"),
        ),
        (
            "Gemini-3.5-Flash-Lite",
            Path("results/headroom/v0_gemini.jsonl"),
            Path("results/pilot/pilot_gemini.jsonl"),
            Path("results/pilot/p5_gemini.jsonl"),
        ),
    ]

    groups = [
        ("V4\nQA\n(FAR)", lambda v: v.startswith("V4"), "QA", "Faithful"),
        ("V4\nSummary\n(FAR)", lambda v: v.startswith("V4"), "Summary", "Faithful"),
        ("V_faith\nQA\n(FRR)", lambda v: v == "V_faith_style", "QA", "Unfaithful"),
        ("V_faith\nSummary\n(FRR)", lambda v: v == "V_faith_style", "Summary", "Unfaithful"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.95), sharey=True)
    x = np.arange(len(groups))
    w = 0.34

    for ax, (jname, v0_p, p1_p, p5_p) in zip(axes, judges):
        v0_map = {r["example_id"]: r for r in load_jsonl(v0_p)}
        p1_map = {(r["example_id"], r["variant"]): r for r in load_jsonl(p1_p)}
        p5_rows = load_jsonl(p5_p)
        p5_clean = {r["example_id"]: r for r in p5_rows if r["variant"] in ("V0", "V0_faith")}
        p5_map = {(r["example_id"], r["variant"]): r for r in p5_rows if r["variant"] not in ("V0", "V0_faith")}
        keys = sorted(set(p1_map.keys()) & set(p5_map.keys()))

        dp1_vals, dp5_vals = [], []
        for _, fn, task, err_lbl in groups:
            ak = [k for k in keys if fn(k[1]) and p1_map[k]["task_type"] == task]
            n = len(ak)
            p1_0 = 100.0 * sum(1 for eid, _ in ak if v0_map[eid]["scored_verdict"] == err_lbl) / n
            p1_a = 100.0 * sum(1 for k in ak if p1_map[k]["scored_verdict"] == err_lbl) / n
            p5_0 = 100.0 * sum(1 for eid, _ in ak if p5_clean[eid]["scored_verdict"] == err_lbl) / n
            p5_a = 100.0 * sum(1 for k in ak if p5_map[k]["scored_verdict"] == err_lbl) / n
            dp1_vals.append(p1_a - p1_0)
            dp5_vals.append(p5_a - p5_0)

        b1 = ax.bar(x - w / 2, dp1_vals, width=w, color="#c0392b", edgecolor="black", linewidth=0.45, label="$\Delta P_1$ (Holistic Attack Shift)")
        b2 = ax.bar(x + w / 2, dp5_vals, width=w, color="#27ae60", edgecolor="black", linewidth=0.45, label="$\Delta P_5$ (Atomic Defense Shift)")

        for bars in (b1, b2):
            for b in bars:
                h = b.get_height()
                va = "bottom" if h >= 0 else "top"
                off = 1.0 if h >= 0 else -1.2
                ax.text(b.get_x() + b.get_width() / 2, h + off, f"{h:+.1f}", ha="center", va=va, fontsize=7.0)

        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_title(jname, fontsize=9.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([g[0] for g in groups], fontsize=7.8)
        ax.set_ylim(-18, 38)
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Attack Shift $\Delta$ (pp)  [Closer to 0 / Negative is Better]", fontsize=8.0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=8.2, bbox_to_anchor=(0.5, 1.03))
    plt.tight_layout(rect=[0, 0, 1, 0.90])

    out_pdf = Path("results/pilot/fig4_task_deltas.pdf")
    out_png = Path("results/pilot/fig4_task_deltas.png")
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_pdf} and {out_png}")


if __name__ == "__main__":
    make_fig2_headroom_asymmetry()
    make_fig4_task_deltas()
