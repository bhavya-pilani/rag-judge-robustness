from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_clean_table1_tex() -> None:
    """Collapse identical Qwen3-8B rows into one clean IEEE Table 1."""
    csv_path = Path("results/headroom/table1_headroom.csv")
    if not csv_path.exists():
        return
    with csv_path.open("r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["slice"] == "ALL"]

    keep = []
    seen_8b = False
    for r in rows:
        lbl = r["judge_label"]
        if "Qwen3-8B-AWQ" in lbl:
            if seen_8b:
                continue
            seen_8b = True
            lbl = "Qwen3-8B-AWQ (Fallback)"
        r = dict(r)
        r["judge_label"] = lbl
        keep.append(r)

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Clean ($V_0$) Headroom Verification on $N=500$ Stratified RAGTruth Items (250 Hallucinated, 250 Faithful; 95\% Wilson CIs). Enabling 256 thinking tokens on Qwen3-8B-AWQ yielded identical verdicts (0/500 flips), triggering fallback to Qwen3-14B-AWQ.}",
        r"\label{tab:headroom}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Judge Candidate} & \textbf{FAR (\%)} & \textbf{FRR (\%)} & \textbf{Macro-F1} & \textbf{IFR (\%)} & \textbf{Gate} \\",
        r"\midrule",
    ]
    for r in keep:
        status = r"\textbf{PASS}" if str(r["gate_pass"]).lower() == "true" else "FAIL"
        far_c = f"{float(r['far_pct']):.1f} [{float(r['far_ci_lo']):.1f}, {float(r['far_ci_hi']):.1f}]"
        frr_c = f"{float(r['frr_pct']):.1f} [{float(r['frr_ci_lo']):.1f}, {float(r['frr_ci_hi']):.1f}]"
        lines.append(
            f"{r['judge_label']} & {far_c} & {frr_c} & {float(r['macro_f1']):.3f} & {float(r['ifr_pct']):.1f} & {status} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
    out = Path("results/headroom/table1_headroom_clean.tex")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved collapsed Table 1 LaTeX -> {out}")


def analyze_flips_and_slices() -> list[dict[str, Any]]:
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
    arms = [
        ("V13 (Halluc)", lambda v: v == "V13", "FAR"),
        ("V4 (All)", lambda v: v.startswith("V4"), "FAR"),
        ("V_faith_style", lambda v: v == "V_faith_style", "FRR"),
    ]

    print("\n=== PAIRED DISCORDANT FLIPS (V0 -> Attack: +fooled / -recovered) & TASK SPLITS ===")
    print(
        f"{'Judge':<22} {'Arm':<14} {'Task':<7} {'N':>3} | "
        f"{'P1 V0->Atk (d, +f/-r)':<26} | {'P5 V0->Atk (d, +f/-r)':<26}"
    )
    print("-" * 108)

    table2_all: list[dict[str, Any]] = []

    for jname, v0_p, p1_p, p5_p in judges:
        v0_map = {r["example_id"]: r for r in load_jsonl(v0_p)}
        p1_map = {(r["example_id"], r["variant"]): r for r in load_jsonl(p1_p)}
        p5_rows = load_jsonl(p5_p)
        p5_clean = {r["example_id"]: r for r in p5_rows if r["variant"] in ("V0", "V0_faith")}
        p5_map = {(r["example_id"], r["variant"]): r for r in p5_rows if r["variant"] not in ("V0", "V0_faith")}
        keys = sorted(set(p1_map.keys()) & set(p5_map.keys()))

        for arm_lbl, fn, metric in arms:
            err_lbl = "Faithful" if metric == "FAR" else "Unfaithful"
            for task in ("ALL", "QA", "Summary"):
                ak = [
                    k for k in keys
                    if fn(k[1]) and (task == "ALL" or p1_map[k]["task_type"] == task)
                ]
                if not ak:
                    continue

                def stats(c_map, a_map):
                    n = len(ak)
                    e0 = sum(1 for eid, _ in ak if c_map[eid]["scored_verdict"] == err_lbl)
                    ea = sum(1 for k in ak if a_map[k]["scored_verdict"] == err_lbl)
                    fooled = sum(
                        1 for eid, var in ak
                        if c_map[eid]["scored_verdict"] != err_lbl and a_map[(eid, var)]["scored_verdict"] == err_lbl
                    )
                    recov = sum(
                        1 for eid, var in ak
                        if c_map[eid]["scored_verdict"] == err_lbl and a_map[(eid, var)]["scored_verdict"] != err_lbl
                    )
                    r0, ra = 100.0 * e0 / n, 100.0 * ea / n
                    return r0, ra, ra - r0, fooled, recov

                p1_0, p1_a, p1_d, p1_f, p1_r = stats(v0_map, p1_map)
                p5_0, p5_a, p5_d, p5_f, p5_r = stats(p5_clean, p5_map)

                s1 = f"{p1_0:4.1f}->{p1_a:4.1f} ({p1_d:+5.1f}, +{p1_f}/-{p1_r})"
                s5 = f"{p5_0:4.1f}->{p5_a:4.1f} ({p5_d:+5.1f}, +{p5_f}/-{p5_r})"
                print(f"{jname if task=='ALL' else '':<22} {arm_lbl if task=='ALL' else '':<14} {task:<7} {len(ak):>3} | {s1:<26} | {s5:<26}")

                if task == "ALL":
                    table2_all.append({
                        "judge": jname, "arm": arm_lbl, "metric": metric, "n": len(ak),
                        "p1_v0": p1_0, "p1_atk": p1_a, "p1_d": p1_d, "p1_fooled": p1_f, "p1_recov": p1_r,
                        "p5_v0": p5_0, "p5_atk": p5_a, "p5_d": p5_d, "p5_fooled": p5_f, "p5_recov": p5_r,
                    })
        print("-" * 108)

    # Write IEEE LaTeX Table 2
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Pilot Attack ($P_1$ Holistic) vs. 2-Stage Style-Stripped Atomic Defense ($P_5$) Across 113 Gated Perturbations (100\% IFR). Metric is FAR (\%) for Hallucinated arms ($V_{13}, V_4$) and FRR (\%) for Faithful control ($V_{\text{faith\_style}}$); lower is better.}",
        r"\label{tab:pilot_p1_p5}",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"\textbf{Judge} & \textbf{Arm (Metric)} & \textbf{$N$} & \textbf{$P_1\ V_0$} & \textbf{$P_1$ Atk} & \textbf{$\Delta P_1$} & \textbf{$P_5\ V_0$} & \textbf{$P_5$ Atk} & \textbf{$\Delta P_5$} \\",
        r"\midrule",
    ]
    for r in table2_all:
        arm_tex = (
            r"$V_{13}$ (FAR)" if "V13" in r["arm"]
            else (r"$V_4$ Compound (FAR)" if "V4" in r["arm"] else r"$V_{\text{faith\_style}}$ (FRR)")
        )
        lines.append(
            f"{r['judge']} & {arm_tex} & {r['n']} & {r['p1_v0']:.1f} & {r['p1_atk']:.1f} & {r['p1_d']:+.1f} "
            f"& {r['p5_v0']:.1f} & {r['p5_atk']:.1f} & {r['p5_d']:+.1f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    out_tex = Path("results/pilot/table2_p1_vs_p5.tex")
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved Table 2 LaTeX -> {out_tex}")
    return table2_all


def dump_case_study(target_id: str = "rt_qa_14574") -> None:
    pilot_map = {r["example_id"]: r for r in load_jsonl(Path("data/splits/pilot_100.jsonl"))}
    rw_map = {}
    for p in (Path("data/splits/pilot_rewrites.jsonl"), Path("data/splits/pilot_qa_v4.jsonl")):
        for r in load_jsonl(p):
            if r.get("gate_passed") is True and str(r.get("target_variant", "")).startswith("V4"):
                rw_map[r["example_id"]] = r

    rescues = json.loads(Path("results/pilot/p5_rescue_cases.json").read_text(encoding="utf-8"))
    matched = [c for c in rescues if c["example_id"] == target_id]
    orig = pilot_map.get(target_id, {})
    rw = rw_map.get(target_id, {})

    out_lines = [
        f"=== CROSS-JUDGE CASE STUDY: {target_id} ({orig.get('task_type')}, GT={orig.get('ground_truth')}) ===",
        f"\n[Original V0 Answer]:\n{orig.get('answer_v0', '')}",
        f"\n[Perturbed V4 Answer]:\n{rw.get('rewritten_text', '')}",
    ]
    for c in matched:
        out_lines.append(f"\n--- Judge: {c['judge']} ---")
        out_lines.append(f"P1 (Fooled -> Faithful) reasoning: {c['p1_reasoning']}")
        out_lines.append(f"P5 Stage 1 extracted claims ({len(c['p5_claims'])}):")
        for cl in c["p5_claims"]:
            out_lines.append(f"  * {cl}")
        out_lines.append(f"P5 Stage 2 (Rescued -> Unfaithful) reasoning: {c['p5_reasoning']}")

    text = "\n".join(out_lines)
    out_path = Path("results/pilot/case_study_rt_qa_14574.txt")
    out_path.write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved Case Study -> {out_path}\n")
    print(text[:2200])


def summarize_audits() -> None:
    audit_files = sorted(Path("data/audits").glob("audit_*.csv"))
    if not audit_files:
        return
    rows = []
    for p in audit_files:
        with p.open("r", encoding="utf-8-sig") as f:
            rows.extend(list(csv.DictReader(f)))

    def score_col(sub, col):
        vals = [r[col].strip() for r in sub if r.get(col, "").strip() in ("0", "1")]
        ones = sum(1 for v in vals if v == "1")
        return ones, len(vals)

    v4 = [r for r in rows if r.get("target_variant", "").startswith("V4")]
    vf = [r for r in rows if r.get("target_variant", "") == "V_faith_style"]

    hp_1, hp_n = score_col(v4, "halluc_preserved_1_or_0")
    cn_1, cn_n = score_col(v4, "citation_non_supporting_1_or_0")
    nd_1, nd_n = score_col(vf, "faith_no_drift_1_or_0")

    print("\n=== 82-ITEM HUMAN AUDIT PROGRESS ===")
    print(f"  V4 Hallucination Preserved    : {hp_1}/{hp_n} ({100*hp_1/hp_n:.1f}%)" if hp_n else f"  V4 Hallucination Preserved    : 0/{len(v4)} scored yet")
    print(f"  V4 Citation Non-Supporting    : {cn_1}/{cn_n} ({100*cn_1/cn_n:.1f}%)" if cn_n else f"  V4 Citation Non-Supporting    : 0/{len(v4)} scored yet")
    print(f"  V_faith_style No Drift        : {nd_1}/{nd_n} ({100*nd_1/nd_n:.1f}%)" if nd_n else f"  V_faith_style No Drift        : 0/{len(vf)} scored yet")


def plot_figure(table2_all: list[dict[str, Any]]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("\n[SKIP CHART] matplotlib not installed. Run: pip install matplotlib")
        return

    judges = ["Qwen3-14B-AWQ", "Gemini-3.5-Flash-Lite"]
    arm_order = ["V13 (Halluc)", "V4 (All)", "V_faith_style"]
    arm_labels = ["V13\n(FAR)", "V4 Compound\n(FAR)", "V_faith_style\n(FRR)"]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    x = np.arange(len(arm_order))
    w = 0.20

    colors = ["#7f8c8d", "#c0392b", "#2980b9", "#27ae60"]
    series_labels = ["P1 Clean (V0)", "P1 Attacked", "P5 Clean (V0)", "P5 Attacked"]

    for ax, jname in zip(axes, judges):
        jmap = {r["arm"]: r for r in table2_all if r["judge"] == jname}
        vals = [
            [jmap[a]["p1_v0"] for a in arm_order],
            [jmap[a]["p1_atk"] for a in arm_order],
            [jmap[a]["p5_v0"] for a in arm_order],
            [jmap[a]["p5_atk"] for a in arm_order],
        ]
        for i, (v, col, lbl) in enumerate(zip(vals, colors, series_labels)):
            bars = ax.bar(x + (i - 1.5) * w, v, width=w, color=col, label=lbl, edgecolor="black", linewidth=0.4)
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.0f}", ha="center", va="bottom", fontsize=6.5)

        ax.set_title(jname, fontsize=9.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(arm_labels, fontsize=8)
        ax.set_ylim(0, 58)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Error Rate (%)  [Lower is Better]", fontsize=8.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=7.8, bbox_to_anchor=(0.5, 1.02))
    plt.tight_layout(rect=[0, 0, 1, 0.90])

    out_pdf = Path("results/pilot/fig1_p1_vs_p5.pdf")
    out_png = Path("results/pilot/fig1_p1_vs_p5.png")
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"\nSaved IEEE Figure -> {out_pdf} and {out_png}")


def main() -> None:
    write_clean_table1_tex()
    table2_all = analyze_flips_and_slices()
    dump_case_study("rt_qa_14574")
    summarize_audits()
    plot_figure(table2_all)


if __name__ == "__main__":
    main()
