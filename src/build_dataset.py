import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer

SEED = 42
PROMPT_AND_OUTPUT_OVERHEAD = 500 + 768  # Longest prompt (P3-P2 / P5-S2) + 768 output tokens


def classify_subtypes(labels: list[dict]) -> tuple[list[str], str, str]:
    raw = sorted({lbl["label_type"] for lbl in labels})
    has_conflict = any("Conflict" in t for t in raw)
    has_baseless = any("Baseless" in t for t in raw)
    if has_conflict and has_baseless:
        primary = "Mixed"
    elif has_conflict:
        primary = "Conflict-Only"
    elif has_baseless:
        primary = "Baseless-Only"
    else:
        primary = "None"
    has_evident = any("Evident" in t for t in raw)
    severity = "Has-Evident" if has_evident else ("Subtle-Only" if raw else "None")
    return raw, primary, severity


def get_source_payload(src_row: dict):
    if "source_info" in src_row and src_row["source_info"] is not None:
        return src_row["source_info"]
    if "source" in src_row and src_row["source"] is not None:
        return src_row["source"]
    return src_row


def parse_qa_fields(payload) -> tuple[str, list[str]]:
    if not isinstance(payload, dict):
        return "", []
    question = str(payload.get("question", "")).strip()
    raw_passages = payload.get("passages", "")
    if isinstance(raw_passages, list):
        passages = [str(p).strip() for p in raw_passages if str(p).strip()]
        return question, passages
    if isinstance(raw_passages, str):
        parts = re.split(r"(?im)(?=^\s*passage\s+\d+\s*:)", raw_passages.strip())
        passages = [p.strip() for p in parts if p.strip()]
        return question, passages
    return question, []


def extract_context_text(task_type: str, payload) -> str:
    if task_type == "QA" and isinstance(payload, dict):
        passages = payload.get("passages", "")
        if isinstance(passages, list):
            return "\n\n".join(str(p) for p in passages)
        return str(passages)
    if isinstance(payload, str):
        return payload.strip()
    if isinstance(payload, dict):
        for k in ("article", "text", "context", "document"):
            if k in payload and payload[k]:
                return str(payload[k]).strip()
        return json.dumps(payload, ensure_ascii=False)
    return str(payload)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-n", type=int, default=500, help="500 for Branch B, 300 for Branch A")
    parser.add_argument("--max-v4-tokens", type=int, default=None, help="Optional pre-sampling token ceiling")
    args = parser.parse_args()

    per_cell = args.target_n // 4
    with open("config/models.json", encoding="utf-8") as f:
        cfg = json.load(f)

    repo_id = cfg["judge_1_slm"]["repo_id"]
    sha = cfg["judge_1_slm"]["hf_commit_sha"]
    rev = sha if len(sha) == 40 else None
    tok = AutoTokenizer.from_pretrained(repo_id, revision=rev)

    sources = {}
    with open("data/raw/source_info.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                sources[str(row["source_id"])] = row

    candidates = []
    token_totals = {"QA": [], "Summary": []}
    skipped_short_qa = 0
    skipped_over_cap = 0

    with open("data/raw/response.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("quality") != "good":
                continue
            sid = str(r["source_id"])
            src = sources.get(sid)
            if not src or src["task_type"] not in {"QA", "Summary"}:
                continue

            task = src["task_type"]
            payload = get_source_payload(src)
            question, passages = parse_qa_fields(payload) if task == "QA" else ("", [])
            if task == "QA" and len(passages) < 2:
                skipped_short_qa += 1
                continue

            ctx_text = extract_context_text(task, payload)
            assert len(ctx_text) > 20, f"Empty context extracted for source_id={sid}"

            ctx_toks = len(tok.encode(ctx_text, add_special_tokens=False))
            ans_toks = len(tok.encode(r["response"], add_special_tokens=False))
            worst_v4 = int(ctx_toks + 2.3 * ans_toks + PROMPT_AND_OUTPUT_OVERHEAD)
            token_totals[task].append(worst_v4)

            if args.max_v4_tokens is not None and worst_v4 > args.max_v4_tokens:
                skipped_over_cap += 1
                continue

            labels = r.get("labels", [])
            gt = "Hallucinated" if len(labels) > 0 else "Faithful"
            raw_sub, primary_axis, severity_axis = classify_subtypes(labels)

            candidates.append({
                "example_id": f"rt_{task.lower()}_{r['id']}",
                "response_id": str(r["id"]),
                "source_id": sid,
                "task_type": task,
                "ground_truth": gt,
                "orig_generator": r.get("model", "unknown"),
                "question": question,
                "passages": passages,
                "context_text": ctx_text,
                "answer_v0": r["response"],
                "hallucination_spans": labels,
                "raw_subtypes": raw_sub,
                "primary_axis": primary_axis,
                "severity_axis": severity_axis,
                "worst_case_v4_tokens": worst_v4,
            })

    print("=== DAY-2 TOKEN-LENGTH AUDIT (Worst-Case V4 + Prompt + 768 Output) ===")
    print(f"Skipped QA items with <2 passages: {skipped_short_qa}")
    if args.max_v4_tokens is not None:
        print(f"Skipped items exceeding --max-v4-tokens ({args.max_v4_tokens}): {skipped_over_cap}")
    for task, vals in token_totals.items():
        arr = np.array(vals)
        print(
            f"{task:8s} | n={len(arr):5d} | P50={np.percentile(arr,50):.0f} | "
            f"P95={np.percentile(arr,95):.0f} | P99={np.percentile(arr,99):.0f} | "
            f"MAX={arr.max():.0f} | >4096: {(arr > 4096).sum()} | >6144: {(arr > 6144).sum()}"
        )

    rng = random.Random(SEED)
    by_source = defaultdict(list)
    for item in candidates:
        by_source[item["source_id"]].append(item)

    source_ids = sorted(by_source.keys())
    rng.shuffle(source_ids)

    buckets = defaultdict(list)
    for sid in source_ids:
        options = by_source[sid]
        rng.shuffle(options)
        options.sort(key=lambda x: len(buckets[(x["task_type"], x["ground_truth"])]))
        chosen = options[0]
        buckets[(chosen["task_type"], chosen["ground_truth"])].append(chosen)

    main_split, reserve_pool, pilot_100 = [], [], []
    for key in [("QA", "Hallucinated"), ("QA", "Faithful"), ("Summary", "Hallucinated"), ("Summary", "Faithful")]:
        pool = buckets[key]
        by_gen = defaultdict(list)
        for item in pool:
            by_gen[item["orig_generator"]].append(item)

        selected, leftover = [], []
        gens = sorted(by_gen.keys())
        idx = 0
        while len(selected) < per_cell and any(by_gen[g] for g in gens):
            g = gens[idx % len(gens)]
            if by_gen[g]:
                selected.append(by_gen[g].pop())
            idx += 1
        for g in gens:
            leftover.extend(by_gen[g])

        assert len(selected) == per_cell, f"Insufficient unique source_ids for {key}: {len(selected)}"
        main_split.extend(selected)
        reserve_pool.extend(leftover)
        pilot_100.extend(selected[:25])

    all_sids = [x["source_id"] for x in main_split + reserve_pool]
    assert len(all_sids) == len(set(all_sids)), "Duplicate source_id found!"

    Path("data/splits").mkdir(parents=True, exist_ok=True)
    main_name = f"main_{args.target_n}.jsonl"
    for fname, rows in [(main_name, main_split), ("reserve_pool.jsonl", reserve_pool), ("pilot_100.jsonl", pilot_100)]:
        with open(f"data/splits/{fname}", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\n=== LOCKED SPLIT SUMMARY ({main_name}) ===")
    print("Task x Class:", Counter((x["task_type"], x["ground_truth"]) for x in main_split))
    print("Max worst-case V4 tokens in main split:", max(x["worst_case_v4_tokens"] for x in main_split))
    print("Primary Subtype Axis (Hallucinated):", Counter(x["primary_axis"] for x in main_split if x["ground_truth"] == "Hallucinated"))
    print("Original Generators:", Counter(x["orig_generator"] for x in main_split))
    print(f"Saved {main_name} ({len(main_split)}), reserve_pool.jsonl ({len(reserve_pool)}), pilot_100.jsonl ({len(pilot_100)})")


if __name__ == "__main__":
    main()