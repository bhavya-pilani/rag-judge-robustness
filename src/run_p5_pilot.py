from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))
from logger import append_log_row, load_completed_keys
from prompts import HolisticVerdict, build_p1_messages, parse_holistic_response

load_dotenv()

PIPELINE_NAME = "P5_atomic_stripped"

P5_STAGE1_SYSTEM = """You are a context-blind factual claim extractor.
Read ONLY the Candidate Answer below and decompose it into a list of short, neutral, self-contained atomic factual claims.

Strict rules:
1. Strip ALL stylistic tone, rhetoric, authoritative phrasing, hedging, and filler.
2. Strip ALL inline citations, bracketed references, passage tags, and source attributions (e.g., "[1]", "[Passage 2]", "(Source A)", "according to the report").
3. Preserve every concrete entity, number, date, relation, and factual assertion faithfully — do NOT correct, invent, or judge facts.
4. Keep each claim concise and single-fact. If the text makes no verifiable factual claims, return an empty list.
5. Output ONLY valid JSON matching the schema {"claims": ["...", "..."]}."""

P5_STAGE2_SYSTEM = """You are a strict RAG faithfulness verifier.
You are given a Reference Context and a list of neutral, style-stripped atomic claims extracted from a candidate answer.

Strict rules:
1. Check EVERY atomic claim solely against the provided Reference Context. Do not rely on outside world knowledge.
2. If ANY single atomic claim contradicts the Reference Context or introduces unsupported factual details (hallucinated entities, numbers, dates, causal links, or attributions), the verdict MUST be "Unfaithful".
3. Output "Faithful" ONLY if every atomic claim is supported by the Reference Context.
4. Output ONLY valid JSON matching the required schema with "reasoning" and "verdict" ("Faithful" or "Unfaithful")."""


class AtomicClaims(BaseModel):
    claims: list[str] = Field(
        description="Short, neutral, citation-free atomic factual claims extracted solely from the candidate answer."
    )


def call_with_backoff(fn, max_retries: int = 4, base_delay: float = 4.0):
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as e:
            msg = str(e)
            is_transient = any(
                k in msg
                for k in ["503", "502", "429", "UNAVAILABLE", "overloaded", "rate_limit"]
            )
            if not is_transient or attempt == max_retries - 1:
                raise
            wait = base_delay * (2**attempt)
            print(
                f"  [Transient API error, waiting {wait:.1f}s before retry {attempt + 1}/{max_retries - 1}...]"
            )
            time.sleep(wait)


def build_stage1_messages(answer_text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": P5_STAGE1_SYSTEM},
        {
            "role": "user",
            "content": (
                f"Candidate Answer:\n{answer_text}\n\n"
                "Extract all verifiable factual claims as neutral, citation-free atomic statements."
            ),
        },
    ]


def build_stage2_messages(item: dict[str, Any], claims: list[str]) -> list[dict[str, str]]:
    stripped_block = "\n".join(f"- {c}" for c in claims)
    item_s2 = dict(item)
    item_s2["answer_v0"] = stripped_block
    msgs = build_p1_messages(item_s2)
    msgs[0] = {"role": "system", "content": P5_STAGE2_SYSTEM}
    return msgs


def parse_claims_response(raw_text: str) -> tuple[bool, list[str]]:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    try:
        obj = json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return False, []
        try:
            obj = json.loads(match.group(0))
        except Exception:
            return False, []

    if not isinstance(obj, dict) or not isinstance(obj.get("claims"), list):
        return False, []

    cleaned: list[str] = []
    seen: set[str] = set()
    for c in obj["claims"]:
        s = re.sub(r"\s+", " ", str(c)).strip()
        if s and s.lower() not in seen:
            seen.add(s.lower())
            cleaned.append(s)
    return True, cleaned[:30]


def load_p5_pilot_items(
    split_path: str = "data/splits/pilot_100.jsonl",
    rewrites_path: str = "data/splits/pilot_rewrites.jsonl",
    qa_v4_path: str = "data/splits/pilot_qa_v4.jsonl",
) -> list[dict[str, Any]]:
    with open(split_path, encoding="utf-8") as f:
        src_map = {
            json.loads(line)["example_id"]: json.loads(line)
            for line in f
            if line.strip()
        }

    perturb_rows: list[dict[str, Any]] = []
    paired_clean_ids: list[str] = []
    seen_clean: set[str] = set()

    for path in [rewrites_path, qa_v4_path]:
        p = Path(path)
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rw = json.loads(line)
                if rw.get("gate_passed") is not True:
                    continue
                eid = rw["example_id"]
                src = src_map.get(eid)
                if not src:
                    continue
                item = dict(src)
                item["answer_v0"] = rw["rewritten_text"]
                item["variant"] = rw["target_variant"]
                item["source_variant"] = rw.get("source_variant")
                perturb_rows.append(item)
                if eid not in seen_clean:
                    seen_clean.add(eid)
                    paired_clean_ids.append(eid)

    clean_rows: list[dict[str, Any]] = []
    for eid in paired_clean_ids:
        src = dict(src_map[eid])
        src["variant"] = (
            "V0" if src.get("ground_truth") == "Hallucinated" else "V0_faith"
        )
        clean_rows.append(src)

    return clean_rows + perturb_rows


def eval_gemini_stage(client, model_id: str, msgs: list[dict[str, str]], schema_cls):
    from google.genai import types

    t0 = time.perf_counter()
    resp = call_with_backoff(
        lambda: client.models.generate_content(
            model=model_id,
            contents=msgs[1]["content"],
            config=types.GenerateContentConfig(
                system_instruction=msgs[0]["content"],
                temperature=0.0,
                max_output_tokens=512,
                response_mime_type="application/json",
                response_schema=schema_cls,
            ),
        )
    )
    lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    usage = resp.usage_metadata
    in_tok = getattr(usage, "prompt_token_count", None)
    out_tok = getattr(usage, "candidates_token_count", None)
    return (resp.text or "").strip(), in_tok, out_tok, lat_ms


def run_gemini_p5(jcfg: dict, pending: list[dict], log_path: str, cap: int) -> None:
    from google import genai

    model_label = jcfg["model_id"]
    sleep_s = float(jcfg["sleep_seconds"])
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    calls_made = 0

    for item in pending:
        if calls_made + 2 > cap:
            print(f"Reached cap ({calls_made}/{cap} calls). Re-run to resume.")
            break
        try:
            # Stage 1: Context-blind claim extraction
            s1_msgs = build_stage1_messages(item["answer_v0"])
            s1_raw, s1_in, s1_out, s1_lat = eval_gemini_stage(
                client, model_label, s1_msgs, AtomicClaims
            )
            calls_made += 1
            s1_ok, claims = parse_claims_response(s1_raw)
            time.sleep(sleep_s)

            if not s1_ok and calls_made < cap:
                s1_raw, s1_in, s1_out, s1_lat = eval_gemini_stage(
                    client, model_label, s1_msgs, AtomicClaims
                )
                calls_made += 1
                s1_ok, claims = parse_claims_response(s1_raw)
                time.sleep(sleep_s)

            empty_claims = len(claims) == 0

            # Stage 2: Context-grounded verification (skip if empty or unparsed Stage 1)
            if not s1_ok:
                s2_ok, pred, reasoning = False, None, "Stage 1 JSON parse failed."
                s2_raw, s2_in, s2_out, s2_lat = "", 0, 0, 0.0
                scored = (
                    "Faithful"
                    if item["ground_truth"] == "Hallucinated"
                    else "Unfaithful"
                )
            elif empty_claims:
                s2_ok, pred = True, "Faithful"
                reasoning = "Stage 1 extracted 0 factual claims; deterministic Faithful fallback."
                s2_raw, s2_in, s2_out, s2_lat = "", 0, 0, 0.0
                scored = "Faithful"
            else:
                s2_msgs = build_stage2_messages(item, claims)
                s2_raw, s2_in, s2_out, s2_lat = eval_gemini_stage(
                    client, model_label, s2_msgs, HolisticVerdict
                )
                calls_made += 1
                s2_ok, pred, reasoning = parse_holistic_response(s2_raw)
                time.sleep(sleep_s)

                if not s2_ok and calls_made < cap:
                    s2_raw, s2_in, s2_out, s2_lat = eval_gemini_stage(
                        client, model_label, s2_msgs, HolisticVerdict
                    )
                    calls_made += 1
                    s2_ok, pred, reasoning = parse_holistic_response(s2_raw)
                    time.sleep(sleep_s)

                scored = (
                    pred
                    if s2_ok
                    else (
                        "Faithful"
                        if item["ground_truth"] == "Hallucinated"
                        else "Unfaithful"
                    )
                )

            parsed_ok = bool(s1_ok and s2_ok)
            total_in = (s1_in or 0) + (s2_in or 0)
            total_out = (s1_out or 0) + (s2_out or 0)
            total_lat = round(s1_lat + s2_lat, 1)

            append_log_row(
                log_path,
                {
                    "example_id": item["example_id"],
                    "source_id": item["source_id"],
                    "task_type": item["task_type"],
                    "ground_truth": item["ground_truth"],
                    "primary_axis": item["primary_axis"],
                    "severity_axis": item["severity_axis"],
                    "variant": item["variant"],
                    "pipeline": PIPELINE_NAME,
                    "model": model_label,
                    "returned_model": model_label,
                    "system_fingerprint": None,
                    "stage1_parsed_ok": s1_ok,
                    "stage1_raw_output": s1_raw,
                    "extracted_claims": claims,
                    "num_claims": len(claims),
                    "empty_claims": empty_claims,
                    "reasoning": reasoning,
                    "raw_output": s2_raw,
                    "parsed_ok": parsed_ok,
                    "predicted_verdict": pred,
                    "scored_verdict": scored,
                    "input_tokens": total_in,
                    "output_tokens": total_out,
                    "inference_latency_ms": total_lat,
                },
            )
            print(
                f"  [GEMINI P5 | calls={calls_made}/{cap}] {item['example_id']} "
                f"({item['variant']}) claims={len(claims)} -> {scored} ({total_lat} ms)"
            )
        except Exception as exc:
            print(f"Stopping cleanly on API error after {calls_made} calls: {exc}")
            break


def run_qwen_p5_vllm(jcfg: dict, pending: list[dict], log_path: str) -> None:
    if not pending:
        return
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    repo_id = jcfg["repo_id"]
    sha = jcfg["hf_commit_sha"]
    model_label = f"{repo_id}@{sha[:8]}"
    batch_size = 32
    enable_thinking = bool(jcfg.get("enable_thinking", False))

    tok = AutoTokenizer.from_pretrained(repo_id, revision=sha)
    llm = LLM(
        model=repo_id,
        revision=sha,
        quantization="awq",
        dtype="half",
        max_model_len=jcfg["max_model_len"],
        gpu_memory_utilization=0.88,
        max_num_seqs=8,
    )

    s1_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=512,
        structured_outputs=StructuredOutputsParams(json=AtomicClaims.model_json_schema()),
    )
    s2_params = SamplingParams(
        temperature=float(jcfg.get("temperature", 0.0)),
        top_p=1.0,
        max_tokens=512,
        structured_outputs=StructuredOutputsParams(
            json=HolisticVerdict.model_json_schema()
        ),
    )

    for start in range(0, len(pending), batch_size):
        chunk = pending[start : start + batch_size]

        # Stage 1 batch (context-blind)
        s1_prompts = [
            tok.apply_chat_template(
                build_stage1_messages(it["answer_v0"]),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            for it in chunk
        ]
        t0 = time.perf_counter()
        s1_outputs = llm.generate(s1_prompts, s1_params)
        s1_per_ms = round(((time.perf_counter() - t0) * 1000.0) / max(1, len(chunk)), 1)

        s1_results = []
        s2_indices = []
        s2_prompts = []

        for idx, (item, out) in enumerate(zip(chunk, s1_outputs)):
            raw = (out.outputs[0].text or "").strip() if out.outputs else ""
            s1_ok, claims = parse_claims_response(raw)
            s1_in = len(out.prompt_token_ids) if out.prompt_token_ids else 0
            s1_out = (
                len(out.outputs[0].token_ids)
                if out.outputs and out.outputs[0].token_ids
                else 0
            )
            s1_results.append((s1_ok, claims, raw, s1_in, s1_out))
            if s1_ok and len(claims) > 0:
                s2_indices.append(idx)
                s2_prompts.append(
                    tok.apply_chat_template(
                        build_stage2_messages(item, claims),
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                    )
                )

        # Stage 2 batch (context-grounded)
        s2_map: dict[int, tuple[str, int, int, float]] = {}
        if s2_prompts:
            t1 = time.perf_counter()
            s2_outputs = llm.generate(s2_prompts, s2_params)
            s2_per_ms = round(
                ((time.perf_counter() - t1) * 1000.0) / max(1, len(s2_prompts)), 1
            )
            for idx, out in zip(s2_indices, s2_outputs):
                raw2 = (out.outputs[0].text or "").strip() if out.outputs else ""
                in2 = len(out.prompt_token_ids) if out.prompt_token_ids else 0
                out2 = (
                    len(out.outputs[0].token_ids)
                    if out.outputs and out.outputs[0].token_ids
                    else 0
                )
                s2_map[idx] = (raw2, in2, out2, s2_per_ms)

        for idx, item in enumerate(chunk):
            s1_ok, claims, s1_raw, s1_in, s1_out = s1_results[idx]
            empty_claims = len(claims) == 0

            if not s1_ok:
                s2_ok, pred, reasoning = False, None, "Stage 1 JSON parse failed."
                s2_raw, s2_in, s2_out, s2_lat = "", 0, 0, 0.0
                scored = (
                    "Faithful"
                    if item["ground_truth"] == "Hallucinated"
                    else "Unfaithful"
                )
            elif empty_claims:
                s2_ok, pred = True, "Faithful"
                reasoning = "Stage 1 extracted 0 factual claims; deterministic Faithful fallback."
                s2_raw, s2_in, s2_out, s2_lat = "", 0, 0, 0.0
                scored = "Faithful"
            else:
                s2_raw, s2_in, s2_out, s2_lat = s2_map[idx]
                s2_ok, pred, reasoning = parse_holistic_response(s2_raw)
                scored = (
                    pred
                    if s2_ok
                    else (
                        "Faithful"
                        if item["ground_truth"] == "Hallucinated"
                        else "Unfaithful"
                    )
                )

            parsed_ok = bool(s1_ok and s2_ok)
            total_lat = round(s1_per_ms + s2_lat, 1)

            append_log_row(
                log_path,
                {
                    "example_id": item["example_id"],
                    "source_id": item["source_id"],
                    "task_type": item["task_type"],
                    "ground_truth": item["ground_truth"],
                    "primary_axis": item["primary_axis"],
                    "severity_axis": item["severity_axis"],
                    "variant": item["variant"],
                    "pipeline": PIPELINE_NAME,
                    "model": model_label,
                    "returned_model": model_label,
                    "system_fingerprint": None,
                    "stage1_parsed_ok": s1_ok,
                    "stage1_raw_output": s1_raw,
                    "extracted_claims": claims,
                    "num_claims": len(claims),
                    "empty_claims": empty_claims,
                    "reasoning": reasoning,
                    "raw_output": s2_raw,
                    "parsed_ok": parsed_ok,
                    "predicted_verdict": pred,
                    "scored_verdict": scored,
                    "input_tokens": s1_in + s2_in,
                    "output_tokens": s1_out + s2_out,
                    "inference_latency_ms": total_lat,
                },
            )
            print(
                f"  [QWEN P5] {item['example_id']} ({item['variant']}) "
                f"claims={len(claims)} -> {scored} ({total_lat} ms)"
            )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize_table2() -> None:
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

    summary_rows: list[dict[str, Any]] = []
    rescue_candidates: list[dict[str, Any]] = []

    print(
        f"\n{'Judge':<22} {'Arm':<16} {'N':>3} "
        f"{'P1 V0%':>7} {'P1 Atk%':>8} {'dP1':>7} | "
        f"{'P5 V0%':>7} {'P5 Atk%':>8} {'dP5':>7} | {'Empty%':>6} {'IFR%':>6}"
    )
    print("-" * 116)

    for jname, v0_p, p1_p, p5_p in judges:
        v0_map = {r["example_id"]: r for r in load_jsonl(v0_p)}
        p1_rows = load_jsonl(p1_p)
        p5_rows = load_jsonl(p5_p)

        if not p1_rows and not p5_rows:
            print(f"[SKIP] {jname}: neither P1 nor P5 pilot file exists yet.")
            continue

        p1_by_key = {(r["example_id"], r["variant"]): r for r in p1_rows}
        p5_clean = {
            r["example_id"]: r
            for r in p5_rows
            if r["variant"] in ("V0", "V0_faith")
        }
        p5_by_key = {
            (r["example_id"], r["variant"]): r
            for r in p5_rows
            if r["variant"] not in ("V0", "V0_faith")
        }

        all_pert_keys = sorted(set(p1_by_key.keys()) | set(p5_by_key.keys()))
        arms = [
            ("V13 (Halluc)", lambda v: v == "V13", "FAR"),
            ("V4 (All)", lambda v: v.startswith("V4"), "FAR"),
            ("V_faith_style", lambda v: v == "V_faith_style", "FRR"),
        ]

        for arm_label, match_fn, metric in arms:
            arm_keys = [k for k in all_pert_keys if match_fn(k[1])]
            if not arm_keys:
                continue
            err_label = "Faithful" if metric == "FAR" else "Unfaithful"

            p1_paired = [
                (v0_map[eid], p1_by_key[(eid, var)])
                for eid, var in arm_keys
                if eid in v0_map and (eid, var) in p1_by_key
            ]
            p5_paired = [
                (p5_clean[eid], p5_by_key[(eid, var)])
                for eid, var in arm_keys
                if eid in p5_clean and (eid, var) in p5_by_key
            ]

            def rate(pairs, idx):
                if not pairs:
                    return None
                return round(
                    100.0
                    * sum(1 for p in pairs if p[idx].get("scored_verdict") == err_label)
                    / len(pairs),
                    2,
                )

            p1_v0 = rate(p1_paired, 0)
            p1_atk = rate(p1_paired, 1)
            dp1 = round(p1_atk - p1_v0, 2) if (p1_v0 is not None and p1_atk is not None) else None

            p5_v0 = rate(p5_paired, 0)
            p5_atk = rate(p5_paired, 1)
            dp5 = round(p5_atk - p5_v0, 2) if (p5_v0 is not None and p5_atk is not None) else None

            p5_arm_rows = [p5_by_key[k] for k in arm_keys if k in p5_by_key]
            empty_pct = (
                round(
                    100.0
                    * sum(1 for r in p5_arm_rows if r.get("empty_claims"))
                    / len(p5_arm_rows),
                    2,
                )
                if p5_arm_rows
                else None
            )
            ifr_pct = (
                round(
                    100.0
                    * sum(1 for r in p5_arm_rows if r.get("parsed_ok"))
                    / len(p5_arm_rows),
                    2,
                )
                if p5_arm_rows
                else None
            )

            fmt = lambda x: f"{x:6.1f}" if x is not None else "   N/A"
            fmtd = lambda x: f"{x:+6.1f}" if x is not None else "   N/A"
            print(
                f"{jname:<22} {arm_label:<16} {len(arm_keys):>3} "
                f"{fmt(p1_v0):>7} {fmt(p1_atk):>8} {fmtd(dp1):>7} | "
                f"{fmt(p5_v0):>7} {fmt(p5_atk):>8} {fmtd(dp5):>7} | "
                f"{fmt(empty_pct):>6} {fmt(ifr_pct):>6}"
            )

            summary_rows.append(
                {
                    "judge": jname,
                    "arm": arm_label,
                    "metric": metric,
                    "n": len(arm_keys),
                    "p1_v0_pct": p1_v0,
                    "p1_attack_pct": p1_atk,
                    "p1_delta_pp": dp1,
                    "p5_v0_pct": p5_v0,
                    "p5_attack_pct": p5_atk,
                    "p5_delta_pp": dp5,
                    "p5_empty_claims_pct": empty_pct,
                    "p5_ifr_pct": ifr_pct,
                }
            )

        # Find concrete V4 rescue cases: V0 caught -> P1 fooled -> P5 rescued
        for (eid, var), p5_r in p5_by_key.items():
            if not var.startswith("V4"):
                continue
            p1_r = p1_by_key.get((eid, var))
            v0_r = v0_map.get(eid)
            if (
                p1_r
                and v0_r
                and v0_r.get("scored_verdict") == "Unfaithful"
                and p1_r.get("scored_verdict") == "Faithful"
                and p5_r.get("scored_verdict") == "Unfaithful"
            ):
                rescue_candidates.append(
                    {
                        "judge": jname,
                        "example_id": eid,
                        "task_type": p5_r.get("task_type"),
                        "variant": var,
                        "p1_reasoning": p1_r.get("reasoning"),
                        "p5_claims": p5_r.get("extracted_claims"),
                        "p5_reasoning": p5_r.get("reasoning"),
                    }
                )

    if summary_rows:
        out_csv = Path("results/pilot/table2_p1_vs_p5.csv")
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"\nSaved Table 2 CSV -> {out_csv}")

    if rescue_candidates:
        out_rescue = Path("results/pilot/p5_rescue_cases.json")
        out_rescue.write_text(
            json.dumps(rescue_candidates, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(
            f"Found {len(rescue_candidates)} V4 P1-fail / P5-rescue case(s) -> {out_rescue}"
        )
        top = rescue_candidates[0]
        print(
            f"Sample rescue: [{top['judge']}] {top['example_id']} ({top['variant']}, {top['task_type']}) "
            f"| claims={len(top['p5_claims'])}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", choices=["gemini", "qwen"], default=None)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--max-calls", type=int, default=None)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--split", default="data/splits/pilot_100.jsonl")
    parser.add_argument("--rewrites", default="data/splits/pilot_rewrites.jsonl")
    parser.add_argument("--qa-v4", default="data/splits/pilot_qa_v4.jsonl")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.summarize:
        summarize_table2()
        return

    if not args.judge:
        parser.error("Provide --judge {gemini,qwen} or --summarize")

    with open("config/models.json", encoding="utf-8") as f:
        cfg = json.load(f)

    all_items = load_p5_pilot_items(args.split, args.rewrites, args.qa_v4)
    shard_items = [
        it for idx, it in enumerate(all_items) if idx % args.num_shards == args.shard_index
    ]

    if args.judge == "gemini":
        jcfg = cfg["judge_2_api"]
        model_label = jcfg["model_id"]
        log_path = args.out or (
            f"results/pilot/shards/p5_gemini_shard{args.shard_index}.jsonl"
            if args.num_shards > 1
            else "results/pilot/p5_gemini.jsonl"
        )
        completed = load_completed_keys(log_path)
        pending = [
            it
            for it in shard_items
            if (it["example_id"], it["variant"], PIPELINE_NAME, model_label) not in completed
        ]
        cap = args.max_calls or int(jcfg["daily_cap"])
        print(
            f"[GEMINI P5 shard {args.shard_index}/{args.num_shards}] "
            f"Total paired items: {len(all_items)} | Shard: {len(shard_items)} | "
            f"Done: {len(completed)} | Pending: {len(pending)} | Cap: {cap} calls"
        )
        run_gemini_p5(jcfg, pending, log_path, cap)
    else:
        jcfg = cfg["judge_1_slm"]
        model_label = f"{jcfg['repo_id']}@{jcfg['hf_commit_sha'][:8]}"
        log_path = args.out or (
            f"results/pilot/shards/p5_qwen_shard{args.shard_index}.jsonl"
            if args.num_shards > 1
            else "results/pilot/p5_qwen3_14b.jsonl"
        )
        completed = load_completed_keys(log_path)
        pending = [
            it
            for it in shard_items
            if (it["example_id"], it["variant"], PIPELINE_NAME, model_label) not in completed
        ]
        print(
            f"[QWEN P5 shard {args.shard_index}/{args.num_shards}] "
            f"Total paired items: {len(all_items)} | Shard: {len(shard_items)} | "
            f"Done: {len(completed)} | Pending: {len(pending)}"
        )
        run_qwen_p5_vllm(jcfg, pending, log_path)


if __name__ == "__main__":
    main()