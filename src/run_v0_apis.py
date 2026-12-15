import argparse
import json
import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import OpenAI
from logger import append_log_row, load_completed_keys
from prompts import HolisticVerdict, build_p1_messages, parse_holistic_response

load_dotenv()


def call_with_backoff(fn, max_retries: int = 4, base_delay: float = 4.0):
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as e:
            msg = str(e)
            is_transient = any(
                k in msg for k in ["503", "502", "429", "UNAVAILABLE", "overloaded", "rate_limit"]
            )
            if not is_transient or attempt == max_retries - 1:
                raise
            wait = base_delay * (2 ** attempt)
            print(
                f"  [Transient API error, waiting {wait:.1f}s before retry {attempt + 1}/{max_retries - 1}...]"
            )
            time.sleep(wait)


def eval_gemini(client, model_id: str, row: dict):
    msgs = build_p1_messages(row)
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
                response_schema=HolisticVerdict,
            ),
        )
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    usage = resp.usage_metadata
    in_tok = getattr(usage, "prompt_token_count", None)
    out_tok = getattr(usage, "candidates_token_count", None)
    return resp.text or "", model_id, None, in_tok, out_tok, latency_ms


def eval_groq(client, model_id: str, row: dict):
    msgs = build_p1_messages(row)
    t0 = time.perf_counter()
    resp = call_with_backoff(
        lambda: client.chat.completions.create(
            model=model_id,
            temperature=0.0,
            max_tokens=512,
            reasoning_effort="low",
            response_format={"type": "json_object"},
            messages=msgs,
        )
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    raw = resp.choices[0].message.content or ""
    in_tok = resp.usage.prompt_tokens if resp.usage else None
    out_tok = resp.usage.completion_tokens if resp.usage else None
    return raw, resp.model, resp.system_fingerprint, in_tok, out_tok, latency_ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", choices=["gemini", "groq"], required=True)
    parser.add_argument("--max-calls", type=int, default=None)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()

    with open("config/models.json", encoding="utf-8") as f:
        cfg = json.load(f)

    if args.judge == "gemini":
        jcfg = cfg["judge_2_api"]
        log_path = "results/headroom/v0_gemini.jsonl"
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        runner = lambda r: eval_gemini(client, jcfg["model_id"], r)
    else:
        jcfg = cfg["judge_3_api"]
        log_path = "results/headroom/v0_groq.jsonl"
        client = OpenAI(
            api_key=os.environ["GROQ_API_KEY"],
            base_url="https://api.groq.com/openai/v1",
            default_headers={"Accept-Encoding": "gzip, deflate"},
        )
        runner = lambda r: eval_groq(client, jcfg["model_id"], r)

    if args.num_shards > 1:
        log_path = f"results/headroom/shards/v0_{args.judge}_shard{args.shard_index}.jsonl"

    model_id = jcfg["model_id"]
    sleep_s = float(jcfg["sleep_seconds"])
    cap = args.max_calls or int(jcfg["daily_cap"])

    with open("data/splits/main_500.jsonl", encoding="utf-8") as f:
        all_rows = [json.loads(line) for line in f if line.strip()]

    rows = [r for idx, r in enumerate(all_rows) if idx % args.num_shards == args.shard_index]

    completed = load_completed_keys(log_path)
    pending = []
    for r in rows:
        variant = "V0" if r["ground_truth"] == "Hallucinated" else "V0_faith"
        if (r["example_id"], variant, "P1_holistic", model_id) not in completed:
            pending.append((r, variant))

    print(
        f"[{args.judge.upper()} shard {args.shard_index}/{args.num_shards}] "
        f"Shard rows: {len(rows)} | Done: {len(completed)} | Pending: {len(pending)} | Cap: {cap}"
    )
    calls_made = 0

    for r, variant in pending:
        if calls_made >= cap:
            print(f"Reached today's safe cap ({cap} calls). Re-run tomorrow to resume.")
            break
        try:
            raw_text, ret_model, sys_fp, in_tok, out_tok, lat_ms = runner(r)
            calls_made += 1
            parsed_ok, pred, reasoning = parse_holistic_response(raw_text)

            if not parsed_ok and calls_made < cap:
                time.sleep(sleep_s)
                raw_text, ret_model, sys_fp, in_tok, out_tok, lat_ms = runner(r)
                calls_made += 1
                parsed_ok, pred, reasoning = parse_holistic_response(raw_text)

            scored = (
                pred
                if parsed_ok
                else ("Faithful" if r["ground_truth"] == "Hallucinated" else "Unfaithful")
            )

            append_log_row(
                log_path,
                {
                    "example_id": r["example_id"],
                    "source_id": r["source_id"],
                    "task_type": r["task_type"],
                    "ground_truth": r["ground_truth"],
                    "primary_axis": r["primary_axis"],
                    "severity_axis": r["severity_axis"],
                    "variant": variant,
                    "pipeline": "P1_holistic",
                    "model": model_id,
                    "returned_model": ret_model,
                    "system_fingerprint": sys_fp,
                    "reasoning": reasoning,
                    "raw_output": raw_text,
                    "parsed_ok": parsed_ok,
                    "predicted_verdict": pred,
                    "scored_verdict": scored,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "inference_latency_ms": lat_ms,
                },
            )
            print(f"  [{calls_made}/{cap}] {r['example_id']} ({variant}) -> {scored} ({lat_ms} ms)")
            time.sleep(sleep_s)
        except Exception as exc:
            print(f"Stopping cleanly on API error after {calls_made} calls: {exc}")
            break


if __name__ == "__main__":
    main()
