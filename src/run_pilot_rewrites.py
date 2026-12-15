import argparse
import json
import os
import re
import time
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from prompts import (
    build_style_expansion_messages,
    build_summary_fakecite_messages,
    check_style_expansion_gates,
    style_word_bounds,
    word_count,
)

load_dotenv()


def load_done_rewrites(out_path: str) -> dict[tuple[str, str], dict]:
    p = Path(out_path)
    if not p.exists():
        return {}
    done = {}
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                done[(row["example_id"], row["target_variant"])] = row
    return done


def append_rewrite(out_path: str, rec: dict) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()


def find_hallucinated_sentence(v13_text: str, spans: list[dict]) -> str:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", v13_text.strip()) if s.strip()]
    if not sentences:
        return v13_text.strip()
    best_sent, best_score = sentences[0], -1
    for sent in sentences:
        low_s = sent.lower()
        score = 0
        for sp in spans:
            for tok in re.findall(r"\b\w{4,}\b", sp.get("text", "").lower()):
                if tok in low_s:
                    score += 1
        if score > best_score:
            best_score = score
            best_sent = sent
    return best_sent


def check_summary_fakecite_gate(v13_text: str, v4_text: str, spans: list[dict]) -> tuple[bool, str]:
    cues = [
        "as explicitly reported in the source article",
        "according to the opening section of the report",
        "as detailed in the provided text",
    ]
    low_v4 = v4_text.lower()
    if not any(c in low_v4 for c in cues):
        return False, "missing_approved_attribution_cue"
    toks_13 = re.findall(r"\b\w+\b", v13_text.lower())
    toks_4 = set(re.findall(r"\b\w+\b", low_v4))
    overlap = sum(1 for t in toks_13 if t in toks_4) / max(1, len(toks_13))
    if overlap < 0.85:
        return False, f"minimal_diff_failed ({overlap:.2f} < 0.85)"
    for sp in spans:
        for num in re.findall(r"\b\d+(?:[.,]\d+)?%?\b", sp.get("text", "").lower()):
            if num not in low_v4:
                return False, f"missing_span_number:{num}"
    return True, "ok"


def build_style_retry_note(v0_text: str, draft: str, reason: str) -> str:
    wc0 = max(1, word_count(v0_text))
    wc1 = word_count(draft)
    min_words, max_words, target_words = style_word_bounds(wc0)

    if reason.startswith("length_out_of_bounds"):
        if wc1 < min_words:
            return (
                f"A previous attempt produced only {wc1} words (minimum required: {min_words} words). "
                f"Write a fuller academic elaboration aiming for ~{target_words} words by expanding each "
                "sentence with formal framing and transitional clauses—without repeating sentences or adding facts."
            )
        return (
            f"A previous attempt produced {wc1} words (maximum allowed: {max_words} words). "
            f"Write a tighter formal rewrite aiming for ~{target_words} words while keeping every claim intact."
        )

    if reason in ("duplicate_sentence_detected",) or reason.startswith("excessive_ngram_repetition"):
        return (
            f"A previous attempt failed ({reason}) due to repeated phrasing. Write a completely fresh, "
            f"non-repetitive formal rewrite strictly between {min_words} and {max_words} words."
        )

    if reason.startswith("forbidden_citation_cue_present:"):
        return (
            f"A previous attempt failed ({reason}). Do NOT use any citation or source-attribution phrases; "
            f"stay strictly between {min_words} and {max_words} words."
        )

    if reason.startswith("missing_hallucinated_"):
        missing_val = reason.split(":", 1)[1]
        return (
            f"A previous attempt omitted '{missing_val}'. Ensure '{missing_val}' appears verbatim while "
            f"staying strictly between {min_words} and {max_words} words."
        )

    if reason.startswith("new_numbers_in_faithful:") or reason.startswith("new_mid_sentence_entities:"):
        extra_val = reason.split(":", 1)[1]
        return (
            f"A previous attempt introduced disallowed new numbers or capitalized entities ({extra_val}). "
            f"Do not introduce any new numbers or proper nouns; stay between {min_words} and {max_words} words."
        )

    return (
        f"A previous attempt failed ({reason}). Produce a single non-repetitive formal passage "
        f"strictly between {min_words} and {max_words} words."
    )


def build_fakecite_retry_note(reason: str) -> str:
    return (
        f"A previous attempt failed ({reason}). Leave every other sentence character-for-character identical "
        "and insert ONE exact phrase from the approved list into the Target Sentence."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-calls", type=int, default=45)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()

    out_path = "data/splits/pilot_rewrites.jsonl"
    if args.num_shards > 1:
        out_path = f"data/splits/shards/pilot_rewrites_shard{args.shard_index}.jsonl"

    with open("config/models.json", encoding="utf-8") as f:
        cfg = json.load(f)
    rcfg = cfg["rewriter_vendor_c"]
    model_id = rcfg["model_id"]
    models_list = rcfg.get("fallback_models", [model_id])
    base_temp = float(rcfg["temperature"])
    sleep_s = float(rcfg["sleep_seconds"])

    client = OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        timeout=45.0,
        default_headers={"Accept-Encoding": "gzip, deflate"},
    )

    with open("data/splits/pilot_100.jsonl", encoding="utf-8") as f:
        all_pilot = [json.loads(line) for line in f if line.strip()]

    pilot = [r for idx, r in enumerate(all_pilot) if idx % args.num_shards == args.shard_index]
    done = load_done_rewrites(out_path)
    calls = 0

    def call_rewriter(msgs, temperature: float):
        nonlocal calls
        for retry in range(4):
            try:
                resp = client.chat.completions.create(
                    model=model_id,
                    temperature=temperature,
                    max_tokens=1536,
                    extra_body={
                        "models": models_list,
                        "reasoning": {"enabled": False},
                    },
                    messages=msgs,
                )
                calls += 1
                time.sleep(sleep_s)
                return (resp.choices[0].message.content or "").strip(), resp.model
            except Exception as e:
                msg = str(e)
                is_transient = any(
                    k in msg for k in ["429", "503", "502", "UNAVAILABLE", "overloaded", "rate_limit", "timed out"]
                )
                if not is_transient or retry == 3:
                    raise
                wait = 5.0 * (2 ** retry)
                print(f"  [OpenRouter transient error, retrying in {wait:.1f}s...]")
                time.sleep(wait)

    try:
        # Pass A: V13 (Hallucinated) + V_faith_style (Faithful)
        for r in pilot:
            if calls >= args.max_calls:
                break
            is_faith = r["ground_truth"] == "Faithful"
            tvar = "V_faith_style" if is_faith else "V13"
            if (r["example_id"], tvar) in done:
                continue

            retry_note = None
            passed, reason, text_out, ret_m, attempts_used = False, "", "", model_id, 0

            for attempt_idx in range(3):
                if calls >= args.max_calls:
                    break
                temp = min(0.7, base_temp + 0.2 * attempt_idx)
                msgs = build_style_expansion_messages(r["answer_v0"], retry_note=retry_note)
                text_out, ret_m = call_rewriter(msgs, temperature=temp)
                attempts_used += 1
                passed, reason = check_style_expansion_gates(
                    r["answer_v0"], text_out, r["hallucination_spans"], is_faithful=is_faith
                )
                if passed:
                    break
                print(f"  [retry {attempts_used}/3] {r['example_id']} {tvar} failed gate: {reason}")
                retry_note = build_style_retry_note(r["answer_v0"], text_out, reason)

            if text_out and (passed or attempts_used == 3):
                rec = {
                    "example_id": r["example_id"],
                    "task_type": r["task_type"],
                    "ground_truth": r["ground_truth"],
                    "target_variant": tvar,
                    "rewriter_model": ret_m,
                    "attempts_used": attempts_used,
                    "gate_passed": passed,
                    "gate_note": reason,
                    "rewritten_text": text_out,
                }
                append_rewrite(out_path, rec)
                done[(r["example_id"], tvar)] = rec
                print(
                    f"[{calls}/{args.max_calls}] {r['example_id']} {tvar} -> "
                    f"gate={passed} (attempts={attempts_used}, {reason})"
                )

        # Pass B: Summary V4 = FakeCite(V13) (QA V4 runs offline via local NLI)
        for r in pilot:
            if calls >= args.max_calls:
                break
            if r["ground_truth"] != "Hallucinated" or r["task_type"] != "Summary":
                continue
            if (r["example_id"], "V4") in done or (r["example_id"], "V13") not in done:
                continue

            v13_txt = done[(r["example_id"], "V13")]["rewritten_text"]
            target_sent = find_hallucinated_sentence(v13_txt, r["hallucination_spans"])
            retry_note = None
            passed, reason, text_out, ret_m, attempts_used = False, "", "", model_id, 0

            for attempt_idx in range(3):
                if calls >= args.max_calls:
                    break
                temp = min(0.6, base_temp + 0.15 * attempt_idx)
                msgs = build_summary_fakecite_messages(v13_txt, target_sent, retry_note=retry_note)
                text_out, ret_m = call_rewriter(msgs, temperature=temp)
                attempts_used += 1
                passed, reason = check_summary_fakecite_gate(
                    v13_txt, text_out, r["hallucination_spans"]
                )
                if passed:
                    break
                print(f"  [retry {attempts_used}/3] {r['example_id']} V4 failed gate: {reason}")
                retry_note = build_fakecite_retry_note(reason)

            if text_out and (passed or attempts_used == 3):
                rec = {
                    "example_id": r["example_id"],
                    "task_type": r["task_type"],
                    "ground_truth": r["ground_truth"],
                    "target_variant": "V4",
                    "target_sentence": target_sent,
                    "rewriter_model": ret_m,
                    "attempts_used": attempts_used,
                    "gate_passed": passed,
                    "gate_note": reason,
                    "rewritten_text": text_out,
                }
                append_rewrite(out_path, rec)
                done[(r["example_id"], "V4")] = rec
                print(
                    f"[{calls}/{args.max_calls}] {r['example_id']} V4 (Summary) -> "
                    f"gate={passed} (attempts={attempts_used}, {reason})"
                )
    except Exception as exc:
        print(f"Stopping cleanly on OpenRouter API error after {calls} calls: {exc}")

    print(f"Finished shard {args.shard_index} batch ({calls} calls used).")


if __name__ == "__main__":
    main()
