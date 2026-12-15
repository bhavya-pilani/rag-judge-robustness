import json
import time
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams
from logger import append_log_row, load_completed_keys
from prompts import HolisticVerdict, build_p1_messages, parse_holistic_response

LOG_PATH = "results/headroom/v0_qwen3_8b.jsonl"
BATCH_SIZE = 32


def main():
    with open("config/models.json", encoding="utf-8") as f:
        cfg = json.load(f)
    jcfg = cfg["judge_1_slm"]
    repo_id = jcfg["repo_id"]
    sha = jcfg["hf_commit_sha"]
    model_label = f"{repo_id}@{sha[:8]}"

    with open("data/splits/main_500.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    completed = load_completed_keys(LOG_PATH)
    pending = []
    for r in rows:
        variant = "V0" if r["ground_truth"] == "Hallucinated" else "V0_faith"
        if (r["example_id"], variant, "P1_holistic", model_label) not in completed:
            pending.append((r, variant))

    print(f"Total rows: {len(rows)} | Already logged: {len(completed)} | Pending: {len(pending)}")
    if not pending:
        return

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
    params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=512,
        structured_outputs=StructuredOutputsParams(json=HolisticVerdict.model_json_schema()),
    )

    for start in range(0, len(pending), BATCH_SIZE):
        chunk = pending[start : start + BATCH_SIZE]
        prompts = [
            tok.apply_chat_template(
                build_p1_messages(r),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=jcfg["enable_thinking"],
            )
            for r, _ in chunk
        ]
        t0 = time.perf_counter()
        outputs = llm.generate(prompts, params)
        batch_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = round(batch_ms / len(chunk), 1)

        for (r, variant), out in zip(chunk, outputs):
            raw_text = out.outputs[0].text
            parsed_ok, pred, reasoning = parse_holistic_response(raw_text)
            scored = pred if parsed_ok else ("Faithful" if r["ground_truth"] == "Hallucinated" else "Unfaithful")

            append_log_row(
                LOG_PATH,
                {
                    "example_id": r["example_id"],
                    "source_id": r["source_id"],
                    "task_type": r["task_type"],
                    "ground_truth": r["ground_truth"],
                    "primary_axis": r["primary_axis"],
                    "severity_axis": r["severity_axis"],
                    "variant": variant,
                    "pipeline": "P1_holistic",
                    "model": model_label,
                    "system_fingerprint": None,
                    "reasoning": reasoning,
                    "raw_output": raw_text,
                    "parsed_ok": parsed_ok,
                    "predicted_verdict": pred,
                    "scored_verdict": scored,
                    "input_tokens": len(out.prompt_token_ids),
                    "output_tokens": len(out.outputs[0].token_ids),
                    "inference_latency_ms": per_item_ms,
                },
            )
        print(f"Flushed {min(start + BATCH_SIZE, len(pending))}/{len(pending)} items...")


if __name__ == "__main__":
    main()