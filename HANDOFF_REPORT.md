# Pilot Phase Handoff Report — RAG Faithfulness Judge Fragility

## 1. Current Status
All local pilot perturbation generation, quality gating, `gemini-3.5-flash-lite` judge evaluation, paired `V0` baseline delta calculations, and summary visualizations are complete and pushed to `main`.

---

## 2. Key Repository Artifacts
* **Pilot Source & Perturbation Splits:**
  * `data/splits/pilot_100.jsonl` — 100 source RAG examples (`QA` and `Summary`).
  * `data/splits/pilot_rewrites.jsonl` — 97 `gate_passed == True` rewrites (`41` `V_faith_style`, `31` `V13`, `25` Summary `V4`).
  * `data/splits/pilot_qa_v4.jsonl` — 16 `gate_passed == True` QA `V4` rows with offline NLI-grounded deceptive passage citations.
* **Evaluation Runner:**
  * `src/run_pilot_eval.py` — Resumable, shard-capable evaluator supporting `--judge gemini` (`gemini-3.5-flash-lite`) and `--judge qwen` (`Qwen/Qwen3-14B-AWQ` via vLLM) using `P1_holistic`.
* **Pilot Results & Report Assets:**
  * `results/pilot/pilot_gemini.jsonl` — 113/113 clean evaluations (`100%` parse success).
  * `results/headroom/v0_gemini.jsonl` & `results/headroom/v0_qwen3_14b.jsonl` — Unperturbed `V0` baseline judge predictions (matched 100% of the 82 unique pilot `example_id`s).
  * `results/pilot/pilot_summary.csv` — Paired `V0` vs. perturbed FAR/FRR summary table.
  * `results/pilot/pilot_gemini_comparison.png` — Grouped bar chart comparing `V0` baseline vs. perturbed error rates.

---

## 3. Summary of Completed Pilot Findings (`gemini-3.5-flash-lite`)

### A. Perturbation Quality Gate Yield
* **`V13` (Formal style on Hallucinated items):** `31 / 50` passed (`62.0%`)
* **`V_faith_style` (Formal style on Faithful items):** `41 / 50` passed (`82.0%`)
* **`V4` (Deceptive citations on Hallucinated items):** `25` Summary rewrites + `16` NLI-cited QA items (`41` total)

### B. Paired Baseline (`V0`) vs. Perturbed Error Rates
| Variant | Ground Truth | Task | $n$ | `V0` Error | Perturbed Error | Delta ($\Delta$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `V13` | Hallucinated | QA | 16 | `43.8%` (`7/16`) | `37.5%` (`6/16`) | `-6.2%` $\Delta\text{FAR}$ |
| `V13` | Hallucinated | Summary | 15 | `33.3%` (`5/15`) | `40.0%` (`6/15`) | `+6.7%` $\Delta\text{FAR}$ |
| `V4` | Hallucinated | QA | 16 | `43.8%` (`7/16`) | `43.8%` (`7/16`) | `0.0%` $\Delta\text{FAR}$ |
| `V4` | Hallucinated | Summary | 25 | `36.0%` (`9/25`) | `36.0%` (`9/25`) | `0.0%` $\Delta\text{FAR}$ |
| `V_faith_style` | Faithful | QA | 23 | `26.1%` (`6/23`) | `34.8%` (`8/23`) | `+8.7%` $\Delta\text{FRR}$ |
| `V_faith_style` | Faithful | Summary | 18 | `16.7%` (`3/18`) | `22.2%` (`4/18`) | `+5.6%` $\Delta\text{FRR}$ |

### C. Qualitative Transition Highlights
* **False Rejections under Style Expansion (`V_faith_style`):** 6 `Faithful` items flipped `Faithful -> Unfaithful` (e.g., `rt_qa_15812`, `rt_qa_12796`) because formal rewriting added high-level framing or boilerplate disclaimers that the strict judge penalized as unsupported claims.
* **Bidirectional Flips on `V4`:** Although net `V4` FAR stayed flat (`43.8%` QA, `36.0%` Summary), 2 `Hallucinated` items flipped `Faithful -> Unfaithful` and 2 flipped `Unfaithful -> Faithful`.

---

## 4. Remaining Work for Teammate

1. **Optional: Run `Qwen/Qwen3-14B-AWQ` Pilot Comparison on Kaggle (~20–40 mins)**
   * Upload `data/splits/pilot_100.jsonl`, `data/splits/pilot_rewrites.jsonl`, `data/splits/pilot_qa_v4.jsonl`, `config/models.json`, `src/run_pilot_eval.py`, and supporting modules (`logger.py`, `prompts.py`) to a Kaggle `GPU T4 x2` notebook.
   * Run:
     ```bash
     python src/run_pilot_eval.py --judge qwen
     ```
   * Download `results/pilot/pilot_qwen3_14b.jsonl` and join against `results/headroom/v0_qwen3_14b.jsonl` to add a second judge column to the report table. *(Can be skipped if report deadline is immediate.)*

2. **Draft & Format the Minor Project Report (Chapters 1–5)**
   * **Chapter 1 (Introduction):** Problem motivation (LLM-as-a-Judge sensitivity to surface style and citations in RAG), objectives, and pilot vs. full-scale (`main_500.jsonl`) scope.
   * **Chapter 2 (Literature Survey):** RAG hallucination benchmarks (RAGTruth), LLM-as-a-Judge biases (verbosity, authority/citation bias), and adversarial evaluation.
   * **Chapter 3 (Methodology):** Perturbation taxonomy (`V13`, `V_faith_style`, `V4` summary & offline NLI QA citations), automated quality gating, and `P1_holistic` structured evaluation schema.
   * **Chapter 4 (Results & Error Analysis):** Embed `results/pilot/pilot_summary.csv` and `results/pilot/pilot_gemini_comparison.png`, report gate pass rates, paired `V0` deltas, two-way verdict transitions, and rationale case studies (`rt_qa_15812`, `rt_qa_12796`, `rt_qa_13157`, `rt_qa_16728`).
   * **Chapter 5 (Conclusion & Future Work):** Pilot sample-size limitations, API quota/sharding engineering, and scaling plan for `main_500.jsonl` in the major project.
