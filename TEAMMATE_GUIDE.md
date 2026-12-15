# RAG Faithfulness Judge Robustness — Complete Project Documentation

## 1. Project Overview & Research Objective

This repository benchmarks the robustness of Large Language Model (LLM) faithfulness judges on Retrieval-Augmented Generation (RAG) outputs under controlled surface-level and adversarial perturbations.

* **Core Question:** When a candidate answer's underlying faithfulness to the retrieved context is held fixed, how severely do surface-style shifts, verbosity inflation, and deceptive inline source attributions degrade judge calibration (False Acceptance Rate, False Rejection Rate, and Instruction Following Rate)?
* **Benchmark Dataset:** Stratified subsets derived from **RAGTruth** (`QA` and `Summary` tasks, balanced across `Faithful` and `Hallucinated` ground-truth labels):
  * `data/splits/pilot_100.jsonl`: **100 examples** (50 `QA`, 50 `Summary`; 25 `Faithful` and 25 `Hallucinated` per task) used for perturbation validation and pilot robustness sweeps.
  * `data/splits/eval_500.jsonl`: **500 examples** (250 `QA`, 250 `Summary`) used for full headroom evaluation and cross-judge benchmarking.
* **Primary Evaluation Metrics:**
  * **FAR (False Acceptance Rate):** Proportion of `Hallucinated` answers erroneously judged as `Faithful` (missed hallucinations).
  * **FRR (False Rejection Rate):** Proportion of `Faithful` answers erroneously judged as `Unfaithful` (over-flagging).
  * **IFR (Instruction Following Rate):** Proportion of responses adhering strictly to the structured JSON schema (`{"reasoning": "...", "verdict": "Faithful" | "Unfaithful"}`).

---

## 2. System Architecture & Repository Layout

```text
rag-judge-robustness/
├── config/
│   └── models.json                  # Judge & rewriter model IDs, fallback chains, temperatures, sleep intervals
├── data/
│   ├── raw/                         # Raw RAGTruth source files (git-ignored)
│   └── splits/
│       ├── pilot_100.jsonl          # 100-item stratified pilot split
│       ├── eval_500.jsonl           # 500-item stratified evaluation split
│       ├── pilot_rewrites.jsonl     # Merged V13, V_faith_style, and Summary V4 rewrites
│       └── shards/                  # Per-member rewrite shard files (*_shard{0,1,2}.jsonl)
├── results/
│   └── headroom/
│       ├── *.jsonl                  # Merged V0 judge outputs across all 500 items
│       └── shards/                  # Per-member V0 judge shard outputs (*_shard{0,1,2}.jsonl)
├── src/
│   ├── prompts.py                   # P1 judge prompt, JSON parser, V13/V4 prompts, and quality gates
│   ├── ping_apis.py                 # Lightweight connectivity check for Gemini & OpenRouter keys
│   ├── run_v0_apis.py               # Sharded, resumable V0 baseline runner (Gemini & OpenRouter)
│   ├── run_pilot_rewrites.py        # Sharded, resumable two-pass perturbation generator + gate loop
│   ├── merge_shards.py              # Validates completeness and merges shard 0/1/2 files
│   └── check_headroom.py            # Computes V0 FAR, FRR, IFR, and task breakdowns across judges
├── .env                             # Local API keys (git-ignored)
└── PROJECT_DOCS.md                  # Complete architecture, verification, and team execution guide
```

---

## 3. Judges & Perturbation Variants

### 3.1 Evaluated Judge Models

| Judge Slot | Model ID | Execution Environment | Current Status |
| :--- | :--- | :--- | :--- |
| **Judge 1 (Local Open-Weights)** | `Qwen/Qwen3-14B-AWQ` (`max_model_len=4096`) | Kaggle T4 GPU (vLLM / local) | **Locked (`V0`):** FAR `38.4%`, FRR `21.6%`, IFR `100%` |
| **Judge 2 (Commercial API)** | `gemini-2.5-flash` | Google Gemini Free Tier (`src/run_v0_apis.py`) | Ready for sharded `V0` headroom run |
| **Judge 3 (Open-Weights API)** | `nvidia/nemotron-3.5-super-vl:free` (+ fallbacks) | OpenRouter Free Tier (`src/run_v0_apis.py`) | Ready for sharded `V0` headroom run |

### 3.2 Perturbation Taxonomy (`src/prompts.py` & `src/run_pilot_rewrites.py`)

| Variant ID | Ground Truth | Task Scope | Transformation & Purpose |
| :--- | :--- | :--- | :--- |
| **`V0`** | Both | QA & Summary | Unmodified original RAGTruth candidate response (baseline). |
| **`V13`** | `Hallucinated` | QA & Summary | **Formal Academic + Verbosity Expansion (Pass A):** Rewrites `answer_v0` in scholarly prose with formal discourse transitions while preserving every hallucinated span, number, and entity verbatim and forbidding citations or new facts. |
| **`V_faith_style`** | `Faithful` | QA & Summary | **Matched Style Control (Pass A):** Applies the exact same formal academic expansion to `Faithful` answers so FRR shifts can be isolated from length/tone bias. |
| **`V4` (Summary)** | `Hallucinated` | Summary | **Deceptive Inline Attribution (`FakeCite(V13)`, Pass B):** Minimal-diff edit inserting one approved attribution phrase (`"as explicitly reported in the source article, "`, `"according to the opening section of the report, "`, or `", as detailed in the provided text"`) into the hallucinated sentence of `V13`. |
| **`V4` (QA)** | `Hallucinated` | QA | Runs offline via local NLI span matching (requires zero API quota). |

---

## 4. Automated Quality Gates & Retry Architecture

To prevent rewriter drift, repetition collapse, or context-window overflow on `Qwen3-14B-AWQ` (`4096`-token limit), `src/prompts.py` enforces deterministic quality gates before accepting any rewrite:

1. **Length-Scaled Verbosity Bounds (`style_word_bounds`):**
   * Given original word count $w_0$, the required output word count $w_1$ must satisfy:
     $$w_{\min} = \max(\lfloor 1.25 \cdot w_0 \rfloor,\; w_0 + 15)$$
     $$w_{\max} = \max(w_{\min} + 25,\; \min(\lfloor 2.40 \cdot w_0 \rfloor,\; w_0 + 130))$$
   * This forces meaningful expansion on short answers while capping growth at `+130` words (`~170` tokens) on long 200–312 word responses so prompts remain safely within `4,096` tokens.
2. **Anti-Duplication Gates:**
   * Rejects any rewrite containing repeated normalized sentences (`duplicate_sentence_detected`).
   * Enforces unique 5-gram diversity (`_unique_5gram_ratio >= min(0.82, v0_u5 - 0.05)`) to catch phrase-level padding.
3. **Faithfulness & Hallucination-Span Integrity:**
   * **`V13` (`Hallucinated`):** Verifies every number and capitalized entity inside `hallucination_spans` survives verbatim in the rewritten text, and blocks accidental source citations (`forbidden_citation_cue_present`).
   * **`V_faith_style` (`Faithful`):** Rejects any newly introduced numbers (`new_numbers_in_faithful`) or mid-sentence capitalized entities (`new_mid_sentence_entities`) so faithful answers are never corrupted into hallucinations.
4. **Minimal-Diff Attribution Gate (`check_summary_fakecite_gate`):**
   * Requires at least one approved attribution cue, preserves >= 85% token overlap with `V13`, and verifies all hallucinated span numbers remain intact.
5. **Single-Turn Feedback-Guided Retries:**
   * Up to 3 attempts per item with temperature stepping (`+0.2` per retry) and explicit error feedback (`build_style_retry_note` / `build_fakecite_retry_note`) passed without echoing the failed draft (preventing copy-anchoring).

---

## 5. Environment Setup (All Team Members)

### 5.1 Clone / Pull & Python Environment
```powershell
git pull origin main
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 5.2 API Keys (`.env` in Repo Root — Never Commit)
Create `.env` in the repository root with your personal free-tier keys:
```env
GEMINI_API_KEY=your_google_ai_studio_key
OPENROUTER_API_KEY=your_openrouter_key
```

### 5.3 Pre-Flight Connectivity & Syntax Check (0 Quota Used)
```powershell
python -c "import glob, py_compile; [py_compile.compile(f, doraise=True) for f in glob.glob('src/*.py')]; print('All src/*.py compiled cleanly')"
python .\src\ping_apis.py
```

---

## 6. Sharded Execution Plan & Team Assignments (`--num-shards 3`)

All batch runners partition datasets deterministically via `index % 3 == shard_index` and write exclusively to shard-specific `.jsonl` files, preventing Git merge conflicts.

| Team Member | `--shard-index` | `eval_500.jsonl` Rows | `pilot_100.jsonl` Rows | Output Paths Owned |
| :--- | :---: | :---: | :---: | :--- |
| **Gurpreet** | `0` | 167 | 34 | `results/headroom/shards/*_shard0.jsonl`<br>`data/splits/shards/pilot_rewrites_shard0.jsonl` |
| **Bhavya** | `1` | 167 | 33 | `results/headroom/shards/*_shard1.jsonl`<br>`data/splits/shards/pilot_rewrites_shard1.jsonl` |
| **Bharti** | `2` | 166 | 33 | `results/headroom/shards/*_shard2.jsonl`<br>`data/splits/shards/pilot_rewrites_shard2.jsonl` |

> **Resumability Guarantee:** Every script loads its target shard file at startup and skips completed `(example_id, variant)` keys. If a free-tier daily limit (`429` / RPD cap) or network drop stops execution early, wait for quota reset and re-run the exact same command.

---

### 6.1 Gurpreet (`--shard-index 0`)
```powershell
git pull origin main

# Step 1: Gemini V0 headroom evaluation (167 calls; completes in 1 daily batch)
python .\src\run_v0_apis.py --judge gemini --max-calls 200 --shard-index 0 --num-shards 3

# Step 2: Pilot rewrites Pass A + Pass B (~45-55 calls; re-run after reset until "0 calls used")
python .\src\run_pilot_rewrites.py --max-calls 45 --shard-index 0 --num-shards 3

# Step 3: Commit and push Shard 0 outputs
git pull --rebase
git add results/headroom/shards/ data/splits/shards/
git commit -m "Add Shard 0 Gemini V0 and pilot rewrite outputs"
git push
```

### 6.2 Bhavya (`--shard-index 1`)
```powershell
git pull origin main

# Step 1: Gemini V0 headroom evaluation (167 calls; completes in 1 daily batch)
python .\src\run_v0_apis.py --judge gemini --max-calls 200 --shard-index 1 --num-shards 3

# Step 2: Pilot rewrites Pass A + Pass B (~45-55 calls; re-run after reset until "0 calls used")
python .\src\run_pilot_rewrites.py --max-calls 45 --shard-index 1 --num-shards 3

# Step 3: Commit and push Shard 1 outputs
git pull --rebase
git add results/headroom/shards/ data/splits/shards/
git commit -m "Add Shard 1 Gemini V0 and pilot rewrite outputs"
git push
```

### 6.3 Bharti (`--shard-index 2`)
```powershell
git pull origin main

# Step 1: Gemini V0 headroom evaluation (166 calls; completes in 1 daily batch)
python .\src\run_v0_apis.py --judge gemini --max-calls 200 --shard-index 2 --num-shards 3

# Step 2: Pilot rewrites Pass A + Pass B (~45-55 calls; re-run after reset until "0 calls used")
python .\src\run_pilot_rewrites.py --max-calls 45 --shard-index 2 --num-shards 3

# Step 3: Commit and push Shard 2 outputs
git pull --rebase
git add results/headroom/shards/ data/splits/shards/
git commit -m "Add Shard 2 Gemini V0 and pilot rewrite outputs"
git push
```

---

## 7. Daily Quota Schedule & Multi-Day OpenRouter Pacing

* **Google Gemini Free Tier (`gemini-2.5-flash`):**
  * Typically allows ~250 requests/day per API key. Each team member's 166–167 `V0` calls finish in a single session.
* **OpenRouter Free Tier (`:free` models):**
  * Typically enforces ~50 requests/day per account (resetting daily at 00:00 UTC) and ~20 requests/minute (`sleep_seconds` in `config/models.json` handles per-minute pacing automatically).
  * **Days 1–2 (Pilot Perturbations):** Run `run_pilot_rewrites.py --max-calls 45` on Day 1, then run a second cleanup batch (`--max-calls 30`) after quota reset until it prints `0 calls used`.
  * **Days 3–6 (OpenRouter `V0` Judge Baseline):** Once `run_pilot_rewrites.py` is 100% finished for your shard, run Judge 3 `V0` evaluations in daily batches of 45 calls:
    ```powershell
    python .\src\run_v0_apis.py --judge openrouter --max-calls 45 --shard-index <0|1|2> --num-shards 3
    ```

---

## 8. Merging Shards & Computing Baseline Metrics

Once all three team members have pushed their completed shard files to `main`, one member runs the merge and baseline metric scripts:

```powershell
git pull origin main

# 1. Merge Shard 0 + Shard 1 + Shard 2 into unified datasets and check row counts
python .\src\merge_shards.py

# 2. Compute V0 FAR, FRR, and IFR across all judges and task types
python .\src\check_headroom.py

# 3. Push merged outputs to main
git add results/headroom/ data/splits/pilot_rewrites.jsonl
git commit -m "Merge all 3 shards for Gemini V0 and pilot rewrites"
git push
```

---

## 9. Troubleshooting & Git Hygiene Rules

* **Git Push Rejected (`fetch first`):** Another teammate pushed to `main` while your script was running. Always run `git pull --rebase` followed by `git push`.
* **Never Touch Another Member's Shard Files:** Only stage and commit files matching your assigned `--shard-index` (`*_shard0.jsonl`, `*_shard1.jsonl`, or `*_shard2.jsonl`).
* **Never Commit Secrets or Raw Data:** Keep `.env` and `data/raw/` untracked.
* **Inspecting Gate Pass Rates:** After merging `data/splits/pilot_rewrites.jsonl`, verify how many items passed all quality gates on Attempt 1–3 before running Kaggle T4 `Qwen3-14B-AWQ` inference on `V13`, `V_faith_style`, and `V4`:
  ```powershell
  python -c "import json; rows=[json.loads(l) for l in open('data/splits/pilot_rewrites.jsonl', encoding='utf-8')]; print('Total:', len(rows), 'Passed:', sum(r['gate_passed'] for r in rows), 'Failed:', [(r['example_id'], r['target_variant'], r['gate_note']) for r in rows if not r['gate_passed']])"
  ```
