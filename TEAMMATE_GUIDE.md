\# Team Onboarding \& Execution Guide (`rag-judge-robustness`)



Setup instructions, free-tier API key steps, and shard assignments for our 3-person B.Tech project evaluating RAG faithfulness judges under perturbation.



\---



\## 1. Current Project Status (Days 1–2 Complete)



\* \*\*Pinned Models (`config/models.json`):\*\*

&#x20; \* \*\*Judge 1 (SLM on Kaggle T4):\*\* `Qwen/Qwen3-8B-AWQ` at commit SHA `4da05a8edb55c6046cce958586c33b61da07bb79` (`max\_model\_len=4096`, `enable\_thinking=False`).

&#x20; \* \*\*Judge 2 (API):\*\* Google AI Studio `gemini-3.5-flash-lite`.

&#x20; \* \*\*Rewriter (API):\*\* OpenRouter `nvidia/nemotron-3.5-super-vl:free` (with automatic fallback across NVIDIA Nemotron `:free` models).

&#x20; \* \*(Groq / Judge 3 is omitted for the current phase.)\*

\* \*\*Locked Dataset Splits (`data/splits/`):\*\*

&#x20; \* `main\_500.jsonl`: 500 deduplicated RAGTruth items (125 each of QA-Hallucinated, QA-Faithful, Summary-Hallucinated, Summary-Faithful; max worst-case prompt+output length = 3,934 tokens).

&#x20; \* `pilot\_100.jsonl`: 100-item stratified pilot subset (50 Hallucinated + 50 Faithful).

&#x20; \* `reserve\_pool.jsonl`: 1,432 deduplicated reserve items.



\---



\## 2. Team Role \& Shard Assignments



To stay within daily free-tier rate limits without file collisions, each person writes to an isolated shard file (`--shard-index 0`, `1`, or `2`).



| Team Member | Assigned Shard | Local API Tasks | Kaggle T4 Tasks (`GPU T4 x1`) |

| :--- | :---: | :--- | :--- |

| \*\*Member 0 (Gurpreet — API Lead)\*\* | `shard0` | Gemini `V0` (\~167 calls) + OpenRouter pilot rewrites (\~42 calls) + merge \& headroom check | — |

| \*\*Teammate 1\*\* | `shard1` | Gemini `V0` (\~167 calls) + OpenRouter pilot rewrites (\~42 calls) | — |

| \*\*Teammate 2 (Kaggle Lead)\*\* | `shard2` | Gemini `V0` (\~167 calls) + OpenRouter pilot rewrites (\~42 calls) | Run `Qwen3-8B-AWQ` `V0` headroom + offline QA NLI `V4` + Qwen pilot |



> \*\*Important Network Rule:\*\* Each teammate must run their API scripts from their \*\*own laptop and personal mobile hotspot or home Wi-Fi\*\*. Running multiple keys from the same hostel/campus Wi-Fi IP typically triggers shared-IP `HTTP 429` throttling.



\---



\## 3. Local Environment Setup (All Teammates)



\### Step A: Clone the Repository \& Create a Virtual Environment



\*\*Windows (PowerShell):\*\*

```powershell

git clone \[https://github.com/bhavya-pilani/rag-judge-robustness.git](https://github.com/bhavya-pilani/rag-judge-robustness.git)

cd rag-judge-robustness



py -m venv .venv

Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

.\\.venv\\Scripts\\Activate.ps1

python -m pip install google-genai openai pydantic python-dotenv



