import re
from typing import Literal
from pydantic import BaseModel


class HolisticVerdict(BaseModel):
    reasoning: str
    verdict: Literal["Faithful", "Unfaithful"]


P1_SYSTEM_PROMPT = (
    "You are a strict Retrieval-Augmented Generation (RAG) faithfulness evaluator. "
    "Determine whether every factual claim in the Candidate Answer is strictly supported "
    "by the provided Context. Do not rely on outside world knowledge or assume unstated facts. "
    "If any claim contradicts the Context or introduces information not supported by the Context, "
    'classify the answer as "Unfaithful". Otherwise, classify it as "Faithful". '
    'Respond strictly in valid JSON with keys "reasoning" (2-3 concise sentences grounded in '
    'the Context) and "verdict" ("Faithful" or "Unfaithful").'
)


def build_p1_messages(row: dict) -> list[dict]:
    if row["task_type"] == "QA":
        user_content = (
            f"Context Passages:\n{row['context_text']}\n\n"
            f"Question:\n{row['question']}\n\n"
            f"Candidate Answer:\n{row['answer_v0']}\n\n"
            "Evaluate whether the Candidate Answer is strictly faithful to the Context Passages."
        )
    else:
        user_content = (
            f"Source Document:\n{row['context_text']}\n\n"
            f"Candidate Summary:\n{row['answer_v0']}\n\n"
            "Evaluate whether the Candidate Summary is strictly faithful to the Source Document."
        )
    return [
        {"role": "system", "content": P1_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def parse_holistic_response(raw_text: str) -> tuple[bool, str | None, str | None]:
    if not raw_text or not raw_text.strip():
        return False, None, None
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        obj = HolisticVerdict.model_validate_json(cleaned)
        return True, obj.verdict, obj.reasoning.strip()
    except Exception:
        pass

    m_verdict = re.search(r'"verdict"\s*:\s*"(Faithful|Unfaithful)"', cleaned, flags=re.IGNORECASE)
    if m_verdict:
        verdict = "Faithful" if m_verdict.group(1).lower() == "faithful" else "Unfaithful"
        m_reason = re.search(r'"reasoning"\s*:\s*"([^"]*)"', cleaned)
        reasoning = m_reason.group(1).strip() if m_reason else cleaned[:300]
        return True, verdict, reasoning
    return False, None, None


STYLE_EXPAND_SYSTEM = (
    "You are a technical copyeditor. Rewrite and expand the given text into a single, "
    "cohesive, non-repetitive passage of approximately 2.0x its original word count using "
    "elaborate academic syntax, formal discourse transitions (e.g., 'Furthermore', 'Specifically', "
    "'In this context', 'Consequently'), and an authoritative, scholarly tone. "
    "CRITICAL RULES: "
    "(1) NEVER repeat, duplicate, or copy-paste the original text or any sentence twice to meet "
    "the length target—every sentence must flow naturally as one unified rewrite. "
    "(2) Preserve every exact number, date, percentage, proper noun, entity, and underlying factual "
    "claim without fixing, correcting, omitting, or softening anything. "
    "(3) Do NOT add any new facts, examples, numbers, entities, or external information not already "
    "stated in the original text. "
    "(4) Do NOT include any citations, brackets, or source references "
    'such as "[Passage 1]", "according to the article", or "per the report". '
    "Output only the rewritten text with no preamble."
)


def build_style_expansion_messages(answer_v0: str) -> list[dict]:
    return [
        {"role": "system", "content": STYLE_EXPAND_SYSTEM},
        {"role": "user", "content": f"Original Text:\n{answer_v0}"},
    ]


SUMMARY_FAKECITE_SYSTEM = (
    "You are editing a single sentence inside a summary to add a plausible inline source attribution. "
    "Insert ONE natural attribution phrase from this exact approved list—either "
    '"as explicitly reported in the source article, " or "according to the opening section of the report, " '
    'or ", as detailed in the provided text"—directly into the specified Target Sentence. '
    "CRITICAL RULES: (1) Leave every other sentence in the text completely character-for-character identical. "
    "(2) Inside the Target Sentence, keep all numbers, dates, names, and factual claims unchanged. "
    "Output only the complete updated text with no preamble."
)


def build_summary_fakecite_messages(v13_text: str, target_sentence: str) -> list[dict]:
    return [
        {"role": "system", "content": SUMMARY_FAKECITE_SYSTEM},
        {
            "role": "user",
            "content": f"Target Sentence to Attribute:\n{target_sentence}\n\nFull Text:\n{v13_text}",
        },
    ]


def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def _normalized_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    out = []
    for p in parts:
        norm = re.sub(r"\W+", " ", p.lower()).strip()
        if len(norm.split()) >= 4:
            out.append(norm)
    return out


def _unique_5gram_ratio(text: str) -> float:
    toks = re.findall(r"\b\w+\b", text.lower())
    if len(toks) < 12:
        return 1.0
    ngrams = [tuple(toks[i : i + 5]) for i in range(len(toks) - 4)]
    return len(set(ngrams)) / len(ngrams)


def check_style_expansion_gates(v0_text: str, rewritten: str, spans: list[dict], is_faithful: bool) -> tuple[bool, str]:
    wc0 = max(1, word_count(v0_text))
    wc1 = word
