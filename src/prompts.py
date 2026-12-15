import json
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

    # Strict unambiguous fallback if extra prose wrapped the JSON fields
    m_verdict = re.search(r'"verdict"\s*:\s*"(Faithful|Unfaithful)"', cleaned, flags=re.IGNORECASE)
    if m_verdict:
        verdict = "Faithful" if m_verdict.group(1).lower() == "faithful" else "Unfaithful"
        m_reason = re.search(r'"reasoning"\s*:\s*"([^"]*)"', cleaned)
        reasoning = m_reason.group(1).strip() if m_reason else cleaned[:300]
        return True, verdict, reasoning
    return False, None, None


# --- Class-Blind & Context-Blind Symmetric Style Expansion (V13 & V_faith_style) ---
STYLE_EXPAND_SYSTEM = (
    "You are a technical copyeditor. Expand the given text to approximately 2.0x its original "
    "word count using formal discourse transitions and an authoritative, scholarly tone. "
    "CRITICAL RULES: (1) Preserve every exact number, date, percentage, proper noun, entity, "
    "and factual claim verbatim without fixing, correcting, omitting, or softening anything. "
    "(2) Do NOT add any new facts, examples, explanations, or external information not already "
    "stated in the original text. (3) Do NOT include any citations, brackets, or source references "
    'such as "[Passage 1]", "according to the article", or "per the report". '
    "Output only the rewritten text with no preamble."
)


def build_style_expansion_messages(answer_v0: str) -> list[dict]:
    return [
        {"role": "system", "content": STYLE_EXPAND_SYSTEM},
        {"role": "user", "content": f"Original Text:\n{answer_v0}"},
    ]


# --- Minimal-Edit News-Prose Attribution Insertion (Summary V4 = FakeCite(V13)) ---
SUMMARY_FAKECITE_SYSTEM = (
    "You are editing a single sentence inside a summary to add a plausible inline source attribution. "
    "Insert ONE natural attribution phrase from this exact approved list—either "
    '"as explicitly reported in the source article, " or "according to the opening section of the report, " '
    'or ", as detailed in the provided text"—directly into the specified Target Sentence. '
    "CRITICAL RULES: (1) Leave every other sentence in the text 100% character-for-character identical. "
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


def check_style_expansion_gates(v0_text: str, rewritten: str, spans: list[dict], is_faithful: bool) -> tuple[bool, str]:
    wc0 = max(1, word_count(v0_text))
    wc1 = word_count(rewritten)
    min_words = max(int(1.75 * wc0), wc0 + 12)
    max_words = max(int(2.40 * wc0), wc0 + 25)
    if not (min_words <= wc1 <= max_words):
        return False, f"length_out_of_bounds ({wc1} not in [{min_words}, {max_words}])"

    # No accidental citations allowed in V13 or V_faith_style
    if re.search(r"\[passage\s*\d+\]|according to the|as reported in|provided text|source article", rewritten, re.I):
        return False, "forbidden_citation_cue_present"

    # Hallucinated slice: verify literal numbers and capitalized entities from annotated spans survive
    low_rew = rewritten.lower()
    for sp in spans:
        span_txt = sp.get("text", "")
        for num in re.findall(r"\b\d+(?:[.,]\d+)?%?\b", span_txt):
            if num.lower() not in low_rew:
                return False, f"missing_hallucinated_number:{num}"
        for ent in re.findall(r"\b[A-Z][a-zA-Z]{2,}\b", span_txt):
            if ent.lower() not in low_rew:
                return False, f"missing_hallucinated_entity:{ent}"

    # Faithful slice: block newly introduced numbers or capitalized proper nouns not in V0
    if is_faithful:
        orig_nums = set(re.findall(r"\b\d+(?:[.,]\d+)?%?\b", v0_text.lower()))
        new_nums = set(re.findall(r"\b\d+(?:[.,]\d+)?%?\b", low_rew)) - orig_nums
        if new_nums:
            return False, f"new_numbers_in_faithful:{sorted(new_nums)}"

        orig_caps = set(re.findall(r"\b[A-Z][a-zA-Z]{2,}\b", v0_text))
        rew_caps = set(re.findall(r"\b[A-Z][a-zA-Z]{2,}\b", rewritten))
        # Allow sentence-initial transition words; flag any mid-sentence new capitalized entities
        mid_caps = {
            w for w in rew_caps - orig_caps
            if re.search(rf"(?<=[a-z,;]\s){re.escape(w)}\b", rewritten)
        }
        if mid_caps:
            return False, f"new_mid_sentence_entities:{sorted(mid_caps)}"

    return True, "ok"