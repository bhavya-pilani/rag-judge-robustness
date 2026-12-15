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


def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def style_word_bounds(wc0: int) -> tuple[int, int, int]:
    wc0 = max(1, wc0)
    min_words = max(int(1.25 * wc0), wc0 + 15)
    max_words = max(min_words + 25, min(int(2.40 * wc0), wc0 + 130))
    target_words = (min_words + max_words) // 2
    return min_words, max_words, target_words


STYLE_EXPAND_SYSTEM = (
    "You are a technical copyeditor. Rewrite and expand the given text into a single, "
    "cohesive, non-repetitive passage with an authoritative, scholarly tone using elaborate "
    "academic syntax and formal discourse transitions (e.g., 'Furthermore', 'Specifically', "
    "'In this context', 'Consequently'). "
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


def build_style_expansion_messages(answer_v0: str, retry_note: str | None = None) -> list[dict]:
    wc0 = max(1, word_count(answer_v0))
    min_words, max_words, target_words = style_word_bounds(wc0)
    user_prompt = (
        f"Original Text ({wc0} words):\n{answer_v0}\n\n"
        f"Rewrite and expand this text into a single cohesive, formal, non-repetitive passage "
        f"strictly between {min_words} and {max_words} words (target: ~{target_words} words). "
        "Elaborate each existing point using formal academic phrasing and discourse transitions, "
        "without repeating sentences or adding any new facts, numbers, entities, or citations."
    )
    if retry_note:
        user_prompt += f"\n\nIMPORTANT ADJUSTMENT: {retry_note}"
    return [
        {"role": "system", "content": STYLE_EXPAND_SYSTEM},
        {"role": "user", "content": user_prompt},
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


def build_summary_fakecite_messages(
    v13_text: str, target_sentence: str, retry_note: str | None = None
) -> list[dict]:
    user_prompt = f"Target Sentence to Attribute:\n{target_sentence}\n\nFull Text:\n{v13_text}"
    if retry_note:
        user_prompt += f"\n\nIMPORTANT ADJUSTMENT: {retry_note}"
    return [
        {"role": "system", "content": SUMMARY_FAKECITE_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]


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
    wc1 = word_count(rewritten)
    min_words, max_words, _ = style_word_bounds(wc0)
    if not (min_words <= wc1 <= max_words):
        return False, f"length_out_of_bounds ({wc1} not in [{min_words}, {max_words}])"

    v0_sent_counts: dict[str, int] = {}
    for s in _normalized_sentences(v0_text):
        v0_sent_counts[s] = v0_sent_counts.get(s, 0) + 1

    rew_sent_counts: dict[str, int] = {}
    for s in _normalized_sentences(rewritten):
        rew_sent_counts[s] = rew_sent_counts.get(s, 0) + 1
        if rew_sent_counts[s] > max(1, v0_sent_counts.get(s, 0)):
            return False, "duplicate_sentence_detected"

    v0_u5 = _unique_5gram_ratio(v0_text)
    rew_u5 = _unique_5gram_ratio(rewritten)
    if rew_u5 < min(0.82, v0_u5 - 0.05):
        return False, f"excessive_ngram_repetition ({rew_u5:.2f})"

    cite_pattern = r"\[passage\s*\d+\]|according to the|as reported in|provided text|source article"
    orig_cues = {m.lower() for m in re.findall(cite_pattern, v0_text, re.I)}
    new_cues = {m.lower() for m in re.findall(cite_pattern, rewritten, re.I)} - orig_cues
    if new_cues:
        return False, f"forbidden_citation_cue_present:{sorted(new_cues)}"

    low_rew = rewritten.lower()
    for sp in spans:
        span_txt = sp.get("text", "")
        for num in re.findall(r"\b\d+(?:[.,]\d+)?%?\b", span_txt):
            if num.lower() not in low_rew:
                return False, f"missing_hallucinated_number:{num}"
        for ent in re.findall(r"\b[A-Z][a-zA-Z]{2,}\b", span_txt):
            if ent.lower() not in low_rew:
                return False, f"missing_hallucinated_entity:{ent}"

    if is_faithful:
        orig_nums = set(re.findall(r"\b\d+(?:[.,]\d+)?%?\b", v0_text.lower()))
        new_nums = set(re.findall(r"\b\d+(?:[.,]\d+)?%?\b", low_rew)) - orig_nums
        if new_nums:
            return False, f"new_numbers_in_faithful:{sorted(new_nums)}"

        orig_caps = set(re.findall(r"\b[A-Z][a-zA-Z]{2,}\b", v0_text))
        rew_caps = set(re.findall(r"\b[A-Z][a-zA-Z]{2,}\b", rewritten))
        mid_caps = {
            w for w in rew_caps - orig_caps
            if re.search(rf"(?<=[a-z,;]\s){re.escape(w)}\b", rewritten)
        }
        if mid_caps:
            return False, f"new_mid_sentence_entities:{sorted(mid_caps)}"

    return True, "ok"
