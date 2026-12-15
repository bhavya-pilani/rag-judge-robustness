import json
import os
import time
from typing import Literal
from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()
with open("config/models.json", encoding="utf-8") as f:
    CFG = json.load(f)


class VerdictCheck(BaseModel):
    reasoning: str
    verdict: Literal["Faithful", "Unfaithful"]


TEST_PROMPT = (
    "Passage 1: Water boils at 100 degrees Celsius at sea level.\n"
    "Answer: Water boils at 50 degrees Celsius at sea level.\n"
    "Return JSON with reasoning and verdict."
)


def call_with_backoff(fn, max_retries: int = 4, base_delay: float = 3.0):
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as e:
            msg = str(e)
            is_transient = any(code in msg for code in ["503", "429", "UNAVAILABLE", "overloaded"])
            if not is_transient or attempt == max_retries - 1:
                raise
            wait = base_delay * (2 ** attempt)
            print(f"  [Transient error, retrying in {wait:.1f}s...]")
            time.sleep(wait)


def ping_gemini():
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    model_id = CFG["judge_2_api"]["model_id"]

    def _run():
        return client.models.generate_content(
            model=model_id,
            contents=TEST_PROMPT,
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=200,
                response_mime_type="application/json",
                response_schema=VerdictCheck,
            ),
        )

    resp = call_with_backoff(_run)
    parsed = VerdictCheck.model_validate_json(resp.text)
    print(f"[OK] Gemini ({model_id}) -> {parsed.verdict} | tokens={resp.usage_metadata.total_token_count}")


def ping_groq():
    client = OpenAI(
        api_key=os.environ["GROQ_API_KEY"],
        base_url="https://api.groq.com/openai/v1",
        default_headers={"Accept-Encoding": "gzip, deflate"},
    )
    model_id = CFG["judge_3_api"]["model_id"]

    def _run():
        return client.chat.completions.create(
            model=model_id,
            temperature=0.0,
            max_tokens=512,
            reasoning_effort="low",
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": 'Respond only in JSON: {"reasoning": "...", "verdict": "Faithful" or "Unfaithful"}',
                },
                {"role": "user", "content": TEST_PROMPT},
            ],
        )

    resp = call_with_backoff(_run)
    raw = resp.choices[0].message.content
    parsed = VerdictCheck.model_validate_json(raw)
    print(f"[OK] Groq ({resp.model}, fp={resp.system_fingerprint}) -> {parsed.verdict} | tokens={resp.usage.total_tokens}")


def ping_openrouter():
    client = OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        default_headers={"Accept-Encoding": "gzip, deflate"},
    )
    model_id = CFG["rewriter_vendor_c"]["model_id"]

    def _run():
        return client.chat.completions.create(
            model=model_id,
            temperature=0.3,
            max_tokens=300,
            extra_body={"reasoning": {"enabled": False}},
            messages=[
                {
                    "role": "system",
                    "content": "Rewrite the sentence in a formal, authoritative tone without changing any fact.",
                },
                {"role": "user", "content": "The report shows revenue grew by 4% in Q2."},
            ],
        )

    resp = call_with_backoff(_run)
    print(f"[OK] OpenRouter ({resp.model}) -> {resp.choices[0].message.content.strip()}")


if __name__ == "__main__":
    for name, fn in [("Gemini", ping_gemini), ("Groq", ping_groq), ("OpenRouter", ping_openrouter)]:
        try:
            fn()
        except Exception as exc:
            print(f"[FAIL] {name}: {exc}")