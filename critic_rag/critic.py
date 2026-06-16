import json
import re

import ollama

from .config import _CRITIC_MODEL, _OLLAMA_HOST
from .error_taxonomy import (
    SUBCATEGORIES_BY_PARENT,
    ErrorCategory,
    ErrorFeedback,
    ErrorSubCategory,
    SUBCATEGORY_PARENT,
)

# Tag1 label → ErrorCategory mapping (RAG-Critic-3B output uses display names)
_TAG1_MAP: dict[str, ErrorCategory] = {
    # exact enum values (lowercase_underscore)
    cat.value: cat for cat in ErrorCategory if cat != ErrorCategory.NO_ERROR
}
# also accept title-cased display names
_TAG1_MAP.update({
    "Incomplete Information": ErrorCategory.INCOMPLETE_INFORMATION,
    "Irrelevant Information": ErrorCategory.IRRELEVANT_INFORMATION,
    "Erroneous Information":  ErrorCategory.ERRONEOUS_INFORMATION,
    "Incomplete Response":    ErrorCategory.INCOMPLETE_RESPONSE,
    "Inaccurate Response":    ErrorCategory.INACCURATE_RESPONSE,
    "Irrelevant Response":    ErrorCategory.IRRELEVANT_RESPONSE,
    "Verbose Response":       ErrorCategory.VERBOSE_RESPONSE,
})

_TAG2_MAP: dict[str, ErrorSubCategory] = {
    sub.value: sub for sub in ErrorSubCategory if sub != ErrorSubCategory.NO_ERROR
}

_TAG1_OPTIONS = ", ".join(cat.value for cat in ErrorCategory if cat != ErrorCategory.NO_ERROR)

def _tag2_options_for(tier1: ErrorCategory) -> str:
    subs = SUBCATEGORIES_BY_PARENT.get(tier1, [])
    return ", ".join(s.value for s in subs if s != ErrorSubCategory.NO_ERROR)


# ── Prompt for RAG-Critic-3B (single-pass, matches training format) ───────────

_CRITIC_SYSTEM = """You are a RAG output critic trained to detect errors in retrieval-augmented generation answers.

Given a question, retrieved context, and a model answer, judge whether the answer is Correct or contains an Error.

STRICT RULES:
- A short answer (name, number, year, brief phrase) that directly addresses the question is CORRECT.
- Conciseness is NOT an error. Only flag errors that are factually wrong, off-topic, or completely miss the question.
- "I don't know" or "insufficient information" answers ARE errors.

Output ONLY valid JSON:
{"Judgement": "Correct" or "Error", "Error_analysis": "<one sentence or empty>", "tag1": "<category or empty>", "tag2": "<sub-category or empty>"}

tag1 options: incomplete_information, irrelevant_information, erroneous_information, incomplete_response, inaccurate_response, irrelevant_response, verbose_response"""


def _build_user_prompt(query: str, answer: str, context: str) -> str:
    ctx_snippet = context[:2500] if len(context) > 2500 else context
    return (
        f"Question: {query}\n\n"
        f"Retrieved Context:\n{ctx_snippet}\n\n"
        f"Model Answer: {answer}\n\n"
        "Is the answer Correct or Error? Output JSON only."
    )


def _parse_json(raw: str) -> dict:
    # strip markdown fences if present
    raw = raw.strip()
    if "```" in raw:
        parts = raw.split("```")
        for p in parts:
            p = p.strip()
            if p.startswith("json"):
                p = p[4:]
            p = p.strip()
            if p.startswith("{"):
                raw = p
                break
    # extract first JSON object
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        raw = match.group(0)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


def _resolve_tier1(tag1_raw: str) -> ErrorCategory:
    if not tag1_raw:
        return ErrorCategory.INCOMPLETE_RESPONSE
    tag1_raw = tag1_raw.strip()
    if tag1_raw in _TAG1_MAP:
        return _TAG1_MAP[tag1_raw]
    # case-insensitive fallback
    lower = tag1_raw.lower().replace(" ", "_")
    for key, val in _TAG1_MAP.items():
        if key.lower().replace(" ", "_") == lower:
            return val
    return ErrorCategory.INCOMPLETE_RESPONSE


def _resolve_tier2(tag2_raw: str, tier1: ErrorCategory) -> ErrorSubCategory:
    if not tag2_raw:
        return SUBCATEGORIES_BY_PARENT[tier1][0]
    tag2_raw = tag2_raw.strip()
    if tag2_raw in _TAG2_MAP:
        candidate = _TAG2_MAP[tag2_raw]
        if SUBCATEGORY_PARENT.get(candidate) == tier1:
            return candidate
    # pick first sub of tier1 as fallback
    return SUBCATEGORIES_BY_PARENT.get(tier1, [ErrorSubCategory.NO_ERROR])[0]


class LLMCritic:
    def __init__(self):
        self._client = ollama.Client(host=_OLLAMA_HOST)

    def _chat(self, system: str, user: str) -> str:
        resp = self._client.chat(
            model=_CRITIC_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            options={"temperature": 0.0},
            format="json",
        )
        return resp.message.content.strip()

    def evaluate(self, query: str, answer: str, context: str) -> ErrorFeedback:
        user_prompt = _build_user_prompt(query, answer, context)

        raw = self._chat(_CRITIC_SYSTEM, user_prompt)

        data = _parse_json(raw)

        judgement = data.get("Judgement", "Correct")
        is_error  = judgement.lower().startswith("err") or data.get("has_error", False)

        if not is_error:
            return ErrorFeedback.no_error()

        tier1      = _resolve_tier1(data.get("tag1", ""))
        tier2      = _resolve_tier2(data.get("tag2", ""), tier1)
        gap        = data.get("Error_analysis", data.get("reason", ""))
        suggestion = data.get("suggestion", "")

        return ErrorFeedback(
            error_type=tier1,
            sub_category=tier2,
            gap=gap,
            suggestion=suggestion,
            needs_correction=True,
        )
