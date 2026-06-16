import ollama

from .config import _LLM_MODEL, _OLLAMA_HOST
from .error_taxonomy import ErrorCategory, RETRIEVAL_ERROR_CATEGORIES, ErrorFeedback

# Per-error-type query rewrite strategies (retrieval errors)
_REWRITE_PROMPTS = {
    ErrorCategory.INCOMPLETE_INFORMATION: (
        "The original query did not retrieve enough information to answer the question.\n"
        "Rewrite it by expanding with related concepts, synonyms, or background terms "
        "that would surface the missing facts.\n"
        "Original question: {query}\n"
        "What is missing: {gap}\n"
        "Suggestion: {suggestion}\n\n"
        "Output the rewritten query only."
    ),
    ErrorCategory.IRRELEVANT_INFORMATION: (
        "The retrieved context was off-topic.\n"
        "Rewrite the query to focus strictly on the core subject, "
        "removing ambiguous terms that caused irrelevant results.\n"
        "Original question: {query}\n"
        "Issue: {gap}\n"
        "Suggestion: {suggestion}\n\n"
        "Output the rewritten query only."
    ),
    ErrorCategory.ERRONEOUS_INFORMATION: (
        "The retrieved context may contain incorrect information.\n"
        "Rewrite the query to find authoritative, fact-checkable sources "
        "for the specific claim in question.\n"
        "Original question: {query}\n"
        "Issue: {gap}\n"
        "Suggestion: {suggestion}\n\n"
        "Output the rewritten query only."
    ),
}

_DEFAULT_REWRITE_PROMPT = (
    "Original question: {query}\n"
    "Critic feedback: {gap}\n"
    "Suggestion: {suggestion}\n\n"
    "Rewrite the question to retrieve better information. Output the rewritten query only."
)

# Per-error-type answer correction strategies (generation errors)
_CORRECT_PROMPTS = {
    ErrorCategory.INCOMPLETE_RESPONSE: (
        "The answer is missing key information.\n"
        "Question: {query}\n"
        "Context:\n{context}\n\n"
        "Current answer: {answer}\n"
        "What is missing: {gap}\n\n"
        "Add the missing information and give a concise, complete answer "
        "(one short phrase or name if possible)."
    ),
    ErrorCategory.INACCURATE_RESPONSE: (
        "The answer contains a factual error.\n"
        "Question: {query}\n"
        "Context:\n{context}\n\n"
        "Current answer: {answer}\n"
        "Error: {gap}\n\n"
        "Correct the factual error and give the accurate answer "
        "(one short phrase or name if possible)."
    ),
    ErrorCategory.IRRELEVANT_RESPONSE: (
        "The answer is off-topic.\n"
        "Question: {query}\n"
        "Context:\n{context}\n\n"
        "Current answer: {answer}\n"
        "Issue: {gap}\n\n"
        "Redirect to the actual question and give a direct, concise answer."
    ),
    ErrorCategory.VERBOSE_RESPONSE: (
        "The answer is unnecessarily verbose.\n"
        "Question: {query}\n"
        "Current answer: {answer}\n\n"
        "Compress to one short phrase, name, or number only."
    ),
}

_DEFAULT_CORRECT_PROMPT = (
    "Question: {query}\n"
    "Context:\n{context}\n\n"
    "Current answer: {answer}\n"
    "Critic feedback: {gap}\n"
    "Suggestion: {suggestion}\n\n"
    "Provide a corrected answer (one short phrase or name if possible)."
)


class Executor:
    """Execution agent — applies per-error-type correction strategies."""

    def __init__(self):
        self._client = ollama.Client(host=_OLLAMA_HOST)

    def needs_retrieval(self, feedback: ErrorFeedback) -> bool:
        return feedback.error_type in RETRIEVAL_ERROR_CATEGORIES

    def rewrite_query(self, original_query: str, feedback: ErrorFeedback) -> str:
        """Retrieval error → rewrite query with error-type-specific strategy."""
        template = _REWRITE_PROMPTS.get(feedback.error_type, _DEFAULT_REWRITE_PROMPT)
        prompt = template.format(
            query=original_query,
            gap=feedback.gap,
            suggestion=feedback.suggestion,
        )
        response = self._client.chat(
            model=_LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.2},
        )
        return response.message.content.strip()

    def correct_answer(
        self, query: str, answer: str, context: str, feedback: ErrorFeedback
    ) -> str:
        """Generation error → correct answer with error-type-specific strategy."""
        ctx_snippet = context[:2000] if len(context) > 2000 else context
        template = _CORRECT_PROMPTS.get(feedback.error_type, _DEFAULT_CORRECT_PROMPT)
        prompt = template.format(
            query=query,
            answer=answer,
            context=ctx_snippet,
            gap=feedback.gap,
            suggestion=feedback.suggestion,
        )
        response = self._client.chat(
            model=_LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.2},
        )
        return response.message.content.strip()
