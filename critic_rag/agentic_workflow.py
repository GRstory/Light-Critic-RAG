from .config import _MAX_ITERATIONS
from .critic import LLMCritic
from .error_taxonomy import ErrorFeedback
from .executor import Executor
from .lightrag_wrapper import LightRAGWrapper


class AgenticWorkflow:
    """RAG-Critic 논문의 에이전틱 워크플로우를 LightRAG 위에 구현.

    흐름:
      query → LightRAG → answer
           ↓
      Critic(evaluate) → feedback
           ↓
      needs_correction?
        ├─ 검색 오류 → Executor.rewrite_query → LightRAG 재검색 → 반복
        └─ 생성 오류 → Executor.correct_answer → 반복
           ↓
      max_iterations 도달 또는 no_error → 종료
    """

    def __init__(self, rag: LightRAGWrapper):
        self._rag = rag
        self._critic = LLMCritic()
        self._executor = Executor()

    def run(self, query: str) -> dict:
        """
        Returns:
            {
                "initial_answer": str,
                "iterations": [{"feedback": ErrorFeedback, "answer": str}],
                "final_answer": str,   # Critic-approved answer, or initial if none approved
                "total_iterations": int,
            }
        """
        current_query = query
        current_answer, current_context = self._rag.query(current_query)

        # best_answer: Critic이 승인한 마지막 답변. 없으면 초기 답변으로 fallback.
        best_answer = current_answer
        best_context = current_context

        result = {
            "initial_answer": current_answer,
            "iterations": [],
            "final_answer": current_answer,
            "total_iterations": 0,
        }

        for i in range(_MAX_ITERATIONS):
            feedback: ErrorFeedback = self._critic.evaluate(
                query=query,
                answer=current_answer,
                context=current_context,
            )

            if not feedback.needs_correction:
                best_answer = current_answer
                best_context = current_context
                result["final_answer"] = best_answer
                result["total_iterations"] = i
                result["iterations"].append({"feedback": feedback, "answer": current_answer})
                break

            result["iterations"].append({"feedback": feedback, "answer": current_answer})
            result["total_iterations"] = i + 1

            if self._executor.needs_retrieval(feedback):
                current_query = self._executor.rewrite_query(query, feedback)
                current_answer, current_context = self._rag.query(current_query)
            else:
                current_answer = self._executor.correct_answer(
                    query=query,
                    answer=current_answer,
                    context=current_context,
                    feedback=feedback,
                )

        else:
            # max_iterations 도달 — Critic 미승인, initial fallback 유지
            result["final_answer"] = best_answer

        return result
