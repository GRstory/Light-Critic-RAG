"""CriticRAG CLI — LightRAG + RAG-Critic 통합 진입점.

사용법:
  python main.py --doc <파일경로> --query "<질문>"
  python main.py --doc doc1.txt --doc doc2.txt --query "질문"
"""

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _print_section(title: str, content: str) -> None:
    width = 70
    print(f"\n{'='*width}")
    print(f"  {title}")
    print(f"{'='*width}")
    print(content)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CriticRAG: LightRAG + RAG-Critic 통합 시스템",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--doc",
        metavar="PATH",
        action="append",
        required=True,
        help="인덱싱할 텍스트 파일 경로 (여러 번 지정 가능)",
    )
    parser.add_argument("--query", required=True, help="질문")
    parser.add_argument(
        "--mode",
        default="mix",
        choices=["local", "global", "hybrid", "naive", "mix"],
        help="LightRAG 쿼리 모드 (기본: mix)",
    )
    args = parser.parse_args()

    # 파일 존재 확인
    for path in args.doc:
        if not Path(path).is_file():
            print(f"[오류] 파일을 찾을 수 없습니다: {path}", file=sys.stderr)
            sys.exit(1)

    print("[CriticRAG] 시스템을 초기화합니다...")

    from critic_rag import AgenticWorkflow
    from critic_rag.lightrag_wrapper import LightRAGWrapper

    rag = LightRAGWrapper()

    print(f"[CriticRAG] 문서 인덱싱 중: {args.doc}")
    rag.insert_documents(args.doc)

    print(f"\n[CriticRAG] 질문: {args.query}")
    print("[CriticRAG] 에이전틱 워크플로우 실행 중...\n")

    workflow = AgenticWorkflow(rag=rag)
    result = workflow.run(query=args.query)

    # ── 결과 출력 ──────────────────────────────────────────────────────────
    _print_section("[Initial Answer] LightRAG 초기 답변", result["initial_answer"])

    if result["iterations"]:
        for i, step in enumerate(result["iterations"], start=1):
            fb = step["feedback"]
            feedback_text = (
                f"1st-tier   : {fb.error_type.value}\n"
                f"2nd-tier   : {fb.sub_category.value}\n"
                f"문제점     : {fb.gap}\n"
                f"수정 방향  : {fb.suggestion}\n"
                f"수정 전략  : {fb.correction_strategy}\n"
                f"수정 필요  : {'예' if fb.needs_correction else '아니오'}"
            )
            _print_section(f"[Critic Feedback] 반복 {i}", feedback_text)

            if fb.needs_correction:
                _print_section(f"[Corrected Answer] 반복 {i} 수정 결과", step["answer"])
    else:
        _print_section("[Critic Feedback]", "오류 없음 — 초기 답변이 충분합니다.")

    _print_section(
        f"[Final Answer] 최종 답변 (총 {result['total_iterations']}회 반복)",
        result["final_answer"],
    )
    print(f"\n{'='*70}\n")


if __name__ == "__main__":
    main()
