"""HotpotQA distractor → LightRAG 인덱싱 스크립트.

validation 100개 QA 세트의 문단(최대 1000개)을 storage/hotpotqa/ 에 인덱싱합니다.
문단은 Wikipedia 제목 기준으로 중복 제거됩니다.
중단 후 재실행 시 완료된 문단은 건너뜁니다.

사용법:
  python index_hotpotqa.py             # 전체 인덱싱
  python index_hotpotqa.py --n 50      # QA 세트 수 지정
  python index_hotpotqa.py --status    # 현황 확인
"""

import argparse
import json
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

N_QA_SETS   = 100
STORAGE_DIR = Path("./storage/hotpotqa")
PROGRESS_FILE = STORAGE_DIR / "index_progress.json"


# ── 진행 상황 ──────────────────────────────────────────────────────────────

def load_progress() -> dict:
    if PROGRESS_FILE.exists():
        return json.loads(PROGRESS_FILE.read_text(encoding="utf-8"))
    return {"indexed_titles": [], "qa_ids": []}


def save_progress(progress: dict) -> None:
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    PROGRESS_FILE.write_text(
        json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def show_status() -> None:
    progress = load_progress()
    n_titles = len(progress.get("indexed_titles", []))
    n_qa     = len(progress.get("qa_ids", []))
    has_graph = (STORAGE_DIR / "graph_chunk_entity_relation.graphml").exists()
    print(f"\n{'='*50}")
    print("HotpotQA 인덱싱 현황")
    print(f"{'='*50}")
    print(f"  인덱싱된 문단 : {n_titles}개")
    print(f"  포함된 QA 세트: {n_qa}개")
    print(f"  지식 그래프   : {'O' if has_graph else 'X'}")
    print(f"  저장 위치     : {STORAGE_DIR.resolve()}")
    print(f"{'='*50}\n")


# ── HotpotQA 문단 추출 ─────────────────────────────────────────────────────

def extract_paragraphs(samples: list) -> dict[str, str]:
    """title → paragraph text 매핑 (중복 제거)."""
    paragraphs: dict[str, str] = {}
    for sample in samples:
        for title, sentences in zip(
            sample["context"]["title"],
            sample["context"]["sentences"],
        ):
            if title not in paragraphs:
                body = " ".join(sentences)
                paragraphs[title] = f"# {title}\n\n{body}"
    return paragraphs


# ── 인덱싱 ──────────────────────────────────────────────────────────────────

def run_indexing(n_qa: int = N_QA_SETS) -> None:
    from datasets import load_dataset
    from tqdm import tqdm

    print(f"[HotpotQA] validation 랜덤 {n_qa}개 로딩 중 (seed=42)...")
    ds = load_dataset("hotpot_qa", "distractor", split="validation")
    samples = list(ds.shuffle(seed=42).select(range(min(n_qa, len(ds)))))

    paragraphs = extract_paragraphs(samples)
    qa_ids     = [s["id"] for s in samples]

    progress     = load_progress()
    done_titles  = set(progress.get("indexed_titles", []))
    remaining    = {t: p for t, p in paragraphs.items() if t not in done_titles}

    print(f"[HotpotQA] QA {len(samples)}개 → 고유 문단 {len(paragraphs)}개")
    print(f"[HotpotQA] 남은 문단: {len(remaining)}개  (완료: {len(done_titles)}개)")

    if not remaining:
        print("[HotpotQA] 이미 모두 인덱싱 완료.")
        show_status()
        return

    from critic_rag.lightrag_wrapper import LightRAGWrapper
    print(f"[HotpotQA] LightRAG 초기화: {STORAGE_DIR}")
    rag = LightRAGWrapper(working_dir=str(STORAGE_DIR))

    pbar = tqdm(
        remaining.items(),
        desc="인덱싱",
        unit="doc",
        initial=len(done_titles),
        total=len(paragraphs),
        dynamic_ncols=True,
    )

    for title, text in pbar:
        pbar.set_postfix(title=title[:35])
        t0 = time.time()
        try:
            rag._rag.insert(text)
            elapsed = time.time() - t0

            progress = load_progress()
            progress.setdefault("indexed_titles", []).append(title)
            # QA id 목록도 최초 1회만 저장
            if not progress.get("qa_ids"):
                progress["qa_ids"] = qa_ids
            save_progress(progress)

            pbar.set_postfix(title=title[:25], t=f"{elapsed:.1f}s", status="OK")
        except Exception as e:
            pbar.write(f"  [오류] {title}: {e}")

    print(f"\n[HotpotQA] 인덱싱 완료!")
    show_status()


# ── 진입점 ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="HotpotQA LightRAG 인덱서")
    parser.add_argument("--n",      type=int, default=N_QA_SETS, help="QA 세트 수 (기본 100)")
    parser.add_argument("--status", action="store_true",          help="현황만 출력")
    args = parser.parse_args()

    if args.status:
        show_status()
    else:
        run_indexing(n_qa=args.n)


if __name__ == "__main__":
    main()
