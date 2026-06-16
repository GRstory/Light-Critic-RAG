"""UltraDomain → LightRAG 인덱싱 스크립트.

cs, mix 두 도메인의 문서를 각각 storage/cs/, storage/mix/ 에 인덱싱합니다.
이미 인덱싱된 context_id는 건너뛰므로 중단 후 재실행해도 안전합니다.

사용법:
  python index_ultradomain.py              # cs + mix 전체 인덱싱
  python index_ultradomain.py --domain cs  # 특정 도메인만
  python index_ultradomain.py --status     # 인덱싱 현황 확인
"""

import argparse
import json
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DOMAINS = ["mix"]
STORAGE_ROOT = Path("./storage")
PROGRESS_FILE = STORAGE_ROOT / "index_progress.json"


# ── 진행 상황 추적 ──────────────────────────────────────────────────────────

def load_progress() -> dict:
    if PROGRESS_FILE.exists():
        return json.loads(PROGRESS_FILE.read_text(encoding="utf-8"))
    return {d: [] for d in DOMAINS}


def save_progress(progress: dict) -> None:
    STORAGE_ROOT.mkdir(parents=True, exist_ok=True)
    PROGRESS_FILE.write_text(
        json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def show_status() -> None:
    progress = load_progress()
    print(f"\n{'='*50}")
    print("인덱싱 현황")
    print(f"{'='*50}")
    for domain in DOMAINS:
        done = len(progress.get(domain, []))
        storage_dir = STORAGE_ROOT / domain
        has_graph = (storage_dir / "graph_chunk_entity_relation.graphml").exists()
        print(f"  {domain:12s}: {done}개 문서 완료  |  그래프: {'O' if has_graph else 'X'}")
    print(f"{'='*50}\n")


# ── 인덱싱 ──────────────────────────────────────────────────────────────────

def index_domain(domain: str) -> None:
    from datasets import load_dataset
    print(f"\n[{domain.upper()}] 데이터셋 로딩 중...")
    ds = load_dataset(
        "TommyChien/UltraDomain",
        data_files=f"{domain}.jsonl",
        split="train",
    )

    # 도메인별 고유 ID 키 선택 (cs: context_id, mix: _id)
    id_key = "context_id" if "context_id" in ds.column_names else "_id"

    # id_key 기준으로 중복 제거
    seen: dict[str, dict] = {}
    for row in ds:
        cid = row[id_key]
        if cid not in seen:
            seen[cid] = row

    unique_docs = list(seen.values())
    print(f"[{domain.upper()}] 전체 {len(ds)}개 중 고유 문서: {len(unique_docs)}개 (id_key={id_key})")

    # 이미 완료된 ID 로드
    progress = load_progress()
    done_ids: set = set(progress.get(domain, []))
    remaining = [r for r in unique_docs if r[id_key] not in done_ids]
    print(f"[{domain.upper()}] 남은 문서: {len(remaining)}개 (완료: {len(done_ids)}개)")

    if not remaining:
        print(f"[{domain.upper()}] 이미 모두 인덱싱 완료.")
        return

    # LightRAG 초기화 (domain-specific storage)
    from critic_rag.lightrag_wrapper import LightRAGWrapper
    working_dir = str(STORAGE_ROOT / domain)
    print(f"[{domain.upper()}] LightRAG 초기화: {working_dir}")
    rag = LightRAGWrapper(working_dir=working_dir)

    from tqdm import tqdm

    total_done = len(done_ids)
    total_all  = len(unique_docs)
    pbar = tqdm(
        remaining,
        desc=f"{domain.upper()}",
        unit="doc",
        initial=total_done,
        total=total_all,
        dynamic_ncols=True,
    )

    for row in pbar:
        cid  = row[id_key]
        meta = row.get("meta") or {}
        title = meta.get("title", cid) if meta else cid
        text = row["context"]

        pbar.set_postfix(doc=title[:30], chars=f"{len(text):,}")
        t0 = time.time()
        try:
            rag._rag.insert(text)
            elapsed = time.time() - t0

            progress = load_progress()
            progress.setdefault(domain, []).append(cid)
            save_progress(progress)

            pbar.set_postfix(doc=title[:30], elapsed=f"{elapsed:.1f}s", status="OK")
        except Exception as e:
            pbar.write(f"  [오류] {title[:40]}: {e}")

    print(f"\n[{domain.upper()}] 인덱싱 완료!")
    print(f"  저장 위치: {Path(working_dir).resolve()}")


# ── 진입점 ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="UltraDomain LightRAG 인덱서")
    parser.add_argument(
        "--domain",
        choices=DOMAINS,
        help="특정 도메인만 인덱싱 (기본: 전체)",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="인덱싱 현황만 출력",
    )
    args = parser.parse_args()

    if args.status:
        show_status()
        return

    targets = [args.domain] if args.domain else DOMAINS
    for domain in targets:
        index_domain(domain)

    print("\n전체 인덱싱 완료.")
    show_status()


if __name__ == "__main__":
    main()
