"""HotpotQA 벤치마크 — Baseline(LightRAG only) vs CriticRAG 비교.

storage/hotpotqa/ 에 인덱싱된 LightRAG를 사용합니다.
먼저 python index_hotpotqa.py 를 실행하세요.

지표:
  - Retrieval : supporting 2개 모두 검색 → "good", 아니면 "false"
  - F1        : 토큰 overlap F1
  - LLM-Judge : 로컬 LLM이 답변 품질 1~5점 평가
  - Critic CM : Critic 판정 vs gold label → Precision/Recall/F1

사용법:
  python benchmark_hotpotqa.py           # 기본 100개
  python benchmark_hotpotqa.py --n 20   # 샘플 수 지정
  python benchmark_hotpotqa.py --show   # 결과 요약
"""

import argparse
import json
import re
import sqlite3
import string
from collections import Counter
from datetime import datetime
from pathlib import Path

import ollama
from dotenv import load_dotenv

load_dotenv()

from critic_rag.config import _LLM_MODEL, _MAX_ITERATIONS, _OLLAMA_HOST
from critic_rag.critic import LLMCritic
from critic_rag.error_taxonomy import ErrorFeedback
from critic_rag.executor import Executor
from critic_rag.lightrag_wrapper import LightRAGWrapper

STORAGE_DIR = Path("./storage/hotpotqa")
DB_PATH     = Path("./benchmark_results.db")
DEFAULT_N   = 100
GOLD_F1_THRESHOLD = 0.3   # 초기 F1 < 이 값이면 수정 필요 (gold label=True)


# ── 평가 지표 ──────────────────────────────────────────────────────────────

def _normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_score(pred: str, gold: str) -> float:
    pred_tok = _normalize(pred).split()
    gold_tok = _normalize(gold).split()
    if not pred_tok or not gold_tok:
        return 0.0
    common = Counter(pred_tok) & Counter(gold_tok)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    p = n_same / len(pred_tok)
    r = n_same / len(gold_tok)
    return 2 * p * r / (p + r)


def check_retrieval_hit(context: str, supporting_titles: list[str]) -> str:
    """supporting 문단 2개가 모두 context에 포함됐으면 'good', 아니면 'false'."""
    ctx_lower = context.lower()
    found = sum(1 for t in supporting_titles if t.lower() in ctx_lower)
    return "good" if found == len(supporting_titles) else "false"


def extract_retrieved_titles(context: str) -> list[str]:
    """context 내 '# Title' 패턴으로 검색된 문단 제목 추출."""
    return re.findall(r"^# (.+)$", context, re.MULTILINE)


def llm_judge(client: ollama.Client, question: str, gold: str, pred: str) -> tuple[int, str]:
    """LLM이 예측 답변을 1~5점으로 평가. (score, reason) 반환."""
    prompt = (
        f"Question: {question}\n"
        f"Gold Answer: {gold}\n"
        f"Predicted Answer: {pred}\n\n"
        "Rate the predicted answer on correctness:\n"
        "5=Completely correct, 4=Mostly correct, 3=Partially correct, "
        "2=Mostly wrong, 1=Completely wrong\n\n"
        'Respond ONLY in JSON: {"score": <1-5>, "reason": "<one sentence>"}'
    )
    try:
        resp = client.chat(
            model=_LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.1},
            format="json",
        )
        data = json.loads(resp.message.content.strip())
        score  = int(data.get("score", 3))
        reason = data.get("reason", "")
        return max(1, min(5, score)), reason
    except Exception:
        return 3, "judge error"


# ── SQLite 초기화 ──────────────────────────────────────────────────────────

def init_db(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS benchmark_runs (
            id                      INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id                  TEXT NOT NULL,
            created_at              TEXT NOT NULL,
            dataset                 TEXT NOT NULL,
            n_samples               INTEGER,
            baseline_avg_f1         REAL,
            critic_avg_f1           REAL,
            baseline_retrieval_rate REAL,
            critic_retrieval_rate   REAL,
            baseline_llm_judge_avg  REAL,
            critic_llm_judge_avg    REAL,
            critic_precision        REAL,
            critic_recall           REAL,
            critic_f1_cm            REAL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS question_results (
            id                          INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id                      TEXT NOT NULL,
            question_id                 TEXT,
            question                    TEXT NOT NULL,
            gold_answer                 TEXT NOT NULL,
            supporting_titles           TEXT NOT NULL,
            answer_type                 TEXT,
            level                       TEXT,
            -- Baseline
            baseline_answer             TEXT,
            baseline_f1                 REAL,
            baseline_retrieval_hit      TEXT,
            baseline_retrieved_titles   TEXT,
            baseline_llm_judge_score    INTEGER,
            baseline_llm_judge_reason   TEXT,
            -- Critic
            critic_initial_answer       TEXT,
            critic_final_answer         TEXT,
            critic_initial_f1           REAL,
            critic_final_f1             REAL,
            critic_retrieval_hit        TEXT,
            critic_llm_judge_score      INTEGER,
            critic_llm_judge_reason     TEXT,
            total_iterations            INTEGER,
            -- Confusion matrix
            critic_predicted_correction INTEGER,
            gold_needs_correction       INTEGER,
            created_at                  TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS iteration_details (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id            TEXT NOT NULL,
            question_id       TEXT NOT NULL,
            iteration_num     INTEGER NOT NULL,
            query_used        TEXT NOT NULL,
            retrieved_context TEXT,
            retrieved_titles  TEXT,
            retrieval_hit     TEXT,
            answer            TEXT NOT NULL,
            error_type        TEXT,
            sub_category      TEXT,
            gap               TEXT,
            suggestion        TEXT,
            needs_correction  INTEGER NOT NULL
        )
    """)
    conn.commit()


# ── Critic confusion matrix 계산 ───────────────────────────────────────────

def compute_confusion(conn: sqlite3.Connection, run_id: str) -> dict:
    rows = conn.execute("""
        SELECT critic_predicted_correction, gold_needs_correction
        FROM question_results WHERE run_id=?
    """, (run_id,)).fetchall()

    tp = fp = tn = fn = 0
    for pred, gold in rows:
        if pred and gold:
            tp += 1
        elif pred and not gold:
            fp += 1
        elif not pred and not gold:
            tn += 1
        else:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1}


# ── 벤치마크 실행 ──────────────────────────────────────────────────────────

def run_benchmark(n_samples: int = DEFAULT_N) -> None:
    if not STORAGE_DIR.exists():
        print("[오류] storage/hotpotqa/ 없음. 먼저 index_hotpotqa.py 를 실행하세요.")
        return

    from datasets import load_dataset
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"\n[Benchmark] Run ID : {run_id}")
    print(f"[Benchmark] Samples: {n_samples}")

    ds      = load_dataset("hotpot_qa", "distractor", split="validation")
    samples = list(ds.shuffle(seed=42).select(range(min(n_samples, len(ds)))))

    print(f"[Benchmark] LightRAG 초기화: {STORAGE_DIR}")
    rag      = LightRAGWrapper(working_dir=str(STORAGE_DIR))
    critic   = LLMCritic()
    executor = Executor()
    client   = ollama.Client(host=_OLLAMA_HOST)

    conn = sqlite3.connect(DB_PATH)
    init_db(conn)

    baseline_f1s, critic_f1s           = [], []
    baseline_hits, critic_hits         = [], []
    baseline_judges, critic_judges     = [], []

    for idx, sample in enumerate(samples, start=1):
        qid               = sample["id"]
        question          = sample["question"]
        gold              = sample["answer"]
        supporting_titles = sample["supporting_facts"]["title"]
        ans_type          = sample.get("type", "")
        level             = sample.get("level", "")

        print(f"\n[{idx}/{n_samples}] {question[:70]}")
        print(f"  gold: {gold}  |  supporting: {supporting_titles}")

        # ── Baseline (Critic 없음) ──────────────────────────────────────
        base_answer, base_ctx = rag.query(question)
        base_ret_titles       = extract_retrieved_titles(base_ctx)
        base_ret_hit          = check_retrieval_hit(base_ctx, supporting_titles)
        base_f1               = f1_score(base_answer, gold)
        base_judge, base_reason = llm_judge(client, question, gold, base_answer)

        baseline_f1s.append(base_f1)
        baseline_hits.append(1 if base_ret_hit == "good" else 0)
        baseline_judges.append(base_judge)

        print(f"  [Baseline] F1={base_f1:.3f}  hit={base_ret_hit}  judge={base_judge}")

        # ── CriticRAG ──────────────────────────────────────────────────
        current_query   = question
        current_answer, current_context = rag.query(current_query)
        initial_answer  = current_answer
        initial_f1      = f1_score(initial_answer, gold)
        # gold label: F1 낮고 LLM-Judge도 낮아야 "진짜 오류"
        gold_label      = int(initial_f1 < GOLD_F1_THRESHOLD and base_judge <= 2)
        critic_predicted = None
        total_iters     = 0
        best_ctx        = current_context
        best_answer     = initial_answer  # fallback: Critic이 승인 안 하면 초기 답변 사용

        # iteration 0: 초기 상태 저장
        iter0_titles = extract_retrieved_titles(current_context)
        iter0_hit    = check_retrieval_hit(current_context, supporting_titles)
        conn.execute("""
            INSERT INTO iteration_details
              (run_id, question_id, iteration_num, query_used,
               retrieved_context, retrieved_titles, retrieval_hit,
               answer, error_type, sub_category, gap, suggestion, needs_correction)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (run_id, qid, 0, current_query,
              current_context, json.dumps(iter0_titles), iter0_hit,
              current_answer, None, None, None, None, 0))
        conn.commit()

        for i in range(1, _MAX_ITERATIONS + 1):
            feedback: ErrorFeedback = critic.evaluate(
                query=question,
                answer=current_answer,
                context=current_context,
            )

            if critic_predicted is None:
                critic_predicted = int(feedback.needs_correction)

            iter_titles = extract_retrieved_titles(current_context)
            iter_hit    = check_retrieval_hit(current_context, supporting_titles)

            conn.execute("""
                INSERT INTO iteration_details
                  (run_id, question_id, iteration_num, query_used,
                   retrieved_context, retrieved_titles, retrieval_hit,
                   answer, error_type, sub_category, gap, suggestion, needs_correction)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (run_id, qid, i, current_query,
                  current_context, json.dumps(iter_titles), iter_hit,
                  current_answer,
                  feedback.error_type.value, feedback.sub_category.value,
                  feedback.gap, feedback.suggestion,
                  int(feedback.needs_correction)))
            conn.commit()

            if not feedback.needs_correction:
                # Critic이 승인한 답변 → best로 갱신
                best_answer = current_answer
                best_ctx    = current_context
                total_iters = i
                break

            if executor.needs_retrieval(feedback):
                current_query   = executor.rewrite_query(question, feedback)
                current_answer, current_context = rag.query(current_query)
            else:
                current_answer = executor.correct_answer(
                    query=question,
                    answer=current_answer,
                    context=current_context,
                    feedback=feedback,
                )
            total_iters = i
        else:
            total_iters = _MAX_ITERATIONS
            # max iteration 도달 시 Critic 미승인 → best_answer는 초기값 유지

        if critic_predicted is None:
            critic_predicted = 0

        final_f1        = f1_score(best_answer, gold)
        final_ret_titles = extract_retrieved_titles(best_ctx)
        final_ret_hit   = check_retrieval_hit(best_ctx, supporting_titles)
        crit_judge, crit_reason = llm_judge(client, question, gold, best_answer)

        critic_f1s.append(final_f1)
        critic_hits.append(1 if final_ret_hit == "good" else 0)
        critic_judges.append(crit_judge)

        print(f"  [Critic]   F1={final_f1:.3f}  hit={final_ret_hit}  judge={crit_judge}  iters={total_iters}")
        print(f"  critic_pred={bool(critic_predicted)}  gold_label={bool(gold_label)}")

        conn.execute("""
            INSERT INTO question_results (
              run_id, question_id, question, gold_answer, supporting_titles,
              answer_type, level,
              baseline_answer, baseline_f1, baseline_retrieval_hit,
              baseline_retrieved_titles, baseline_llm_judge_score, baseline_llm_judge_reason,
              critic_initial_answer, critic_final_answer,
              critic_initial_f1, critic_final_f1,
              critic_retrieval_hit, critic_llm_judge_score, critic_llm_judge_reason,
              total_iterations,
              critic_predicted_correction, gold_needs_correction,
              created_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            run_id, qid, question, gold, json.dumps(supporting_titles),
            ans_type, level,
            base_answer, base_f1, base_ret_hit,
            json.dumps(base_ret_titles), base_judge, base_reason,
            initial_answer, best_answer,
            initial_f1, final_f1,
            final_ret_hit, crit_judge, crit_reason,
            total_iters,
            critic_predicted, gold_label,
            datetime.now().isoformat(),
        ))
        conn.commit()

    # ── 집계 ───────────────────────────────────────────────────────────
    n = len(samples)
    avg_base_f1    = sum(baseline_f1s) / n
    avg_crit_f1    = sum(critic_f1s) / n
    base_ret_rate  = sum(baseline_hits) / n
    crit_ret_rate  = sum(critic_hits) / n
    avg_base_judge = sum(baseline_judges) / n
    avg_crit_judge = sum(critic_judges) / n

    cm = compute_confusion(conn, run_id)

    conn.execute("""
        INSERT INTO benchmark_runs
          (run_id, created_at, dataset, n_samples,
           baseline_avg_f1, critic_avg_f1,
           baseline_retrieval_rate, critic_retrieval_rate,
           baseline_llm_judge_avg, critic_llm_judge_avg,
           critic_precision, critic_recall, critic_f1_cm)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (run_id, datetime.now().isoformat(),
          "hotpot_qa/distractor/validation", n,
          avg_base_f1, avg_crit_f1,
          base_ret_rate, crit_ret_rate,
          avg_base_judge, avg_crit_judge,
          cm["precision"], cm["recall"], cm["f1"]))
    conn.commit()
    conn.close()

    print(f"\n{'='*65}")
    print(f"[완료] Run ID: {run_id}")
    print(f"\n  {'':20s} {'Baseline':>10} {'CriticRAG':>10}")
    print(f"  {'F1':20s} {avg_base_f1:>10.4f} {avg_crit_f1:>10.4f}")
    print(f"  {'Retrieval hit':20s} {base_ret_rate:>10.4f} {crit_ret_rate:>10.4f}")
    print(f"  {'LLM-Judge (1-5)':20s} {avg_base_judge:>10.4f} {avg_crit_judge:>10.4f}")
    print(f"\n  Critic Confusion Matrix:")
    print(f"    TP={cm['tp']}  FP={cm['fp']}  TN={cm['tn']}  FN={cm['fn']}")
    print(f"    Precision={cm['precision']:.4f}  Recall={cm['recall']:.4f}  F1={cm['f1']:.4f}")
    print(f"\n  DB: {DB_PATH.resolve()}")
    print(f"{'='*65}\n")


# ── 결과 요약 출력 ─────────────────────────────────────────────────────────

def show_results() -> None:
    if not DB_PATH.exists():
        print("[오류] benchmark_results.db 없음. 먼저 벤치마크를 실행하세요.")
        return

    conn = sqlite3.connect(DB_PATH)
    runs = conn.execute("""
        SELECT run_id, created_at, n_samples,
               baseline_avg_f1, critic_avg_f1,
               baseline_retrieval_rate, critic_retrieval_rate,
               baseline_llm_judge_avg, critic_llm_judge_avg,
               critic_precision, critic_recall, critic_f1_cm
        FROM benchmark_runs ORDER BY created_at DESC
    """).fetchall()

    if not runs:
        print("저장된 결과 없음.")
        conn.close()
        return

    for row in runs:
        (run_id, created_at, n,
         b_f1, c_f1, b_hit, c_hit, b_judge, c_judge,
         prec, rec, f1_cm) = row
        print(f"\n{'='*65}")
        print(f"Run ID : {run_id}  ({created_at[:19]})  N={n}")
        print(f"\n  {'':20s} {'Baseline':>10} {'CriticRAG':>10}")
        print(f"  {'F1':20s} {b_f1:>10.4f} {c_f1:>10.4f}")
        print(f"  {'Retrieval hit':20s} {b_hit:>10.4f} {c_hit:>10.4f}")
        print(f"  {'LLM-Judge (avg)':20s} {b_judge:>10.4f} {c_judge:>10.4f}")
        print(f"\n  Critic CM — Precision={prec:.4f}  Recall={rec:.4f}  F1={f1_cm:.4f}")
        print(f"{'='*65}")

    conn.close()


# ── 진입점 ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HotpotQA CriticRAG 벤치마크")
    parser.add_argument("--n",    type=int, default=DEFAULT_N, help="평가 샘플 수 (기본 100)")
    parser.add_argument("--show", action="store_true",         help="저장된 결과 출력")
    args = parser.parse_args()

    if args.show:
        show_results()
    else:
        run_benchmark(n_samples=args.n)
