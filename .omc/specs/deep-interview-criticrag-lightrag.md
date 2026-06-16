# Deep Interview Spec: CriticRAG — LightRAG + RAG-Critic Integration

## Metadata
- Interview ID: criticrag-001
- Rounds: 9 (+ Round 0 topology)
- Final Ambiguity Score: 16.2%
- Type: greenfield
- Generated: 2026-06-11
- Threshold: 0.20 (20%)
- Initial Context Summarized: no
- Status: PASSED

---

## Clarity Breakdown

| Dimension | Score | Weight | Weighted |
|-----------|-------|--------|----------|
| Goal Clarity | 0.88 | 0.40 | 0.352 |
| Constraint Clarity | 0.90 | 0.30 | 0.270 |
| Success Criteria | 0.72 | 0.30 | 0.216 |
| **Total Clarity** | | | **0.838** |
| **Ambiguity** | | | **16.2%** |

---

## Topology

| Component | Status | Description | Coverage |
|-----------|--------|-------------|----------|
| LightRAG Base Layer | active | LightRAG 라이브러리 그대로 사용 — 그래프 기반 이중 레벨 검색 엔진 | 기본 스토리지 · 쿼리 모드 · Ollama 통합 포함 |
| Critic Module | active | RAG-Critic 논문 방식의 오류 감지 + 피드백 제공 컴포넌트 | Phase 1: LLM-as-Critic(zero-shot), Phase 2: fine-tune |
| Text-only Storage | active | LightRAG 기본 파일 스토리지 (NetworkX + JSON) — 텍스트 전용 | 연구용 텍스트 문서. 멀티모달 제외 |
| Critic-RAG Pipeline | active | RAG-Critic 논문의 에이전틱 워크플로우로 두 시스템 오케스트레이션 | Python CLI (`python main.py`) 진입점 |

---

## Goal

LightRAG(HKUDS)의 그래프 기반 듀얼 레벨 검색과 RAG-Critic(RUC-NLPIR, ACL 2025)의 오류 감지·수정 에이전틱 워크플로우를 통합한다.

- **LightRAG**가 knowledge graph + vector 기반 검색·생성을 담당한다.
- **RAG-Critic**의 Error Mining → Error-Critic Model → Agentic Workflow 파이프라인이 LightRAG 출력을 평가하고 자동 수정한다.
- Phase 1(MVP)은 Ollama gemma4:e4b를 Critic으로 사용하는 zero-shot 방식, Phase 2는 논문과 동일한 fine-tuned Critic 모델로 확장한다.

---

## Constraints

- **LLM**: Ollama 로컬 서버 — `gemma4:e4b` 모델. LightRAG 생성과 Critic 평가 모두 동일 모델 사용.
- **스토리지**: LightRAG 기본 파일 스토리지 (NetworkX 그래프 + JSON/텍스트 청크). 별도 DB 불필요.
- **텍스트 전용**: 멀티모달(이미지, 표, 수식) 처리 없음.
- **완전 로컬**: 외부 API 키 없음. 네트워크 의존성 없음.
- **파이프라인 방식**: RAG-Critic 논문 원본 워크플로우를 그대로 따름. 독자적인 새 RAG 설계 없음.
- **Python 3.10+** 환경.

---

## Non-Goals

- 멀티모달(이미지·오디오·표) 처리
- 웹 UI 또는 REST API 제공
- 실시간 스트리밍 응답
- 프로덕션 배포 (DB 이중화, 인증, 모니터링 등)
- LightRAG 자체 코드 수정 (wrapper 방식으로 통합)
- 성능 벤치마크 측정 (MVP 단계에서는 동작 확인만)

---

## Acceptance Criteria

### Phase 1 (MVP — LLM-as-Critic)
- [ ] `pip install -r requirements.txt` + Ollama gemma4:e4b로 환경 구성 완료
- [ ] `python main.py --doc <파일경로> --query "<질문>"` 실행 시 오류 없이 동작
- [ ] LightRAG가 텍스트 문서를 인덱싱하고 초기 답변을 생성함
- [ ] Critic이 초기 답변을 평가하고 오류 유형(RAG-Critic taxonomy 기반)을 식별함
- [ ] 오류 발견 시 에이전틱 워크플로우가 수정 전략을 선택하고 실행함 (쿼리 재작성·재검색 또는 답변 직접 보정)
- [ ] 최종 출력에 `[Initial Answer]`, `[Critic Feedback]`, `[Corrected Answer]` 섹션이 로그에 출력됨
- [ ] 최대 반복 횟수(`max_iterations`)에 도달하거나 Critic이 "충분함"을 판단하면 루프 종료

### Phase 2 (Fine-tune Critic)
- [ ] RAG-Critic 논문의 Error Mining Pipeline으로 학습 데이터 구축 가능
- [ ] fine-tuned Critic 모델로 Phase 1 LLM-as-Critic을 교체할 수 있는 인터페이스 제공

---

## Technical Architecture

### 의존 저장소 및 논문
| 항목 | 출처 |
|------|------|
| LightRAG | https://github.com/HKUDS/LightRAG (`pip install lightrag-hku`) |
| RAG-Critic 코드 | https://github.com/RUC-NLPIR/RAG-Critic |
| RAG-Critic 논문 | ACL 2025 — `2025.acl-long.179.pdf` (프로젝트 폴더 내) |

### 스택
```
Python 3.10+
lightrag-hku          # LightRAG 라이브러리
ollama                # 로컬 LLM 서버 클라이언트
networkx              # LightRAG 기본 그래프 백엔드 (자동 포함)
```

### 디렉토리 구조 (제안)
```
RAG/
├── main.py                  # CLI 진입점
├── critic_rag/
│   ├── __init__.py
│   ├── lightrag_wrapper.py  # LightRAG 초기화 및 쿼리 래퍼
│   ├── critic.py            # Error-Critic 모델 (Phase 1: LLM-as-Critic)
│   ├── error_taxonomy.py    # RAG-Critic 논문의 오류 분류체계
│   ├── agentic_workflow.py  # 에이전틱 워크플로우 오케스트레이터
│   └── executor.py          # 수정 전략 실행자 (재검색, 보정 등)
├── data/                    # 인덱싱할 텍스트 문서
├── storage/                 # LightRAG 파일 스토리지 (자동 생성)
├── requirements.txt
└── .env.example             # Ollama 엔드포인트 설정
```

### 핵심 파이프라인 흐름 (RAG-Critic 논문 기반)
```
사용자 쿼리
    │
    ▼
LightRAG (그래프+벡터 검색) → 초기 답변
    │
    ▼
Error-Critic 모델
  └─ 오류 없음? → 최종 출력
  └─ 오류 있음? → 오류 유형 분류
                      │
                      ▼
              Agentic Workflow (오류 유형별 전략 선택)
                ├─ 쿼리 재작성 → LightRAG 재검색
                ├─ 컨텍스트 보강 → 추가 청크 주입
                └─ 답변 직접 보정 → Executor LLM 재생성
                      │
                      ▼
              (반복 — 최대 max_iterations)
                      │
                      ▼
              최종 답변 출력
```

### LightRAG 설정 포인트
- `working_dir`: `./storage/`
- `llm_model_func`: Ollama `gemma4:e4b` (생성)
- `embedding_func`: Ollama 임베딩 (nomic-embed-text 등 별도 설정 가능)
- `graph_storage`: 기본 NetworkX (파일 저장)
- 쿼리 모드: `mix` (Local + Global 결합 — LightRAG 기본 권장)

---

## Assumptions Exposed & Resolved

| 가정 | 도전 질문 | 해결 |
|------|----------|------|
| Critic은 생성 후 평가자 | "Critic이 언제 동작하나?" | 논문 원본 방식 그대로: 생성 후 Error-Critic → Agentic Workflow |
| 별도 Critic 모델 학습 필요 | "zero-shot vs fine-tune?" | 두 방식 병행: Phase 1 zero-shot, Phase 2 fine-tune |
| 새로운 RAG 설계 | "완전히 새로 만드나?" | 아님 — 두 기존 시스템을 결합 |
| 클라우드 LLM 사용 | "어떤 LLM?" | 완전 로컬 Ollama gemma4:e4b |
| 복잡한 DB 필요 | "스토리지는?" | LightRAG 기본 파일 스토리지 그대로 |
| 성능 벤치마크 필요 | "성공 기준?" | MVP는 동작 확인만, 벤치마크는 이후 단계 |

---

## Ontology (Key Entities)

| Entity | Type | Fields | Relationships |
|--------|------|--------|---------------|
| CriticRAG | core domain | query, max_iterations, answer | contains LightRAG, contains Critic |
| LightRAG | core domain | working_dir, llm_model, query_mode | retrieves from TextDocument, generates Answer |
| Critic | core domain | model, error_type, feedback | evaluates Answer, triggers AgenticWorkflow |
| ErrorTaxonomy | supporting | error_categories, severity | used by Critic |
| AgenticWorkflow | supporting | strategy, iteration | selects Executor |
| Executor | supporting | strategy_type, prompt | modifies Query or Answer |
| TextDocument | external | content, filepath | indexed by LightRAG |
| KnowledgeGraph | supporting | nodes, edges | maintained by LightRAG |
| Answer | core domain | content, is_final, iteration | produced by LightRAG, evaluated by Critic |
| ErrorFeedback | supporting | error_type, gap, suggestion | produced by Critic |

---

## Ontology Convergence

| Round | Entities | New | Changed | Stable | Stability |
|-------|----------|-----|---------|--------|-----------|
| R1 (post-paper) | 8 | 8 | - | - | N/A |
| R4 | 9 | 1 | 0 | 8 | 89% |
| R9 (final) | 10 | 1 | 0 | 9 | 90% |

핵심 엔티티(LightRAG, Critic, Answer, AgenticWorkflow)는 Round 1부터 안정. 도메인 모델 수렴 확인.

---

## Interview Transcript

<details>
<summary>전체 Q&A (9라운드)</summary>

### Round 0
**Q:** 4개 컴포넌트 토폴로지가 맞나요?
**A:** 맞습니다.

### Round 1
**Q:** Critic이 RAG 시스템에서 어떤 역할을 하나요?
**A:** 깃허브와 논문을 직접 보고 판단하라 → ACL 2025 논문 `2025.acl-long.179.pdf` (RAG-Critic) 확인

### Round 2
**Q:** Critic은 fine-tune vs zero-shot 중 어떻게 구현?
**A:** 두 방식 병행 (Phase 1: zero-shot, Phase 2: fine-tune)
**Ambiguity:** 61%

### Round 3
**Q:** Critic이 나쁜 답변 발견 시 어떻게 반응?
**A:** 원본 RAG-Critic 방식 그대로. 두 RAG를 합치는 것임.
**Ambiguity:** 56%

### Round 4
**Q:** LLM은 무엇을 사용?
**A:** Ollama (로컬)
**Ambiguity:** 49%

### Round 5
**Q:** DB에 들어갈 텍스트 종류?
**A:** 지금은 연구용 텍스트
**Ambiguity:** 41%

### Round 6
**Q:** 성공 기준은 어떻게 확인?
**A:** 지금은 동작 확인만
**Ambiguity:** 31.2%

### Round 7
**Q:** LightRAG 스토리지 백엔드?
**A:** 로컬 파일, LightRAG 저장 방법 그대로
**Ambiguity:** 25.5%

### Round 8
**Q:** Ollama 모델은?
**A:** gemma4 e4b. Critic도 동일.
**Ambiguity:** 21.6%

### Round 9
**Q:** MVP 실행 방식?
**A:** Python 스크립트 (CLI)
**Ambiguity:** 16.2% ✅

</details>
