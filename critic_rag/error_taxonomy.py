from dataclasses import dataclass, field
from enum import Enum


class ErrorCategory(str, Enum):
    """1st-tier: 7개 오류 유형 (RAG-Critic 원본 taxonomy)."""
    # 검색 오류 (Retrieval Errors)
    INCOMPLETE_INFORMATION = "incomplete_information"
    IRRELEVANT_INFORMATION = "irrelevant_information"
    ERRONEOUS_INFORMATION  = "erroneous_information"
    # 생성 오류 (Generation Errors)
    INCOMPLETE_RESPONSE    = "incomplete_response"
    INACCURATE_RESPONSE    = "inaccurate_response"
    IRRELEVANT_RESPONSE    = "irrelevant_response"
    VERBOSE_RESPONSE       = "verbose_response"
    NO_ERROR               = "no_error"


class ErrorSubCategory(str, Enum):
    """2nd-tier: 19개 세부 오류 유형 (RAG-Critic all_tags_structure_final.json 기반)."""
    # Incomplete Information (2)
    INSUFFICIENT_INFO_RETRIEVAL  = "insufficient_or_incomplete_information_retrieval"
    DATA_INSUFFICIENCY           = "data_insufficiency_in_retrieval"
    # Irrelevant Information (2)
    RELEVANCE_GAPS               = "relevance_gaps_in_retrieval"
    IRRELEVANT_INFO_RETRIEVAL    = "irrelevant_information_retrieval"
    # Erroneous Information (1)
    ERRONEOUS_INFO_RETRIEVAL     = "erroneous_information_retrieval"
    # Incomplete Response (5)
    OMISSION_OF_KEY_INFO         = "omission_of_key_information"
    LACK_OF_SPECIFICITY          = "lack_of_specificity"
    SPECIFICITY_PRECISION_ERRORS = "specificity_and_precision_errors"
    PARTIAL_COVERAGE_TEMPORAL    = "partial_coverage_and_temporal_issues"
    LACK_OF_PRACTICALITY         = "lack_of_practicality"
    # Inaccurate Response (4)
    CONTEXTUAL_UNDERSTANDING     = "contextual_understanding_errors"
    FACTUAL_INACCURACIES         = "factual_inaccuracies"
    INCORRECT_INCOMPLETE_ANSWERS = "incorrect_and_incomplete_answers"
    ENTITY_CONCEPT_CONFUSION     = "entity_and_concept_confusion"
    # Irrelevant Response (4)
    QUERY_MISINTERPRETATION      = "misinterpretation_of_queries_and_information"
    IRRELEVANT_TOPIC_DRIFT       = "irrelevant_content_and_topic_drift"
    OFF_TOPIC_REDUNDANT          = "off_topic_and_redundant_responses"
    CONTENT_CONTEXT_MISALIGN     = "content_and_context_misalignment"
    # Verbose Response (1)
    OVERLY_COMPLEX_REDUNDANT     = "overly_complex_and_redundant_response"

    NO_ERROR                     = "no_error"


# 2nd-tier → 1st-tier 매핑
SUBCATEGORY_PARENT: dict[ErrorSubCategory, ErrorCategory] = {
    ErrorSubCategory.INSUFFICIENT_INFO_RETRIEVAL:  ErrorCategory.INCOMPLETE_INFORMATION,
    ErrorSubCategory.DATA_INSUFFICIENCY:           ErrorCategory.INCOMPLETE_INFORMATION,
    ErrorSubCategory.RELEVANCE_GAPS:               ErrorCategory.IRRELEVANT_INFORMATION,
    ErrorSubCategory.IRRELEVANT_INFO_RETRIEVAL:    ErrorCategory.IRRELEVANT_INFORMATION,
    ErrorSubCategory.ERRONEOUS_INFO_RETRIEVAL:     ErrorCategory.ERRONEOUS_INFORMATION,
    ErrorSubCategory.OMISSION_OF_KEY_INFO:         ErrorCategory.INCOMPLETE_RESPONSE,
    ErrorSubCategory.LACK_OF_SPECIFICITY:          ErrorCategory.INCOMPLETE_RESPONSE,
    ErrorSubCategory.SPECIFICITY_PRECISION_ERRORS: ErrorCategory.INCOMPLETE_RESPONSE,
    ErrorSubCategory.PARTIAL_COVERAGE_TEMPORAL:    ErrorCategory.INCOMPLETE_RESPONSE,
    ErrorSubCategory.LACK_OF_PRACTICALITY:         ErrorCategory.INCOMPLETE_RESPONSE,
    ErrorSubCategory.CONTEXTUAL_UNDERSTANDING:     ErrorCategory.INACCURATE_RESPONSE,
    ErrorSubCategory.FACTUAL_INACCURACIES:         ErrorCategory.INACCURATE_RESPONSE,
    ErrorSubCategory.INCORRECT_INCOMPLETE_ANSWERS: ErrorCategory.INACCURATE_RESPONSE,
    ErrorSubCategory.ENTITY_CONCEPT_CONFUSION:     ErrorCategory.INACCURATE_RESPONSE,
    ErrorSubCategory.QUERY_MISINTERPRETATION:      ErrorCategory.IRRELEVANT_RESPONSE,
    ErrorSubCategory.IRRELEVANT_TOPIC_DRIFT:       ErrorCategory.IRRELEVANT_RESPONSE,
    ErrorSubCategory.OFF_TOPIC_REDUNDANT:          ErrorCategory.IRRELEVANT_RESPONSE,
    ErrorSubCategory.CONTENT_CONTEXT_MISALIGN:     ErrorCategory.IRRELEVANT_RESPONSE,
    ErrorSubCategory.OVERLY_COMPLEX_REDUNDANT:     ErrorCategory.VERBOSE_RESPONSE,
    ErrorSubCategory.NO_ERROR:                     ErrorCategory.NO_ERROR,
}

# 1st-tier → 해당하는 2nd-tier 목록 (역방향)
SUBCATEGORIES_BY_PARENT: dict[ErrorCategory, list[ErrorSubCategory]] = {}
for sub, parent in SUBCATEGORY_PARENT.items():
    SUBCATEGORIES_BY_PARENT.setdefault(parent, []).append(sub)

# 수정 전략 (1st-tier 기반)
CORRECTION_STRATEGY: dict[ErrorCategory, str] = {
    ErrorCategory.INCOMPLETE_INFORMATION: "query_expansion",
    ErrorCategory.IRRELEVANT_INFORMATION: "query_refinement",
    ErrorCategory.ERRONEOUS_INFORMATION:  "fact_correction",
    ErrorCategory.INCOMPLETE_RESPONSE:    "answer_expansion",
    ErrorCategory.INACCURATE_RESPONSE:    "answer_correction",
    ErrorCategory.IRRELEVANT_RESPONSE:    "query_redirect",
    ErrorCategory.VERBOSE_RESPONSE:       "answer_compression",
    ErrorCategory.NO_ERROR:               "none",
}

RETRIEVAL_ERROR_CATEGORIES = {
    ErrorCategory.INCOMPLETE_INFORMATION,
    ErrorCategory.IRRELEVANT_INFORMATION,
}

GENERATION_ERROR_CATEGORIES = {
    ErrorCategory.ERRONEOUS_INFORMATION,
    ErrorCategory.INCOMPLETE_RESPONSE,
    ErrorCategory.INACCURATE_RESPONSE,
    ErrorCategory.IRRELEVANT_RESPONSE,
    ErrorCategory.VERBOSE_RESPONSE,
}

CATEGORY_DESCRIPTIONS: dict[ErrorCategory, str] = {
    ErrorCategory.INCOMPLETE_INFORMATION: "검색된 컨텍스트가 질문에 답하기에 불충분하거나 부족함",
    ErrorCategory.IRRELEVANT_INFORMATION: "검색된 컨텍스트가 질문과 관련이 없음",
    ErrorCategory.ERRONEOUS_INFORMATION:  "검색된 컨텍스트에 사실적으로 잘못된 정보가 포함됨",
    ErrorCategory.INCOMPLETE_RESPONSE:    "답변이 질문의 핵심 정보를 누락함",
    ErrorCategory.INACCURATE_RESPONSE:    "답변이 문맥적으로 부정확하거나 사실과 다름",
    ErrorCategory.IRRELEVANT_RESPONSE:    "답변이 질문과 주제적으로 맞지 않음",
    ErrorCategory.VERBOSE_RESPONSE:       "답변이 불필요하게 길고 중복 내용이 많음",
    ErrorCategory.NO_ERROR:               "답변이 질문에 정확하고 충분하게 응답함",
}

SUBCATEGORY_DESCRIPTIONS: dict[ErrorSubCategory, str] = {
    ErrorSubCategory.INSUFFICIENT_INFO_RETRIEVAL:  "검색 결과가 불충분하거나 불완전함",
    ErrorSubCategory.DATA_INSUFFICIENCY:           "데이터 자체가 부족하여 검색 실패",
    ErrorSubCategory.RELEVANCE_GAPS:               "검색 결과와 질문 사이에 관련성 격차 존재",
    ErrorSubCategory.IRRELEVANT_INFO_RETRIEVAL:    "질문과 무관한 문서가 검색됨",
    ErrorSubCategory.ERRONEOUS_INFO_RETRIEVAL:     "사실적으로 잘못된 정보가 검색됨",
    ErrorSubCategory.OMISSION_OF_KEY_INFO:         "답변에서 핵심 정보가 누락됨",
    ErrorSubCategory.LACK_OF_SPECIFICITY:          "답변이 너무 일반적이고 구체성이 부족함",
    ErrorSubCategory.SPECIFICITY_PRECISION_ERRORS: "구체성 및 정밀도 오류",
    ErrorSubCategory.PARTIAL_COVERAGE_TEMPORAL:    "불완전한 커버리지 또는 시간적 오류",
    ErrorSubCategory.LACK_OF_PRACTICALITY:         "실용적이지 않은 답변",
    ErrorSubCategory.CONTEXTUAL_UNDERSTANDING:     "문맥 이해 오류",
    ErrorSubCategory.FACTUAL_INACCURACIES:         "사실적 부정확성",
    ErrorSubCategory.INCORRECT_INCOMPLETE_ANSWERS: "잘못되거나 불완전한 답변",
    ErrorSubCategory.ENTITY_CONCEPT_CONFUSION:     "개체 또는 개념 혼동",
    ErrorSubCategory.QUERY_MISINTERPRETATION:      "질의 또는 정보 오해",
    ErrorSubCategory.IRRELEVANT_TOPIC_DRIFT:       "무관한 내용 또는 주제 이탈",
    ErrorSubCategory.OFF_TOPIC_REDUNDANT:          "주제를 벗어나거나 중복된 응답",
    ErrorSubCategory.CONTENT_CONTEXT_MISALIGN:     "내용과 문맥의 불일치",
    ErrorSubCategory.OVERLY_COMPLEX_REDUNDANT:     "과도하게 복잡하거나 중복된 응답",
    ErrorSubCategory.NO_ERROR:                     "오류 없음",
}


@dataclass
class ErrorFeedback:
    error_type: ErrorCategory          # 1st-tier
    sub_category: ErrorSubCategory     # 2nd-tier
    gap: str
    suggestion: str
    needs_correction: bool
    correction_strategy: str = field(init=False)

    def __post_init__(self):
        self.correction_strategy = CORRECTION_STRATEGY[self.error_type]

    @classmethod
    def no_error(cls) -> "ErrorFeedback":
        return cls(
            error_type=ErrorCategory.NO_ERROR,
            sub_category=ErrorSubCategory.NO_ERROR,
            gap="",
            suggestion="",
            needs_correction=False,
        )
