from pydantic import BaseModel, Field


class GoldenTestCase(BaseModel):
    question: str
    keywords: list[str]
    reference_answer: str
    category: str
    relevant_entity_ids: list[str] = Field(default_factory=list)
    expected_route: str = "factual_lookup"
    should_refuse: bool = False
    notes: str = ""


class RetrievalEvalResult(BaseModel):
    mrr: float
    ndcg: float
    precision_at_k: float
    recall_at_k: float
    keyword_coverage: float
    k: int


class AnswerEvalResult(BaseModel):
    accuracy: float
    completeness: float
    relevance: float
    generated_answer: str


class RagasEvalResult(BaseModel):
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    context_precision: float | None = None
    context_recall: float | None = None
    factual_correctness: float | None = None
    route: str = ""
    route_match: bool = False
    refused: bool = False
    refusal_correct: bool = False
    citations_valid: bool = False
    latency_ms: float = 0.0
    generated_answer: str = ""
