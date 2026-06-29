from pydantic import BaseModel, Field


class GoldenTestCase(BaseModel):
    question: str
    keywords: list[str]
    reference_answer: str
    category: str
    relevant_entity_ids: list[str] = Field(default_factory=list)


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
