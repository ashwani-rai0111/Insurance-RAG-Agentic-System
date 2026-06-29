import logging
from collections.abc import Iterator

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.agent.graph import run_agent
from app.config import settings
from evaluation.retrieval_metrics import load_golden_dataset
from evaluation.schemas import AnswerEvalResult, GoldenTestCase

logger = logging.getLogger(__name__)

JUDGE_PROMPT = """You are an expert evaluator for a RAG system at an insurance company.

Score the GENERATED answer against the REFERENCE answer for the given QUESTION.
Use a 1-5 scale (1=poor, 5=excellent) for each dimension:

- accuracy: factual correctness compared to the reference
- completeness: covers the key information in the reference
- relevance: directly addresses the question without irrelevant content

QUESTION:
{question}

REFERENCE ANSWER:
{reference_answer}

GENERATED ANSWER:
{generated_answer}

Score each dimension as a number from 1 to 5."""


class JudgeScores(BaseModel):
    accuracy: float = Field(ge=1, le=5)
    completeness: float = Field(ge=1, le=5)
    relevance: float = Field(ge=1, le=5)


def judge_answer(
    question: str,
    reference_answer: str,
    generated_answer: str,
) -> JudgeScores:
    llm = ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.openai_api_key or None,
        temperature=0,
    )
    structured = llm.with_structured_output(JudgeScores)
    return structured.invoke(
        JUDGE_PROMPT.format(
            question=question,
            reference_answer=reference_answer,
            generated_answer=generated_answer,
        )
    )


def evaluate_answer(test: GoldenTestCase) -> AnswerEvalResult:
    agent_result = run_agent(test.question)
    generated = agent_result.get("answer", "")

    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY required for answer evaluation")

    scores = judge_answer(test.question, test.reference_answer, generated)

    return AnswerEvalResult(
        accuracy=scores.accuracy,
        completeness=scores.completeness,
        relevance=scores.relevance,
        generated_answer=generated,
    )


def evaluate_all_answers(
    dataset_path=None,
) -> Iterator[tuple[GoldenTestCase, AnswerEvalResult, float]]:
    """Yield (test_case, result, progress_fraction) for each golden test."""
    tests = load_golden_dataset(dataset_path)
    total = len(tests)

    for i, test in enumerate(tests):
        result = evaluate_answer(test)
        progress = (i + 1) / total
        logger.info(
            "Answer eval %d/%d [%s] accuracy=%.1f completeness=%.1f relevance=%.1f",
            i + 1,
            total,
            test.category,
            result.accuracy,
            result.completeness,
            result.relevance,
        )
        yield test, result, progress
