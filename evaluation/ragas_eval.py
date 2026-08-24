"""RAGAS + ops evaluation for CorpKB Agent."""

from __future__ import annotations

import logging
from collections.abc import Iterator

from evaluation.retrieval_metrics import load_golden_dataset
from evaluation.schemas import GoldenTestCase, RagasEvalResult

logger = logging.getLogger(__name__)

REFUSAL_MARKERS = (
    "don't have enough information",
    "do not have enough information",
    "not have enough information",
    "not in the knowledge base",
    "knowledge base to answer",
    "out of scope",
    "unrelated to",
    "can only answer",
    "cannot answer",
    "can't answer",
    "i don't know",
    "no information",
    "does not contain",
    "don't have that information",
    "do not have that information",
    "only answer questions based on the company knowledge base",
)


def answer_looks_like_refusal(answer: str) -> bool:
    text = (answer or "").lower()
    return any(marker in text for marker in REFUSAL_MARKERS)


def _patch_ragas_vertexai_import() -> None:
    """Newer langchain-community dropped VertexAI chat paths that RAGAS 0.4.3 still imports."""
    import sys
    import types

    name = "langchain_community.chat_models.vertexai"
    if name in sys.modules:
        return
    stub = types.ModuleType(name)

    class ChatVertexAI:  # noqa: N801 - match RAGAS import name
        pass

    stub.ChatVertexAI = ChatVertexAI
    sys.modules[name] = stub


def _metric_value(row: dict, *keys: str) -> float | None:
    import math

    for key in keys:
        if key in row and row[key] is not None:
            try:
                value = float(row[key])
                if math.isnan(value) or math.isinf(value):
                    return None
                return value
            except (TypeError, ValueError):
                continue
    return None


def _build_metrics():
    _patch_ragas_vertexai_import()
    from ragas.metrics import Faithfulness, ResponseRelevancy

    metrics = [Faithfulness(), ResponseRelevancy()]

    try:
        from ragas.metrics import LLMContextPrecisionWithReference

        metrics.append(LLMContextPrecisionWithReference())
    except ImportError:
        from ragas.metrics import ContextPrecision

        metrics.append(ContextPrecision())

    try:
        from ragas.metrics import LLMContextRecall

        metrics.append(LLMContextRecall())
    except ImportError:
        from ragas.metrics import ContextRecall

        metrics.append(ContextRecall())

    try:
        from ragas.metrics import FactualCorrectness

        metrics.append(FactualCorrectness())
    except ImportError:
        logger.warning("RAGAS FactualCorrectness is unavailable in this version")

    return metrics


def _build_ragas_dataset(traces: list[dict]):
    _patch_ragas_vertexai_import()
    from ragas.dataset_schema import EvaluationDataset, SingleTurnSample

    samples = [
        SingleTurnSample(
            user_input=trace["question"],
            retrieved_contexts=trace["retrieved_contexts"] or [""],
            response=trace["answer"],
            reference=trace["reference"],
        )
        for trace in traces
    ]
    return EvaluationDataset(samples=samples)


def _run_ragas(traces: list[dict]) -> list[dict]:
    _patch_ragas_vertexai_import()
    from langchain_openai import OpenAIEmbeddings
    from openai import OpenAI
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import llm_factory

    from app.config import settings

    if not traces:
        return []
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY required for RAGAS evaluation")

    client = OpenAI(api_key=settings.openai_api_key)
    llm = llm_factory(settings.eval_judge_model, client=client)
    lc_embeddings = OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
    )
    embeddings = LangchainEmbeddingsWrapper(lc_embeddings)
    dataset = _build_ragas_dataset(traces)
    result = evaluate(
        dataset,
        metrics=_build_metrics(),
        llm=llm,
        embeddings=embeddings,
    )
    table = result.to_pandas()
    return table.to_dict(orient="records")


def _result_from_trace(test: GoldenTestCase, trace: dict, ragas_row: dict | None) -> RagasEvalResult:
    row = ragas_row or {}
    generated = trace.get("answer", "")
    route = trace.get("route", "")
    refused = answer_looks_like_refusal(generated)
    return RagasEvalResult(
        faithfulness=_metric_value(row, "faithfulness"),
        answer_relevancy=_metric_value(row, "answer_relevancy", "response_relevancy"),
        context_precision=_metric_value(
            row,
            "llm_context_precision_with_reference",
            "context_precision",
        ),
        context_recall=_metric_value(row, "llm_context_recall", "context_recall", "nv_context_recall"),
        factual_correctness=_metric_value(row, "factual_correctness"),
        route=route,
        route_match=route == test.expected_route,
        refused=refused,
        refusal_correct=refused == test.should_refuse,
        citations_valid=bool(trace.get("citations_valid", False)),
        latency_ms=float(trace.get("latency_ms", 0.0)),
        generated_answer=generated,
    )


def collect_agent_traces(dataset_path=None) -> list[tuple[GoldenTestCase, dict]]:
    from app.agent.graph import run_agent

    traces: list[tuple[GoldenTestCase, dict]] = []
    for test in load_golden_dataset(dataset_path):
        agent_result = run_agent(test.question)
        traces.append(
            (
                test,
                {
                    "question": test.question,
                    "answer": agent_result.get("answer", ""),
                    "retrieved_contexts": agent_result.get("retrieved_contexts") or [],
                    "reference": test.reference_answer,
                    "route": agent_result.get("route", ""),
                    "citations_valid": agent_result.get("citations_valid", False),
                    "latency_ms": agent_result.get("latency_ms", 0.0),
                },
            )
        )
    return traces


def evaluate_all_ragas(
    dataset_path=None,
    *,
    traces: list[tuple[GoldenTestCase, dict]] | None = None,
    ragas_rows: list[dict] | None = None,
) -> Iterator[tuple[GoldenTestCase, RagasEvalResult, float]]:
    """Yield (test_case, result, progress_fraction) for each golden test."""
    paired = traces if traces is not None else collect_agent_traces(dataset_path)
    total = len(paired)
    if total == 0:
        return

    if ragas_rows is None:
        try:
            ragas_rows = _run_ragas([trace for _, trace in paired])
        except Exception:
            logger.exception("RAGAS evaluate() failed; returning ops metrics only")
            ragas_rows = []

    for i, (test, trace) in enumerate(paired):
        row = ragas_rows[i] if i < len(ragas_rows) else None
        result = _result_from_trace(test, trace, row)
        logger.info(
            "RAGAS eval %d/%d [%s] faith=%s relevancy=%s route_match=%s",
            i + 1,
            total,
            test.category,
            result.faithfulness,
            result.answer_relevancy,
            result.route_match,
        )
        yield test, result, (i + 1) / total
