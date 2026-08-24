import logging

import httpx
from langchain_core.tools import tool

from app.config import settings

logger = logging.getLogger(__name__)

HF_LABELS = [
    "employee information",
    "insurance product",
    "benefit plan",
    "award or recognition",
    "department information",
    "general company question",
]


def _hf_zero_shot_classify(text: str) -> str:
    if not settings.huggingface_api_key:
        return "Hugging Face API key not configured; skipping query analysis."

    url = f"https://api-inference.huggingface.co/models/{settings.hf_zero_shot_model}"
    headers = {"Authorization": f"Bearer {settings.huggingface_api_key}"}
    payload = {
        "inputs": text,
        "parameters": {"candidate_labels": HF_LABELS},
    }

    try:
        response = httpx.post(url, headers=headers, json=payload, timeout=30.0)
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        logger.warning("HF inference failed: %s", exc)
        return f"Query analysis unavailable: {exc}"

    labels = data.get("labels") or []
    scores = data.get("scores") or []
    if not labels:
        return "Query analysis returned no labels."

    top_label = labels[0]
    top_score = scores[0] if scores else 0.0
    ranked = ", ".join(f"{label} ({score:.2f})" for label, score in zip(labels[:3], scores[:3]))
    return (
        f"Predicted topic: {top_label} (confidence {top_score:.2f}). "
        f"Top categories: {ranked}"
    )


@tool
def analyze_query_with_hf(query: str) -> str:
    """Analyze query topic using Hugging Face zero-shot classification.

    Use to identify whether the question is about employees, products, plans,
    awards, departments, or general company information before other lookups.
    """
    return _hf_zero_shot_classify(query)
