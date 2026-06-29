"""Gradio RAG Evaluation Dashboard for CorpKB Agent."""

import logging
import sys
from collections import defaultdict
from pathlib import Path

import gradio as gr
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluation.eval import evaluate_all_answers, evaluate_all_retrieval

logging.basicConfig(level=logging.INFO)

# Color coding thresholds - Retrieval
MRR_GREEN = 0.9
MRR_AMBER = 0.75
NDCG_GREEN = 0.9
NDCG_AMBER = 0.75
PRECISION_GREEN = 0.8
PRECISION_AMBER = 0.6
COVERAGE_GREEN = 90.0
COVERAGE_AMBER = 75.0

# Color coding thresholds - Answer (1-5 scale)
ANSWER_GREEN = 4.5
ANSWER_AMBER = 4.0


def get_color(value: float, metric_type: str) -> str:
    if metric_type == "mrr":
        if value >= MRR_GREEN:
            return "green"
        if value >= MRR_AMBER:
            return "orange"
        return "red"
    if metric_type == "ndcg":
        if value >= NDCG_GREEN:
            return "green"
        if value >= NDCG_AMBER:
            return "orange"
        return "red"
    if metric_type == "precision":
        if value >= PRECISION_GREEN:
            return "green"
        if value >= PRECISION_AMBER:
            return "orange"
        return "red"
    if metric_type == "coverage":
        if value >= COVERAGE_GREEN:
            return "green"
        if value >= COVERAGE_AMBER:
            return "orange"
        return "red"
    if metric_type in ["accuracy", "completeness", "relevance"]:
        if value >= ANSWER_GREEN:
            return "green"
        if value >= ANSWER_AMBER:
            return "orange"
        return "red"
    return "black"


def format_metric_html(
    label: str,
    value: float,
    metric_type: str,
    is_percentage: bool = False,
    score_format: bool = False,
) -> str:
    color = get_color(value, metric_type)
    if is_percentage:
        value_str = f"{value:.1f}%"
    elif score_format:
        value_str = f"{value:.2f}/5"
    else:
        value_str = f"{value:.4f}"
    return f"""
    <div style="margin: 10px 0; padding: 15px; background-color: #f5f5f5; border-radius: 8px; border-left: 5px solid {color};">
        <div style="font-size: 14px; color: #666; margin-bottom: 5px;">{label}</div>
        <div style="font-size: 28px; font-weight: bold; color: {color};">{value_str}</div>
    </div>
    """


def run_retrieval_evaluation(progress=gr.Progress()):
    total_mrr = 0.0
    total_ndcg = 0.0
    total_precision = 0.0
    total_recall = 0.0
    total_coverage = 0.0
    category_mrr = defaultdict(list)
    count = 0

    for test, result, prog_value in evaluate_all_retrieval():
        count += 1
        total_mrr += result.mrr
        total_ndcg += result.ndcg
        total_precision += result.precision_at_k
        total_recall += result.recall_at_k
        total_coverage += result.keyword_coverage
        category_mrr[test.category].append(result.mrr)
        progress(prog_value, desc=f"Evaluating retrieval {count}...")

    if count == 0:
        return "<div>No tests found in golden dataset.</div>", pd.DataFrame()

    avg_mrr = total_mrr / count
    avg_ndcg = total_ndcg / count
    avg_precision = total_precision / count
    avg_recall = total_recall / count
    avg_coverage = total_coverage / count
    k = result.k

    final_html = f"""
    <div style="padding: 0;">
        {format_metric_html("Mean Reciprocal Rank (MRR)", avg_mrr, "mrr")}
        {format_metric_html("Normalized DCG (nDCG)", avg_ndcg, "ndcg")}
        {format_metric_html(f"Precision@{k}", avg_precision, "precision")}
        {format_metric_html(f"Recall@{k}", avg_recall, "mrr")}
        {format_metric_html("Keyword Coverage", avg_coverage, "coverage", is_percentage=True)}
        <div style="margin-top: 20px; padding: 10px; background-color: #d4edda; border-radius: 5px; text-align: center; border: 1px solid #c3e6cb;">
            <span style="font-size: 14px; color: #155724; font-weight: bold;">Evaluation Complete: {count} tests</span>
        </div>
    </div>
    """

    category_data = [
        {"Category": cat, "Average MRR": sum(scores) / len(scores)}
        for cat, scores in category_mrr.items()
    ]
    return final_html, pd.DataFrame(category_data)


def run_answer_evaluation(progress=gr.Progress()):
    total_accuracy = 0.0
    total_completeness = 0.0
    total_relevance = 0.0
    category_accuracy = defaultdict(list)
    count = 0

    for test, result, prog_value in evaluate_all_answers():
        count += 1
        total_accuracy += result.accuracy
        total_completeness += result.completeness
        total_relevance += result.relevance
        category_accuracy[test.category].append(result.accuracy)
        progress(prog_value, desc=f"Evaluating answers {count}...")

    if count == 0:
        return "<div>No tests found in golden dataset.</div>", pd.DataFrame()

    avg_accuracy = total_accuracy / count
    avg_completeness = total_completeness / count
    avg_relevance = total_relevance / count

    final_html = f"""
    <div style="padding: 0;">
        {format_metric_html("Accuracy", avg_accuracy, "accuracy", score_format=True)}
        {format_metric_html("Completeness", avg_completeness, "completeness", score_format=True)}
        {format_metric_html("Relevance", avg_relevance, "relevance", score_format=True)}
        <div style="margin-top: 20px; padding: 10px; background-color: #d4edda; border-radius: 5px; text-align: center; border: 1px solid #c3e6cb;">
            <span style="font-size: 14px; color: #155724; font-weight: bold;">Evaluation Complete: {count} tests (LLM-as-judge)</span>
        </div>
    </div>
    """

    category_data = [
        {"Category": cat, "Average Accuracy": sum(scores) / len(scores)}
        for cat, scores in category_accuracy.items()
    ]
    return final_html, pd.DataFrame(category_data)


def main():
    theme = gr.themes.Soft(font=["Inter", "system-ui", "sans-serif"])

    with gr.Blocks(title="CorpKB RAG Evaluation", theme=theme) as app:
        gr.Markdown("# CorpKB RAG Evaluation Dashboard")
        gr.Markdown(
            "Evaluate retrieval (MRR, nDCG, Precision@K, Recall@K) and answer quality "
            "(LLM-as-judge) against the golden dataset in `evaluation/golden_dataset.json`."
        )

        gr.Markdown("## Retrieval Evaluation")
        retrieval_button = gr.Button("Run Retrieval Evaluation", variant="primary", size="lg")

        with gr.Row():
            with gr.Column(scale=1):
                retrieval_metrics = gr.HTML(
                    "<div style='padding: 20px; text-align: center; color: #999;'>"
                    "Click 'Run Retrieval Evaluation' to start</div>"
                )
            with gr.Column(scale=1):
                retrieval_chart = gr.BarPlot(
                    x="Category",
                    y="Average MRR",
                    title="Average MRR by Category",
                    y_lim=[0, 1],
                    height=400,
                )

        gr.Markdown("## Answer Evaluation")
        gr.Markdown("*Runs the full RAG agent + OpenAI judge per question — may take several minutes.*")
        answer_button = gr.Button("Run Answer Evaluation", variant="primary", size="lg")

        with gr.Row():
            with gr.Column(scale=1):
                answer_metrics = gr.HTML(
                    "<div style='padding: 20px; text-align: center; color: #999;'>"
                    "Click 'Run Answer Evaluation' to start</div>"
                )
            with gr.Column(scale=1):
                answer_chart = gr.BarPlot(
                    x="Category",
                    y="Average Accuracy",
                    title="Average Accuracy by Category",
                    y_lim=[1, 5],
                    height=400,
                )

        retrieval_button.click(
            fn=run_retrieval_evaluation,
            outputs=[retrieval_metrics, retrieval_chart],
        )
        answer_button.click(
            fn=run_answer_evaluation,
            outputs=[answer_metrics, answer_chart],
        )

    app.launch(server_name="127.0.0.1", server_port=7861)


if __name__ == "__main__":
    main()
