#!/usr/bin/env python3
"""Demo script for CorpKB Agent — synthetic insurance data."""

import argparse
import sys

import httpx

BASE_URL = "http://localhost:8000"

DEMO_QUERIES = [
    ("Who are the top 3 best employees?", None),
    ("Who won the Top Sales Performer award in 2024?", None),
    ("What auto insurance product does the company offer?", None),
    ("What is the monthly premium for the Comprehensive Health Plan?", None),
    ("Who is Grace Davis?", None),
    ("Where is the Actuarial department located?", None),
    ("Hello", None),
]


def ingest_synthetic(base_url: str, clear: bool = True) -> None:
    print("Ingesting synthetic insurance dataset into vector DB...")
    resp = httpx.post(
        f"{base_url}/api/v1/data/synthetic/ingest",
        json={"clear_existing": clear},
        timeout=300,
    )
    resp.raise_for_status()
    result = resp.json()
    print(f"  Ingested {result['chunks_created']} chunks from {result['source_documents']} source documents")
    print(f"  Employees: {result['employees']} | Products: {result['insurance_products']} | Awards: {result['awards']}")


def show_stats(base_url: str) -> None:
    resp = httpx.get(f"{base_url}/api/v1/data/stats", timeout=10)
    resp.raise_for_status()
    stats = resp.json()
    vs = stats["vector_store"]
    print(f"\nVector store: {vs['total_chunks']} chunks")
    if vs.get("by_entity_type"):
        for etype, count in sorted(vs["by_entity_type"].items()):
            print(f"  - {etype}: {count}")


def run_demo_queries(base_url: str) -> None:
    print("\nRunning demo queries...")
    for question, department in DEMO_QUERIES:
        payload = {"question": question}
        if department:
            payload["department"] = department

        resp = httpx.post(f"{base_url}/api/v1/chat/query", json=payload, timeout=180)
        resp.raise_for_status()
        result = resp.json()

        print(f"\nQ: {question}")
        print(f"Route: {result['route']}")
        print(f"A: {result['answer'][:300]}{'...' if len(result['answer']) > 300 else ''}")
        if result.get("sources"):
            print(f"Sources: {len(result['sources'])} citation(s)")


def main():
    parser = argparse.ArgumentParser(description="CorpKB Agent demo — synthetic insurance data")
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--ingest-only", action="store_true")
    parser.add_argument("--query-only", action="store_true")
    parser.add_argument("--no-clear", action="store_true", help="Do not clear vector DB before ingest")
    args = parser.parse_args()

    try:
        httpx.get(f"{args.base_url}/health", timeout=5).raise_for_status()
    except httpx.HTTPError:
        print(f"Error: CorpKB Agent not reachable at {args.base_url}")
        print("Start the server with: uvicorn app.main:app --reload")
        sys.exit(1)

    if not args.query_only:
        ingest_synthetic(args.base_url, clear=not args.no_clear)
        show_stats(args.base_url)

    if not args.ingest_only:
        run_demo_queries(args.base_url)


if __name__ == "__main__":
    main()
