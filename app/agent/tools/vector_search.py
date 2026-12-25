from langchain_core.tools import tool

from app.config import settings
from app.retrieval.reranker import rerank_documents
from app.retrieval.timing import time_stage


@tool
def search_knowledge_base(query: str, department: str = "") -> str:
    """Semantic search over the insurance company knowledge base.

    Use for natural-language or fuzzy questions about employees, departments,
    insurance products, benefit plans, awards, or top performers.
    Optional department filter (e.g. Claims, HR, Sales).
    Backend: LlamaIndex VectorStoreIndex when enabled, else LangChain Chroma.
    """
    dept = department.strip() if department and department.lower() not in ("none", "all", "") else None

    if settings.use_llamaindex_retrieval:
        from app.retrieval.llamaindex_store import llama_similarity_search

        docs = llama_similarity_search(query, department=dept)
    else:
        from app.retrieval.vectorstore import similarity_search

        with time_stage("retrieve.vector_query"):
            docs = similarity_search(query, department=dept)

    reranked = rerank_documents(query, docs)

    if not reranked:
        return "No matching documents found in the knowledge base."

    parts = []
    for doc in reranked:
        source_id = doc.metadata.get("source_id", "unknown")
        score = doc.metadata.get("rerank_score", 0.0)
        parts.append(f"[{source_id}] (score: {score:.2f})\n{doc.page_content}")

    return "\n\n---\n\n".join(parts)
