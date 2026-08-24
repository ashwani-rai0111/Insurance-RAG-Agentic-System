from langchain_core.documents import Document

from app.retrieval.llamaindex_store import (
    add_llama_documents,
    clear_llama_store,
    llama_similarity_search,
)


def test_llama_ingest_and_search(isolated_data_dirs):
    clear_llama_store()
    chunks = [
        Document(
            page_content="# Employee: Test User\nEmployee ID: EMP999\nDepartment: Claims",
            metadata={
                "source_id": "synthetic_employee_EMP999_chunk_0",
                "filename": "employee.txt",
                "department": "Claims",
                "doc_type": "employee",
                "entity_type": "employee",
            },
        )
    ]
    assert add_llama_documents(chunks) == 1

    hits = llama_similarity_search("Who is EMP999?", k=3)
    assert len(hits) >= 1
    assert "EMP999" in hits[0].page_content or "Test User" in hits[0].page_content


def test_llama_department_filter(isolated_data_dirs):
    clear_llama_store()
    chunks = [
        Document(
            page_content="Sales employee Alice",
            metadata={"source_id": "a", "department": "Sales"},
        ),
        Document(
            page_content="Claims employee Bob",
            metadata={"source_id": "b", "department": "Claims"},
        ),
    ]
    add_llama_documents(chunks)

    hits = llama_similarity_search("employee", k=5, department="Claims")
    assert hits
    assert all(h.metadata.get("department") == "Claims" for h in hits)
