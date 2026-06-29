import json
from pathlib import Path

from langchain_core.documents import Document

from app.ingestion.chunker import chunk_documents, new_document_id
from app.synthetic.schemas import (
    Award,
    BestEmployee,
    Department,
    Employee,
    InsurancePlan,
    InsuranceProduct,
    SyntheticDataset,
)


def load_dataset(path: Path) -> SyntheticDataset:
    data = json.loads(path.read_text(encoding="utf-8"))
    return SyntheticDataset.model_validate(data)


def _dept_name_map(dataset: SyntheticDataset) -> dict[str, str]:
    return {d.department_id: d.name for d in dataset.departments}


def dataset_to_documents(dataset: SyntheticDataset) -> list[Document]:
    dept_names = _dept_name_map(dataset)
    plan_names = {p.plan_id: p.plan_name for p in dataset.insurance_plans}
    documents: list[Document] = []

    # Departments — single reference document
    dept_lines = ["# Company Departments\n"]
    for d in dataset.departments:
        dept_lines.append(
            f"## {d.name} ({d.department_id})\n"
            f"Head: {d.head_name}\n"
            f"Location: {d.location}\n"
            f"Employee count: {d.employee_count}\n"
            f"Focus: {d.focus_area}\n"
        )
    documents.append(
        Document(
            page_content="\n".join(dept_lines),
            metadata={"entity_type": "departments", "department": "", "doc_type": "directory"},
        )
    )

    # Insurance plans — single reference document
    plan_lines = ["# Employee Insurance Benefit Plans\n"]
    for p in dataset.insurance_plans:
        plan_lines.append(
            f"## {p.plan_name} ({p.plan_id})\n"
            f"Coverage type: {p.coverage_type}\n"
            f"Monthly premium: ${p.monthly_premium:.2f}\n"
            f"Deductible: ${p.deductible:.2f}\n"
            f"Benefits: {p.benefits_summary}\n"
        )
    documents.append(
        Document(
            page_content="\n".join(plan_lines),
            metadata={"entity_type": "insurance_plans", "department": "HR", "doc_type": "benefits"},
        )
    )

    # Products — one document per product for precise retrieval
    for p in dataset.insurance_products:
        text = (
            f"# Insurance Product: {p.product_name}\n"
            f"Product ID: {p.product_id}\n"
            f"Category: {p.category}\n"
            f"Base premium: ${p.base_premium:.2f}\n"
            f"Target customer: {p.target_customer}\n"
            f"Description: {p.description}\n"
        )
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "entity_type": "insurance_product",
                    "entity_id": p.product_id,
                    "department": "Sales",
                    "doc_type": "product",
                },
            )
        )

    # Employees — one document per employee
    for e in dataset.employees:
        dept = dept_names.get(e.department_id, e.department_id)
        plan = plan_names.get(e.insurance_plan_id, e.insurance_plan_id)
        text = (
            f"# Employee: {e.full_name}\n"
            f"Employee ID: {e.employee_id}\n"
            f"Department: {dept} ({e.department_id})\n"
            f"Role: {e.role}\n"
            f"Hire date: {e.hire_date}\n"
            f"Performance rating: {e.performance_rating}\n"
            f"Insurance plan: {plan} ({e.insurance_plan_id})\n"
            f"Email: {e.email}\n"
        )
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "entity_type": "employee",
                    "entity_id": e.employee_id,
                    "department": dept,
                    "doc_type": "employee",
                },
            )
        )

    # Awards — one document per award
    for a in dataset.awards:
        text = (
            f"# Award: {a.award_name}\n"
            f"Award ID: {a.award_id}\n"
            f"Year: {a.year}\n"
            f"Category: {a.category}\n"
            f"Winner: {a.employee_name} ({a.employee_id})\n"
            f"Department: {a.department_name}\n"
            f"Citation: {a.citation}\n"
        )
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "entity_type": "award",
                    "entity_id": a.award_id,
                    "department": a.department_name,
                    "doc_type": "award",
                },
            )
        )

    # Best employees — single report document
    best_lines = ["# Top Performers Report\n"]
    for b in sorted(dataset.best_employees, key=lambda x: x.rank):
        best_lines.append(
            f"## Rank {b.rank}: {b.full_name} ({b.employee_id})\n"
            f"Department: {b.department_name}\n"
            f"Performance rating: {b.performance_rating}\n"
            f"Recognition: {b.recognition_reason}\n"
        )
    documents.append(
        Document(
            page_content="\n".join(best_lines),
            metadata={"entity_type": "best_employees", "department": "HR", "doc_type": "report"},
        )
    )

    return documents


def chunk_synthetic_documents(documents: list[Document]) -> list[Document]:
    all_chunks: list[Document] = []
    for doc in documents:
        entity_type = doc.metadata.get("entity_type", "synthetic")
        entity_id = doc.metadata.get("entity_id", new_document_id())
        document_id = f"synthetic_{entity_type}_{entity_id}"

        chunks = chunk_documents(
            [doc],
            document_id=document_id,
            filename=f"{entity_type}.txt",
            department=doc.metadata.get("department") or None,
            doc_type=doc.metadata.get("doc_type"),
        )
        for chunk in chunks:
            chunk.metadata["entity_type"] = entity_type
            if doc.metadata.get("entity_id"):
                chunk.metadata["entity_id"] = doc.metadata["entity_id"]
        all_chunks.extend(chunks)

    return all_chunks
