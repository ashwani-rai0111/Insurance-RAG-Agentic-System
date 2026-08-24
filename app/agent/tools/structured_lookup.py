import re
from functools import lru_cache

from langchain_core.tools import tool

from app.synthetic.ingest import DEFAULT_DATASET_PATH
from app.synthetic.schemas import SyntheticDataset
from app.synthetic.to_documents import load_dataset


@lru_cache(maxsize=1)
def _get_dataset() -> SyntheticDataset:
    return load_dataset(DEFAULT_DATASET_PATH)


def _dept_name_map(dataset: SyntheticDataset) -> dict[str, str]:
    return {d.department_id: d.name for d in dataset.departments}


def _plan_name_map(dataset: SyntheticDataset) -> dict[str, str]:
    return {p.plan_id: p.plan_name for p in dataset.insurance_plans}


def lookup_structured_data(query: str) -> str:
    """Exact lookup in structured JSON records by ID or name."""
    dataset = _get_dataset()
    dept_names = _dept_name_map(dataset)
    plan_names = _plan_name_map(dataset)
    results: list[str] = []
    q_upper = query.upper()

    for match in re.findall(r"EMP\d+", q_upper):
        for employee in dataset.employees:
            if employee.employee_id == match:
                dept = dept_names.get(employee.department_id, employee.department_id)
                plan = plan_names.get(employee.insurance_plan_id, employee.insurance_plan_id)
                results.append(
                    f"# Employee: {employee.full_name}\n"
                    f"Employee ID: {employee.employee_id}\n"
                    f"Department: {dept} ({employee.department_id})\n"
                    f"Role: {employee.role}\n"
                    f"Hire date: {employee.hire_date}\n"
                    f"Performance rating: {employee.performance_rating}\n"
                    f"Insurance plan: {plan} ({employee.insurance_plan_id})\n"
                    f"Email: {employee.email}"
                )

    for match in re.findall(r"PROD\d+", q_upper):
        for product in dataset.insurance_products:
            if product.product_id == match:
                results.append(
                    f"# Insurance Product: {product.product_name}\n"
                    f"Product ID: {product.product_id}\n"
                    f"Category: {product.category}\n"
                    f"Base premium: ${product.base_premium:.2f}\n"
                    f"Target customer: {product.target_customer}\n"
                    f"Description: {product.description}"
                )

    for match in re.findall(r"PLAN\d+", q_upper):
        for plan in dataset.insurance_plans:
            if plan.plan_id == match:
                results.append(
                    f"# Plan: {plan.plan_name}\n"
                    f"Plan ID: {plan.plan_id}\n"
                    f"Coverage type: {plan.coverage_type}\n"
                    f"Monthly premium: ${plan.monthly_premium:.2f}\n"
                    f"Deductible: ${plan.deductible:.2f}\n"
                    f"Benefits: {plan.benefits_summary}"
                )

    q_lower = query.lower()
    for employee in dataset.employees:
        if employee.full_name.lower() in q_lower:
            dept = dept_names.get(employee.department_id, employee.department_id)
            plan = plan_names.get(employee.insurance_plan_id, employee.insurance_plan_id)
            results.append(
                f"# Employee: {employee.full_name}\n"
                f"Employee ID: {employee.employee_id}\n"
                f"Department: {dept}\n"
                f"Role: {employee.role}\n"
                f"Insurance plan: {plan}"
            )

    for product in dataset.insurance_products:
        if product.product_name.lower() in q_lower:
            results.append(
                f"# Insurance Product: {product.product_name}\n"
                f"Product ID: {product.product_id}\n"
                f"Category: {product.category}\n"
                f"Base premium: ${product.base_premium:.2f}"
            )

    if not results:
        return "No structured records matched the query."

    seen = set()
    unique: list[str] = []
    for item in results:
        if item not in seen:
            seen.add(item)
            unique.append(item)

    return "\n\n---\n\n".join(unique)


@tool
def lookup_structured_record(query: str) -> str:
    """Exact lookup in structured company records (JSON dataset).

    Use when the question contains employee/product/plan IDs (EMP###, PROD###, PLAN###)
    or asks for precise fields like email, premium, or role for a known record.
    """
    return lookup_structured_data(query)
