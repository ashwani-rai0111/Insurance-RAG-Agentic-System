import json
import logging
from typing import TypeVar

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError

from app.config import settings
from app.synthetic.prompts import (
    AWARDS_PROMPT,
    BEST_EMPLOYEES_PROMPT,
    DEPARTMENTS_PROMPT,
    EMPLOYEES_PROMPT,
    INSURANCE_PLANS_PROMPT,
    INSURANCE_PRODUCTS_PROMPT,
    SYSTEM_PROMPT,
)
from app.synthetic.schemas import (
    Award,
    AwardBatch,
    BestEmployee,
    BestEmployeeBatch,
    Department,
    DepartmentBatch,
    Employee,
    EmployeeBatch,
    InsurancePlan,
    InsurancePlanBatch,
    InsuranceProduct,
    InsuranceProductBatch,
    SyntheticDataset,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

COUNTS = {
    "departments": 5,
    "insurance_plans": 5,
    "insurance_products": 30,
    "employees": 30,
    "awards": 10,
    "best_employees": 10,
}

BATCH_SIZE = 10


class SyntheticDataGenerator:
    def __init__(self) -> None:
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not configured. Set it in .env before generating data.")

        self._llm = ChatOpenAI(
            model=settings.llm_model,
            api_key=settings.openai_api_key,
            temperature=0.7,
        )

    def _invoke_structured(self, prompt: str, schema: type[T], retries: int = 1) -> T:
        structured_llm = self._llm.with_structured_output(schema)
        last_error: Exception | None = None

        for attempt in range(retries + 1):
            try:
                return structured_llm.invoke(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ]
                )
            except (ValidationError, ValueError) as exc:
                last_error = exc
                logger.warning("Structured output attempt %d failed: %s", attempt + 1, exc)

        raise RuntimeError(f"Failed to generate valid structured data: {last_error}") from last_error

    def generate_departments(self) -> list[Department]:
        prompt = DEPARTMENTS_PROMPT.format(count=COUNTS["departments"])
        result = self._invoke_structured(prompt, DepartmentBatch)
        logger.info("Generated %d departments", len(result.departments))
        return result.departments

    def generate_insurance_plans(self) -> list[InsurancePlan]:
        prompt = INSURANCE_PLANS_PROMPT.format(count=COUNTS["insurance_plans"])
        result = self._invoke_structured(prompt, InsurancePlanBatch)
        logger.info("Generated %d insurance plans", len(result.insurance_plans))
        return result.insurance_plans

    def generate_insurance_products(self) -> list[InsuranceProduct]:
        total = COUNTS["insurance_products"]
        products: list[InsuranceProduct] = []
        start = 1

        while len(products) < total:
            batch_count = min(BATCH_SIZE, total - len(products))
            id_start = start
            id_end = start + batch_count - 1
            existing_note = ""
            if products:
                existing_note = (
                    "Already generated product IDs (do not duplicate): "
                    + ", ".join(p.product_id for p in products)
                )

            prompt = INSURANCE_PRODUCTS_PROMPT.format(
                count=batch_count,
                id_start=id_start,
                id_end=id_end,
                existing_note=existing_note,
            )
            result = self._invoke_structured(prompt, InsuranceProductBatch)
            products.extend(result.insurance_products)
            start = id_end + 1
            logger.info("Generated %d / %d insurance products", len(products), total)

        return products[:total]

    def generate_employees(
        self,
        departments: list[Department],
        plans: list[InsurancePlan],
    ) -> list[Employee]:
        total = COUNTS["employees"]
        employees: list[Employee] = []
        start = 1
        dept_json = json.dumps([d.model_dump() for d in departments], indent=2)
        plans_json = json.dumps([p.model_dump() for p in plans], indent=2)

        while len(employees) < total:
            batch_count = min(BATCH_SIZE, total - len(employees))
            id_start = start
            id_end = start + batch_count - 1
            existing_note = ""
            if employees:
                existing_note = (
                    "Already generated employee IDs (do not duplicate): "
                    + ", ".join(e.employee_id for e in employees)
                )

            prompt = EMPLOYEES_PROMPT.format(
                count=batch_count,
                id_start=id_start,
                id_end=id_end,
                existing_note=existing_note,
                departments=dept_json,
                plans=plans_json,
            )
            result = self._invoke_structured(prompt, EmployeeBatch)
            self._validate_employees(result.employees, departments, plans)
            employees.extend(result.employees)
            start = id_end + 1
            logger.info("Generated %d / %d employees", len(employees), total)

        return employees[:total]

    def generate_awards(
        self,
        employees: list[Employee],
        departments: list[Department],
    ) -> list[Award]:
        dept_map = {d.department_id: d.name for d in departments}
        employee_context = [
            {
                **e.model_dump(),
                "department_name": dept_map.get(e.department_id, "Unknown"),
            }
            for e in employees
        ]
        prompt = AWARDS_PROMPT.format(
            count=COUNTS["awards"],
            employees=json.dumps(employee_context, indent=2),
        )
        result = self._invoke_structured(prompt, AwardBatch)
        self._validate_awards(result.awards, employees)
        logger.info("Generated %d awards", len(result.awards))
        return result.awards

    def generate_best_employees(
        self,
        employees: list[Employee],
        departments: list[Department],
    ) -> list[BestEmployee]:
        dept_map = {d.department_id: d.name for d in departments}
        top_employees = sorted(employees, key=lambda e: e.performance_rating, reverse=True)[
            : COUNTS["best_employees"]
        ]
        employee_context = [
            {
                "employee_id": e.employee_id,
                "full_name": e.full_name,
                "department_name": dept_map.get(e.department_id, "Unknown"),
                "performance_rating": e.performance_rating,
                "rank": i + 1,
            }
            for i, e in enumerate(top_employees)
        ]
        prompt = BEST_EMPLOYEES_PROMPT.format(
            count=COUNTS["best_employees"],
            employees=json.dumps(employee_context, indent=2),
        )
        result = self._invoke_structured(prompt, BestEmployeeBatch)
        result.best_employees.sort(key=lambda b: b.rank)
        logger.info("Generated %d best employees", len(result.best_employees))
        return result.best_employees

    def generate(self) -> SyntheticDataset:
        logger.info("Starting synthetic data generation...")
        departments = self.generate_departments()
        insurance_plans = self.generate_insurance_plans()
        insurance_products = self.generate_insurance_products()
        employees = self.generate_employees(departments, insurance_plans)
        awards = self.generate_awards(employees, departments)
        best_employees = self.generate_best_employees(employees, departments)

        dataset = SyntheticDataset(
            departments=departments,
            insurance_plans=insurance_plans,
            insurance_products=insurance_products,
            employees=employees,
            awards=awards,
            best_employees=best_employees,
        )
        logger.info(
            "Generation complete: %d total records",
            sum(len(getattr(dataset, field)) for field in SyntheticDataset.model_fields),
        )
        return dataset

    @staticmethod
    def _validate_employees(
        employees: list[Employee],
        departments: list[Department],
        plans: list[InsurancePlan],
    ) -> None:
        dept_ids = {d.department_id for d in departments}
        plan_ids = {p.plan_id for p in plans}
        for emp in employees:
            if emp.department_id not in dept_ids:
                raise ValueError(f"Employee {emp.employee_id} references unknown department {emp.department_id}")
            if emp.insurance_plan_id not in plan_ids:
                raise ValueError(f"Employee {emp.employee_id} references unknown plan {emp.insurance_plan_id}")

    @staticmethod
    def _validate_awards(awards: list[Award], employees: list[Employee]) -> None:
        emp_ids = {e.employee_id for e in employees}
        for award in awards:
            if award.employee_id not in emp_ids:
                raise ValueError(f"Award {award.award_id} references unknown employee {award.employee_id}")
