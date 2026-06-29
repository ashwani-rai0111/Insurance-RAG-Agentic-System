from pydantic import BaseModel, Field


class Department(BaseModel):
    department_id: str
    name: str
    head_name: str
    location: str
    employee_count: int = Field(ge=1)
    focus_area: str


class InsurancePlan(BaseModel):
    plan_id: str
    plan_name: str
    coverage_type: str
    monthly_premium: float = Field(ge=0)
    deductible: float = Field(ge=0)
    benefits_summary: str


class InsuranceProduct(BaseModel):
    product_id: str
    product_name: str
    category: str
    description: str
    base_premium: float = Field(ge=0)
    target_customer: str


class Employee(BaseModel):
    employee_id: str
    full_name: str
    department_id: str
    role: str
    hire_date: str
    performance_rating: float = Field(ge=1.0, le=5.0)
    insurance_plan_id: str
    email: str


class Award(BaseModel):
    award_id: str
    award_name: str
    year: int = Field(ge=2020, le=2030)
    category: str
    employee_id: str
    employee_name: str
    department_name: str
    citation: str


class BestEmployee(BaseModel):
    employee_id: str
    full_name: str
    department_name: str
    performance_rating: float = Field(ge=1.0, le=5.0)
    recognition_reason: str
    rank: int = Field(ge=1, le=10)


class SyntheticDataset(BaseModel):
    departments: list[Department]
    insurance_plans: list[InsurancePlan]
    insurance_products: list[InsuranceProduct]
    employees: list[Employee]
    awards: list[Award]
    best_employees: list[BestEmployee]


# Wrappers for structured LLM output (one batch per entity type)
class DepartmentBatch(BaseModel):
    departments: list[Department]


class InsurancePlanBatch(BaseModel):
    insurance_plans: list[InsurancePlan]


class InsuranceProductBatch(BaseModel):
    insurance_products: list[InsuranceProduct]


class EmployeeBatch(BaseModel):
    employees: list[Employee]


class AwardBatch(BaseModel):
    awards: list[Award]


class BestEmployeeBatch(BaseModel):
    best_employees: list[BestEmployee]
