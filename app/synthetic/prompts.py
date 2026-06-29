SYSTEM_PROMPT = (
    "You generate realistic fictional data for a mid-size insurance company. "
    "All names, IDs, emails, and details are entirely synthetic. "
    "Use consistent ID formats as instructed. Return exactly the requested number of records."
)

DEPARTMENTS_PROMPT = """Generate exactly {count} departments for an insurance company.

Use department_id format: DEPT001, DEPT002, etc.
Include diverse departments such as Sales, Underwriting, Claims, HR, and Actuarial.

Each department needs: department_id, name, head_name, location (US city), employee_count (realistic 5-50), focus_area."""

INSURANCE_PLANS_PROMPT = """Generate exactly {count} employee insurance benefit plans.

Use plan_id format: PLAN001, PLAN002, etc.
Include a mix of health, dental, and vision plans with varied premiums and deductibles.

Each plan needs: plan_id, plan_name, coverage_type, monthly_premium, deductible, benefits_summary."""

INSURANCE_PRODUCTS_PROMPT = """Generate exactly {count} insurance products sold by the company.

Use product_id format: PROD{id_start:03d} through PROD{id_end:03d} (sequential, no gaps).
{existing_note}
Include diverse categories: Life, Auto, Home, Commercial, Health, Travel, Pet, Umbrella, Disability, and specialty lines.

Each product needs: product_id, product_name, category, description, base_premium, target_customer."""

EMPLOYEES_PROMPT = """Generate exactly {count} employees for an insurance company.

Use employee_id format: EMP{id_start:03d} through EMP{id_end:03d} (sequential, no gaps).
Email format: firstname.lastname@shieldway-insurance.com (use unique synthetic names).
{existing_note}

Available departments (use department_id exactly as shown):
{departments}

Available insurance plans (use insurance_plan_id exactly as shown):
{plans}

Each employee needs: employee_id, full_name, department_id, role, hire_date (YYYY-MM-DD between 2018-2024),
performance_rating (1.0-5.0), insurance_plan_id, email.

Distribute employees across departments. Vary performance ratings realistically."""

AWARDS_PROMPT = """Generate exactly {count} employee awards for an insurance company.

Use award_id format: AWD001, AWD002, etc.
Use year 2024 or 2025. Categories: Excellence, Leadership, Innovation, Customer Service, Sales.

Available employees (use employee_id and names exactly as shown):
{employees}

Each award needs: award_id, award_name, year, category, employee_id, employee_name, department_name, citation (1-2 sentences)."""

BEST_EMPLOYEES_PROMPT = """Write recognition_reason text for the top {count} employees listed below.
These are the company's best performers ranked by performance rating.

Employees (preserve all fields exactly; only add/update recognition_reason):
{employees}

For each employee return: employee_id, full_name, department_name, performance_rating, recognition_reason (2-3 sentences explaining why they are a top performer), rank (1 = highest rating)."""
