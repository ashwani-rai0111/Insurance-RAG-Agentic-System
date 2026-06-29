from pydantic import BaseModel, Field


class IngestSyntheticRequest(BaseModel):
    clear_existing: bool = True


class IngestSyntheticResponse(BaseModel):
    status: str = "ingested"
    source_documents: int
    chunks_created: int
    departments: int
    insurance_plans: int
    insurance_products: int
    employees: int
    awards: int
    best_employees: int


class SyntheticDatasetSummary(BaseModel):
    departments: int
    insurance_plans: int
    insurance_products: int
    employees: int
    awards: int
    best_employees: int
    dataset_path: str


class VectorStoreStats(BaseModel):
    total_chunks: int
    by_entity_type: dict[str, int] = Field(default_factory=dict)


class DataStatsResponse(BaseModel):
    vector_store: VectorStoreStats
    dataset: SyntheticDatasetSummary | None = None
