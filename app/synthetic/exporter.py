import csv
import json
from pathlib import Path

from pydantic import BaseModel

from app.synthetic.schemas import SyntheticDataset

ENTITY_FILES = {
    "departments": "departments",
    "insurance_plans": "insurance_plans",
    "insurance_products": "insurance_products",
    "employees": "employees",
    "awards": "awards",
    "best_employees": "best_employees",
}


def _write_json(path: Path, data: list | dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _write_csv(path: Path, records: list[BaseModel]) -> None:
    if not records:
        path.write_text("", encoding="utf-8")
        return

    fieldnames = list(records[0].model_dump().keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record.model_dump())


def export_dataset(dataset: SyntheticDataset, output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    for field, basename in ENTITY_FILES.items():
        records = getattr(dataset, field)
        json_path = output_dir / f"{basename}.json"
        csv_path = output_dir / f"{basename}.csv"

        _write_json(json_path, [r.model_dump() for r in records])
        _write_csv(csv_path, records)

        written[f"{basename}.json"] = json_path
        written[f"{basename}.csv"] = csv_path

    combined_path = output_dir / "dataset.json"
    _write_json(combined_path, dataset.model_dump())
    written["dataset.json"] = combined_path

    return written
