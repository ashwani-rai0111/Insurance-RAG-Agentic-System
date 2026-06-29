#!/usr/bin/env python3
"""Generate synthetic insurance company data using OpenAI."""

import argparse
import logging
import sys
from pathlib import Path

# Allow running as `python scripts/generate_synthetic_data.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.synthetic.exporter import export_dataset
from app.synthetic.generator import SyntheticDataGenerator
from app.synthetic.schemas import SyntheticDataset

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "data" / "synthetic"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic insurance company data")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output directory (default: {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args()

    try:
        generator = SyntheticDataGenerator()
        dataset = generator.generate()
        written = export_dataset(dataset, args.output)
    except ValueError as exc:
        logger.error("%s", exc)
        sys.exit(1)
    except Exception as exc:
        logger.error("Generation failed: %s", exc)
        sys.exit(1)

    print(f"\nSynthetic data written to {args.output.resolve()}/\n")
    for name, path in sorted(written.items()):
        print(f"  {name}")

    total = sum(len(getattr(dataset, f)) for f in SyntheticDataset.model_fields)
    print(f"\nTotal records: {total}")


if __name__ == "__main__":
    main()
