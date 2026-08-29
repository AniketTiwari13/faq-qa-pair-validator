"""Batch evaluation script for raw sample FAQ pairs."""

import json
from pathlib import Path
from faq_validator.core.schemas import QAPair
from faq_validator.models.ensemble import EnsembleValidator


def main():
    input_path = Path("data/raw/sample_faq_raw.json")
    output_path = Path("data/processed/sample_faq_processed.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Reading input FAQ dataset from {input_path}...")
    with open(input_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    pairs = [QAPair(id=d.get("id"), question=d["question"], answer=d["answer"]) for d in raw_data]

    validator = EnsembleValidator()
    print(f"Processing {len(pairs)} pairs through Ensemble Validator...")
    results = validator.batch_validate(pairs)

    processed_records = []
    for r in results:
        processed_records.append({
            "id": r.id,
            "question": r.question,
            "answer": r.answer,
            "status": r.status.value,
            "confidence_score": r.confidence_score,
            "reasoning": r.reasoning,
            "latency_ms": r.processing_time_ms,
        })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(processed_records, f, indent=2)

    print(f"Successfully wrote {len(processed_records)} validated pairs to {output_path}.")


if __name__ == "__main__":
    main()
