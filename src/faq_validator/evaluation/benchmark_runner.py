"""Automated benchmark execution engine across test suites and model configurations."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from faq_validator.core.logger import logger
from faq_validator.core.schemas import QAPair, ValidationStatus
from faq_validator.evaluation.metrics import EvaluationMetrics
from faq_validator.models.ensemble import EnsembleValidator


class BenchmarkRunner:
    """Loads benchmark suites, executes all validator pipelines, and aggregates comparative statistics."""

    def __init__(self, benchmark_file: Optional[str] = None):
        self.benchmark_path = Path(benchmark_file or "data/benchmark/validation_benchmark.json")
        self.metrics_engine = EvaluationMetrics()

    def load_benchmark_data(self) -> List[Dict[str, Any]]:
        """Loads JSON benchmark suite."""
        if not self.benchmark_path.exists():
            raise FileNotFoundError(f"Benchmark file not found at {self.benchmark_path}")

        with open(self.benchmark_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data

    def run_benchmark(self, ensemble: Optional[EnsembleValidator] = None) -> Dict[str, Any]:
        """Runs validation across all benchmark items and records model-by-model comparisons."""
        data = self.load_benchmark_data()
        validator = ensemble or EnsembleValidator()

        logger.info(f"Starting benchmark evaluation on {len(data)} test pairs...")

        y_true: List[int] = []
        y_pred_ensemble: List[int] = []
        model_predictions: Dict[str, List[int]] = {name: [] for name in validator.models.keys()}
        model_latencies: Dict[str, List[float]] = {name: [] for name in validator.models.keys()}
        total_latencies: List[float] = []

        item_results = []

        for item in data:
            pair = QAPair(
                id=item.get("id"),
                question=item["question"],
                answer=item["answer"],
            )

            # Ground truth: 1 for Relevant, 0 for Irrelevant
            gt_label = 1 if item["ground_truth"].lower() == "relevant" else 0
            y_true.append(gt_label)

            res = validator.validate(pair)
            total_latencies.append(res.processing_time_ms)

            # Ensemble prediction
            pred_label = 1 if res.status == ValidationStatus.RELEVANT else 0
            y_pred_ensemble.append(pred_label)

            # Individual model scores
            for name, score_obj in res.model_scores.items():
                if name in model_predictions:
                    model_predictions[name].append(1 if score_obj.is_relevant else 0)
                    model_latencies[name].append(score_obj.latency_ms)

            item_results.append({
                "id": item.get("id"),
                "question": item["question"],
                "ground_truth": item["ground_truth"],
                "predicted_status": res.status.value,
                "confidence": res.confidence_score,
                "is_correct": (gt_label == pred_label),
                "reasoning": res.reasoning,
            })

        # Calculate metrics for ensemble
        ensemble_metrics = self.metrics_engine.calculate_classification_metrics(y_true, y_pred_ensemble)
        ensemble_metrics["avg_latency_ms"] = round(sum(total_latencies) / len(total_latencies), 2) if total_latencies else 0.0

        # Calculate metrics for individual sub-models
        model_comparisons = {}
        for name, preds in model_predictions.items():
            comp_metrics = self.metrics_engine.calculate_classification_metrics(y_true, preds)
            lats = model_latencies.get(name, [])
            comp_metrics["avg_latency_ms"] = round(sum(lats) / len(lats), 2) if lats else 0.0
            model_comparisons[name] = comp_metrics

        summary = {
            "total_benchmark_samples": len(data),
            "ensemble_performance": ensemble_metrics,
            "individual_model_performance": model_comparisons,
            "detailed_results": item_results,
        }

        return summary
