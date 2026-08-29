"""Standalone script to execute benchmark test suite and print results."""

import json
from pathlib import Path
from faq_validator.evaluation.benchmark_runner import BenchmarkRunner


def main():
    print("=" * 70)
    print("FAQ QA Validation System - Benchmark Suite Execution")
    print("=" * 70)

    runner = BenchmarkRunner()
    summary = runner.run_benchmark()

    out_dir = Path("data/benchmark/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "latest_benchmark_report.json"

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    ens = summary["ensemble_performance"]
    print(f"\nSamples Evaluated : {summary['total_benchmark_samples']}")
    print(f"Ensemble Accuracy : {ens['accuracy'] * 100:.1f}%")
    print(f"Ensemble Precision: {ens['precision'] * 100:.1f}%")
    print(f"Ensemble Recall   : {ens['recall'] * 100:.1f}%")
    print(f"Ensemble F1-Score : {ens['f1_score'] * 100:.1f}%")
    print(f"Average Latency   : {ens['avg_latency_ms']} ms")
    print(f"\nDetailed report saved to: {out_file}")
    print("=" * 70)


if __name__ == "__main__":
    main()
