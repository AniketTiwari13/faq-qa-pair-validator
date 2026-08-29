"""Evaluation metrics calculation for binary classification and QA relevance."""

from typing import Any, Dict, List
import numpy as np


class EvaluationMetrics:
    """Calculates comprehensive classification metrics for validation performance."""

    @staticmethod
    def calculate_classification_metrics(
        y_true: List[int],
        y_pred: List[int],
        y_scores: List[float] = None,
    ) -> Dict[str, Any]:
        """Calculates Accuracy, Precision, Recall, F1, and Confusion Matrix.

        Args:
            y_true: Ground truth binary labels (1=Relevant, 0=Irrelevant).
            y_pred: Predicted binary labels (1=Relevant, 0=Irrelevant).
            y_scores: Continuous confidence scores (optional).

        Returns:
            Dictionary containing computed evaluation metrics.
        """
        y_t = np.array(y_true, dtype=int)
        y_p = np.array(y_pred, dtype=int)

        tp = int(np.sum((y_t == 1) & (y_p == 1)))
        fp = int(np.sum((y_t == 0) & (y_p == 1)))
        tn = int(np.sum((y_t == 0) & (y_p == 0)))
        fn = int(np.sum((y_t == 1) & (y_p == 0)))

        total = len(y_t)
        accuracy = (tp + tn) / total if total > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        metrics: Dict[str, Any] = {
            "total_samples": total,
            "accuracy": round(float(accuracy), 4),
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1_score": round(float(f1), 4),
            "confusion_matrix": {
                "true_positives": tp,
                "false_positives": fp,
                "true_negatives": tn,
                "false_negatives": fn,
            },
        }

        return metrics
