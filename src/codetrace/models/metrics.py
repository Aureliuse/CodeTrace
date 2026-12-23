from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


def _as_arrays(y_true: Any, y_prob: Any) -> tuple[np.ndarray, np.ndarray]:
    truth = np.asarray(y_true, dtype=np.float64).reshape(-1)
    probability = np.clip(np.asarray(y_prob, dtype=np.float64).reshape(-1), 0.0, 1.0)
    if truth.shape != probability.shape:
        raise ValueError("y_true and y_prob must have the same shape")
    if truth.size == 0:
        raise ValueError("metrics require at least one sample")
    return truth, probability


def roc_auc_score_np(y_true: Any, y_prob: Any) -> float:
    """Binary ROC AUC with tie-aware average ranks (no sklearn dependency)."""
    truth, probability = _as_arrays(y_true, y_prob)
    positive = truth == 1
    negatives = truth == 0
    pos_count = int(positive.sum())
    neg_count = int(negatives.sum())
    if pos_count == 0 or neg_count == 0:
        return 0.5

    order = np.argsort(probability, kind="mergesort")
    sorted_scores = probability[order]
    ranks = np.empty(len(probability), dtype=np.float64)
    i = 0
    while i < len(sorted_scores):
        j = i + 1
        while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        average_rank = (i + 1 + j) / 2.0
        ranks[order[i:j]] = average_rank
        i = j
    positive_rank_sum = ranks[positive].sum()
    return float((positive_rank_sum - pos_count * (pos_count + 1) / 2.0) / (pos_count * neg_count))


def f1_score_np(y_true: Any, y_prob: Any, threshold: float = 0.5) -> float:
    truth, probability = _as_arrays(y_true, y_prob)
    predicted = probability >= threshold
    actual = truth >= 0.5
    true_positive = int(np.logical_and(predicted, actual).sum())
    false_positive = int(np.logical_and(predicted, ~actual).sum())
    false_negative = int(np.logical_and(~predicted, actual).sum())
    denominator = 2 * true_positive + false_positive + false_negative
    return float(2 * true_positive / denominator) if denominator else 0.0


def expected_calibration_error(y_true: Any, y_prob: Any, n_bins: int = 10) -> float:
    truth, probability = _as_arrays(y_true, y_prob)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    error = 0.0
    total = len(truth)
    for index in range(n_bins):
        lower, upper = bin_edges[index], bin_edges[index + 1]
        if index == n_bins - 1:
            selected = (probability >= lower) & (probability <= upper)
        else:
            selected = (probability >= lower) & (probability < upper)
        count = int(selected.sum())
        if count:
            confidence = float(probability[selected].mean())
            accuracy = float(truth[selected].mean())
            error += count / total * abs(confidence - accuracy)
    return float(error)


def binary_cross_entropy_np(y_true: Any, y_prob: Any) -> float:
    truth, probability = _as_arrays(y_true, y_prob)
    probability = np.clip(probability, 1e-7, 1 - 1e-7)
    return float(-np.mean(truth * np.log(probability) + (1 - truth) * np.log(1 - probability)))


def compute_binary_metrics(y_true: Any, y_prob: Any, threshold: float = 0.5) -> dict[str, float]:
    truth, probability = _as_arrays(y_true, y_prob)
    predicted = probability >= threshold
    actual = truth >= 0.5
    true_positive = int(np.logical_and(predicted, actual).sum())
    true_negative = int(np.logical_and(~predicted, ~actual).sum())
    false_positive = int(np.logical_and(predicted, ~actual).sum())
    false_negative = int(np.logical_and(~predicted, actual).sum())
    accuracy = (true_positive + true_negative) / len(truth)
    precision = (
        true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    )
    return {
        "auc": round(roc_auc_score_np(truth, probability), 6),
        "f1": round(f1_score_np(truth, probability, threshold), 6),
        "accuracy": round(float(accuracy), 6),
        "precision": round(float(precision), 6),
        "recall": round(float(recall), 6),
        "ece": round(expected_calibration_error(truth, probability), 6),
        "brier": round(float(np.mean((probability - truth) ** 2)), 6),
        "log_loss": round(binary_cross_entropy_np(truth, probability), 6),
        "samples": int(len(truth)),
    }


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-min(value, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(value, -60.0))
    return z / (1.0 + z)


def _logit(probability: float) -> float:
    clipped = min(1 - 1e-6, max(1e-6, probability))
    return math.log(clipped / (1 - clipped))


@dataclass
class ProbabilityCalibrator:
    """One-dimensional Platt scaling fit on a validation split."""

    slope: float = 1.0
    intercept: float = 0.0
    fitted: bool = False

    def fit(self, y_true: Any, y_prob: Any) -> ProbabilityCalibrator:
        truth, probability = _as_arrays(y_true, y_prob)
        if len(truth) < 8 or len(np.unique(truth)) < 2:
            self.slope, self.intercept, self.fitted = 1.0, 0.0, False
            return self
        logits = np.log(
            np.clip(probability, 1e-6, 1 - 1e-6) / (1 - np.clip(probability, 1e-6, 1 - 1e-6))
        )
        slope, intercept = 1.0, 0.0
        for _ in range(400):
            linear = np.clip(slope * logits + intercept, -30.0, 30.0)
            pred = 1.0 / (1.0 + np.exp(-linear))
            residual = pred - truth
            grad_slope = float(np.mean(residual * logits) + 1e-4 * slope)
            grad_intercept = float(np.mean(residual))
            hess_slope = float(np.mean(pred * (1 - pred) * logits * logits) + 1e-4)
            hess_cross = float(np.mean(pred * (1 - pred) * logits))
            hess_intercept = float(np.mean(pred * (1 - pred)))
            determinant = hess_slope * hess_intercept - hess_cross * hess_cross
            if abs(determinant) < 1e-10:
                break
            step_slope = (hess_intercept * grad_slope - hess_cross * grad_intercept) / determinant
            step_intercept = (-hess_cross * grad_slope + hess_slope * grad_intercept) / determinant
            slope -= step_slope
            intercept -= step_intercept
            if max(abs(step_slope), abs(step_intercept)) < 1e-6:
                break
        if math.isfinite(slope) and math.isfinite(intercept):
            self.slope = float(np.clip(slope, 0.05, 10.0))
            self.intercept = float(np.clip(intercept, -5.0, 5.0))
            self.fitted = True
        return self

    def transform_one(self, probability: float) -> float:
        if not self.fitted:
            return min(1.0, max(0.0, float(probability)))
        return _sigmoid(self.slope * _logit(probability) + self.intercept)

    def transform(self, y_prob: Any) -> np.ndarray:
        probability = np.clip(np.asarray(y_prob, dtype=np.float64).reshape(-1), 1e-6, 1 - 1e-6)
        if not self.fitted:
            return probability
        logits = np.log(probability / (1 - probability))
        calibrated = 1.0 / (
            1.0 + np.exp(-np.clip(self.slope * logits + self.intercept, -30.0, 30.0))
        )
        return calibrated

    def to_dict(self) -> dict[str, Any]:
        return {"slope": self.slope, "intercept": self.intercept, "fitted": self.fitted}

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> ProbabilityCalibrator:
        payload = payload or {}
        return cls(
            slope=float(payload.get("slope", 1.0)),
            intercept=float(payload.get("intercept", 0.0)),
            fitted=bool(payload.get("fitted", False)),
        )
