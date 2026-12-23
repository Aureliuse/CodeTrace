from __future__ import annotations

import numpy as np

from codetrace.models.metrics import (
    ProbabilityCalibrator,
    compute_binary_metrics,
    expected_calibration_error,
    f1_score_np,
    roc_auc_score_np,
)


def test_auc_handles_perfect_reverse_and_ties() -> None:
    assert roc_auc_score_np([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert roc_auc_score_np([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert roc_auc_score_np([0, 1], [0.5, 0.5]) == 0.5


def test_f1_and_ece_on_known_predictions() -> None:
    assert f1_score_np([1, 1, 0, 0], [0.9, 0.6, 0.2, 0.1]) == 1.0
    assert expected_calibration_error([0, 0, 1, 1], [0.0, 0.0, 1.0, 1.0]) == 0.0
    metrics = compute_binary_metrics([0, 0, 1, 1], [0.05, 0.2, 0.8, 0.95])
    assert metrics["auc"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["ece"] < 0.2
    assert metrics["samples"] == 4


def test_platt_calibrator_reduces_overconfidence_on_validation() -> None:
    truth = np.array(([1] * 40 + [0] * 60) * 2)
    rng = np.random.default_rng(7)
    order = rng.permutation(len(truth))
    truth = truth[order]
    raw = np.where(truth == 1, 0.96, 0.04)
    calibrator = ProbabilityCalibrator().fit(truth, raw)
    calibrated = calibrator.transform(raw)
    assert calibrator.fitted is True
    assert expected_calibration_error(truth, calibrated) < expected_calibration_error(truth, raw)
    assert np.all((calibrated > 0) & (calibrated < 1))
