from __future__ import annotations

import copy
import math
import pickle
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from codetrace.catalog import SKILL_IDS
from codetrace.domain import Interaction, ensure_utc
from codetrace.models.dataset import (
    HistoryTracker,
    PreparedDataset,
    SequenceSample,
    candidate_tabular_row,
)
from codetrace.models.metrics import (
    ProbabilityCalibrator,
    binary_cross_entropy_np,
    compute_binary_metrics,
    roc_auc_score_np,
)

ProgressCallback = Callable[[float, str], None]
SPLIT_TO_ID = {"train": 0, "validation": 1, "test": 2}
SUPPORTED_MODELS = ("dkt", "sakt", "logistic", "lightgbm")


@dataclass
class TrainingConfig:
    epochs: int = 12
    batch_size: int = 32
    learning_rate: float = 0.003
    seed: int = 42
    max_sequence_length: int = 80
    device: str = "auto"
    embedding_dim: int = 32
    hidden_dim: int = 48
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.15

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrainingArtifact:
    model_type: str
    artifact_path: str
    metrics: dict[str, Any]
    config: dict[str, Any]


def _emit(callback: ProgressCallback | None, progress: float, message: str) -> None:
    if callback:
        callback(max(0.0, min(1.0, progress)), message)


def _require_evaluation_splits(dataset: PreparedDataset) -> None:
    if len(dataset.y_train) < 3:
        raise ValueError("Temporal training split has fewer than 3 interactions")
    if len(dataset.y_validation) < 2:
        raise ValueError(
            "Temporal validation split is empty or too small; refusing to leak test data"
        )
    if len(dataset.y_test) < 2:
        raise ValueError(
            "Temporal test split is empty or too small; import more history before training"
        )


def _fit_baseline(
    model_type: str,
    dataset: PreparedDataset,
    config: TrainingConfig,
) -> Any:
    if model_type == "logistic":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1500,
                class_weight="balanced",
                random_state=config.seed,
            ),
        )
    if model_type == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise RuntimeError("LightGBM is not installed; install lightgbm>=4.4") from exc
        return LGBMClassifier(
            n_estimators=min(350, max(80, config.epochs * 25)),
            learning_rate=0.04,
            num_leaves=15,
            max_depth=5,
            min_child_samples=8,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=config.seed,
            verbosity=-1,
        )
    raise ValueError(f"Unknown baseline model: {model_type}")


def _train_baseline(
    model_type: str,
    dataset: PreparedDataset,
    config: TrainingConfig,
    artifact_path: Path,
    progress: ProgressCallback | None,
) -> dict[str, Any]:
    _emit(progress, 0.10, f"fitting {model_type}")
    classifier = _fit_baseline(model_type, dataset, config)
    classifier.fit(dataset.x_train, dataset.y_train)

    validation_raw = np.asarray(
        classifier.predict_proba(dataset.x_validation)[:, 1], dtype=np.float64
    )
    test_raw = np.asarray(classifier.predict_proba(dataset.x_test)[:, 1], dtype=np.float64)
    _emit(progress, 0.72, "calibrating on validation split")
    calibrator = ProbabilityCalibrator().fit(dataset.y_validation, validation_raw)
    validation_calibrated = calibrator.transform(validation_raw)
    test_calibrated = calibrator.transform(test_raw)

    metrics = compute_binary_metrics(dataset.y_test, test_calibrated)
    metrics["validation_auc"] = round(
        roc_auc_score_np(dataset.y_validation, validation_calibrated), 6
    )
    metrics["validation_ece"] = round(
        compute_binary_metrics(dataset.y_validation, validation_calibrated)["ece"], 6
    )
    metrics["validation_raw_auc"] = round(roc_auc_score_np(dataset.y_validation, validation_raw), 6)
    metrics["calibration"] = calibrator.to_dict()
    metrics["decision_threshold"] = 0.5
    metrics["train_samples"] = int(len(dataset.y_train))
    metrics["validation_samples"] = int(len(dataset.y_validation))
    metrics["test_samples"] = int(len(dataset.y_test))

    artifact = {
        "format": "codetrace-baseline-v1",
        "model_type": model_type,
        "classifier": classifier,
        "calibrator": calibrator.to_dict(),
        "feature_names": list(dataset.feature_names),
        "skill_ids": list(SKILL_IDS),
        "config": config.to_dict(),
    }
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    with artifact_path.open("wb") as handle:
        pickle.dump(artifact, handle, protocol=pickle.HIGHEST_PROTOCOL)
    _emit(progress, 1.0, f"{model_type} complete")
    return metrics


def _pad_sequences(
    samples: list[SequenceSample],
    *,
    max_sequence_length: int,
) -> dict[str, np.ndarray]:
    batch_size = len(samples)
    max_length = max(len(sample.q) for sample in samples)
    if max_length > max_sequence_length:
        raise ValueError("Sequence exceeds configured maximum length")
    question = np.zeros((batch_size, max_length), dtype=np.int64)
    response = np.zeros((batch_size, max_length), dtype=np.int64)
    splits = np.zeros((batch_size, max_length), dtype=np.int64)
    valid = np.zeros((batch_size, max_length), dtype=bool)
    lengths = np.zeros((batch_size,), dtype=np.int64)
    for row, sample in enumerate(samples):
        length = len(sample.q)
        question[row, :length] = sample.q
        response[row, :length] = sample.r
        splits[row, :length] = [SPLIT_TO_ID.get(item, 0) for item in sample.splits]
        valid[row, :length] = True
        lengths[row] = length
    return {
        "q": question,
        "r": response,
        "split": splits,
        "valid": valid,
        "lengths": lengths,
    }


def _resolve_device(requested: str) -> str:
    import torch

    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return requested


def _neural_eval(
    model: Any,
    samples: list[SequenceSample],
    config: TrainingConfig,
    split_name: str,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    import torch

    model.eval()
    probabilities: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(samples), max(8, config.batch_size)):
            batch_samples = samples[start : start + max(8, config.batch_size)]
            padded = _pad_sequences(batch_samples, max_sequence_length=config.max_sequence_length)
            question = torch.as_tensor(padded["q"], device=device)
            response = torch.as_tensor(padded["r"], device=device)
            splits = torch.as_tensor(padded["split"], device=device)
            valid = torch.as_tensor(padded["valid"], device=device)
            if question.shape[1] < 2:
                continue
            logits = model.predict_one_step(question, response)
            target_question = question[:, 1:]
            if logits.ndim == 3:
                logits = logits.gather(-1, target_question.unsqueeze(-1)).squeeze(-1)
            target_mask = valid[:, 1:] & (splits[:, 1:] == SPLIT_TO_ID[split_name])
            if target_mask.any():
                probabilities.append(torch.sigmoid(logits)[target_mask].cpu().numpy())
                targets.append(response[:, 1:][target_mask].cpu().numpy())
    if not probabilities:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.int64)
    return np.concatenate(probabilities), np.concatenate(targets).astype(np.int64)


def _train_neural(
    model_type: str,
    dataset: PreparedDataset,
    config: TrainingConfig,
    artifact_path: Path,
    progress: ProgressCallback | None,
) -> dict[str, Any]:
    import torch
    from torch.nn import functional as F

    from codetrace.models.neural import build_neural_model

    if not dataset.sequences:
        raise ValueError("No learner sequences are available for neural training")
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    rng = np.random.default_rng(config.seed)
    device = _resolve_device(config.device)
    model = build_neural_model(
        model_type,
        len(SKILL_IDS),
        config.max_sequence_length,
        embedding_dim=config.embedding_dim,
        hidden_dim=config.hidden_dim,
        num_heads=config.num_heads,
        num_layers=config.num_layers,
        dropout=config.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    best_score = -math.inf
    best_state: dict[str, Any] | None = None
    best_epoch = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        order = rng.permutation(len(dataset.sequences))
        losses: list[float] = []
        for start in range(0, len(order), config.batch_size):
            batch_samples = [
                dataset.sequences[int(index)] for index in order[start : start + config.batch_size]
            ]
            padded = _pad_sequences(batch_samples, max_sequence_length=config.max_sequence_length)
            question = torch.as_tensor(padded["q"], device=device)
            response = torch.as_tensor(padded["r"], device=device)
            splits = torch.as_tensor(padded["split"], device=device)
            valid = torch.as_tensor(padded["valid"], device=device)
            if question.shape[1] < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            logits = model.predict_one_step(question, response)
            target_question = question[:, 1:]
            if logits.ndim == 3:
                logits = logits.gather(-1, target_question.unsqueeze(-1)).squeeze(-1)
            target = response[:, 1:].float()
            train_mask = valid[:, 1:] & (splits[:, 1:] == SPLIT_TO_ID["train"])
            if not train_mask.any():
                continue
            loss = F.binary_cross_entropy_with_logits(logits[train_mask], target[train_mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        val_probability, val_target = _neural_eval(
            model,
            dataset.sequences,
            config,
            "validation",
            device,
        )
        val_auc = roc_auc_score_np(val_target, val_probability)
        val_loss = binary_cross_entropy_np(val_target, val_probability)
        score = val_auc - 0.08 * val_loss
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": round(float(np.mean(losses)) if losses else 0.0, 6),
                "validation_auc": round(val_auc, 6),
                "validation_log_loss": round(val_loss, 6),
            }
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        _emit(
            progress,
            0.08 + 0.78 * epoch / max(1, config.epochs),
            f"{model_type} epoch {epoch}/{config.epochs} val_auc={val_auc:.3f}",
        )

    if best_state is None:
        raise RuntimeError("Neural training did not produce a checkpoint")
    model.load_state_dict(best_state)
    validation_raw, validation_target = _neural_eval(
        model,
        dataset.sequences,
        config,
        "validation",
        device,
    )
    test_raw, test_target = _neural_eval(
        model,
        dataset.sequences,
        config,
        "test",
        device,
    )
    if len(test_raw) == 0 or len(validation_raw) == 0:
        raise ValueError("Neural evaluation split is empty")
    _emit(progress, 0.90, "calibrating neural predictions")
    calibrator = ProbabilityCalibrator().fit(validation_target, validation_raw)
    validation_calibrated = calibrator.transform(validation_raw)
    test_calibrated = calibrator.transform(test_raw)
    metrics = compute_binary_metrics(test_target, test_calibrated)
    validation_metrics = compute_binary_metrics(validation_target, validation_calibrated)
    metrics.update(
        {
            "validation_auc": round(float(validation_metrics["auc"]), 6),
            "validation_ece": round(float(validation_metrics["ece"]), 6),
            "validation_raw_auc": round(roc_auc_score_np(validation_target, validation_raw), 6),
            "calibration": calibrator.to_dict(),
            "decision_threshold": 0.5,
            "best_epoch": best_epoch,
            "epochs": config.epochs,
            "train_samples": int(sum(sample.splits.count("train") for sample in dataset.sequences)),
            "validation_samples": int(len(validation_target)),
            "test_samples": int(len(test_target)),
            "history": history,
        }
    )
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "codetrace-neural-v1",
        "model_type": model_type,
        "state_dict": best_state,
        "model_config": model.config(),
        "calibrator": calibrator.to_dict(),
        "skill_ids": list(SKILL_IDS),
        "training_config": config.to_dict(),
        "best_epoch": best_epoch,
    }
    torch.save(payload, artifact_path)
    _emit(progress, 1.0, f"{model_type} complete")
    return metrics


def train_and_save(
    model_type: str,
    dataset: PreparedDataset,
    config: TrainingConfig,
    artifact_dir: Path,
    artifact_stem: str,
    progress: ProgressCallback | None = None,
) -> TrainingArtifact:
    if model_type not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model type: {model_type}")
    _require_evaluation_splits(dataset)
    if model_type in {"dkt", "sakt"} and len(dataset.sequences) < 2:
        raise ValueError("Neural models require at least two learner sequences")

    suffix = ".pkl" if model_type in {"logistic", "lightgbm"} else ".pt"
    artifact_path = Path(artifact_dir) / f"{artifact_stem}{suffix}"
    _emit(progress, 0.02, f"preparing {model_type}")
    if model_type in {"dkt", "sakt"}:
        metrics = _train_neural(model_type, dataset, config, artifact_path, progress)
    else:
        metrics = _train_baseline(model_type, dataset, config, artifact_path, progress)
    return TrainingArtifact(
        model_type=model_type,
        artifact_path=str(artifact_path),
        metrics=metrics,
        config=config.to_dict(),
    )


def _load_torch_artifact(path: Path) -> dict[str, Any]:
    import torch

    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError("Invalid neural artifact")
    return payload


def predict_mastery_from_artifact(
    artifact_path: str | Path,
    model_type: str,
    interactions: list[Interaction],
    *,
    max_sequence_length: int = 80,
    device: str = "auto",
) -> dict[str, float]:
    """Predict next-event success probability for every catalog skill."""
    path = Path(artifact_path)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    ordered = sorted(interactions, key=lambda item: (ensure_utc(item.occurred_at), item.id))
    if not ordered:
        return {skill_id: 0.45 for skill_id in SKILL_IDS}

    if model_type in {"logistic", "lightgbm"}:
        with path.open("rb") as handle:
            artifact = pickle.load(handle)
        classifier = artifact["classifier"]
        calibrator = ProbabilityCalibrator.from_dict(artifact.get("calibrator"))
        tracker = HistoryTracker()
        latest_timestamp = ensure_utc(ordered[0].occurred_at)
        template_by_skill: dict[str, dict[str, float]] = {}
        latest_template: dict[str, float] = {}
        recent_difficulties: list[float] = []
        for item in ordered:
            tracker.observe(item.skill_id, item.correct, item.occurred_at)
            latest_timestamp = ensure_utc(item.occurred_at)
            template_by_skill[item.skill_id] = item.features
            latest_template = item.features
            recent_difficulties.append(item.difficulty)
        default_difficulty = (
            float(np.mean(recent_difficulties[-10:])) if recent_difficulties else 0.5
        )
        candidate_timestamp = latest_timestamp
        rows = [
            candidate_tabular_row(
                skill_id,
                candidate_timestamp,
                default_difficulty,
                tracker,
                template_by_skill.get(skill_id, latest_template),
            )
            for skill_id in SKILL_IDS
        ]
        raw = np.asarray(
            classifier.predict_proba(np.asarray(rows, dtype=np.float64))[:, 1], dtype=np.float64
        )
        calibrated = calibrator.transform(raw)
        return {skill_id: float(calibrated[idx]) for idx, skill_id in enumerate(SKILL_IDS)}

    import torch

    from codetrace.models.neural import build_neural_model

    payload = _load_torch_artifact(path)
    model_config = payload["model_config"]
    model = build_neural_model(
        model_type,
        **model_config,
    )
    model.load_state_dict(payload["state_dict"])
    resolved_device = _resolve_device(device)
    model.to(resolved_device)
    model.eval()
    calibrator = ProbabilityCalibrator.from_dict(payload.get("calibrator"))
    window = ordered[-max_sequence_length:]
    question = torch.tensor(
        [[int(SKILL_IDS.index(item.skill_id)) for item in window]],
        dtype=torch.long,
        device=resolved_device,
    )
    response = torch.tensor(
        [[int(item.correct) for item in window]],
        dtype=torch.long,
        device=resolved_device,
    )
    with torch.no_grad():
        if model_type == "dkt":
            logits = model.predict_mastery_logits(question, response).squeeze(0)
        else:
            skill_queries = torch.arange(len(SKILL_IDS), device=resolved_device).unsqueeze(0)
            logits = model.predict_mastery_logits(question, response, skill_queries).squeeze(0)
        raw = torch.sigmoid(logits).cpu().numpy()
    calibrated = calibrator.transform(raw)
    return {skill_id: float(calibrated[idx]) for idx, skill_id in enumerate(SKILL_IDS)}
