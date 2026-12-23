from __future__ import annotations

import importlib.util
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from codetrace.config import Settings, get_settings
from codetrace.domain import utc_now
from codetrace.models.dataset import prepare_dataset
from codetrace.models.trainer import TrainingConfig, train_and_save
from codetrace.schemas import TrainingRunRequest
from codetrace.storage.repository import DataRepository


def _package_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def estimate_model_score(metrics: dict[str, Any]) -> float:
    auc = float(metrics.get("auc", 0.5))
    ece = float(metrics.get("ece", 0.0))
    brier = float(metrics.get("brier", 0.25))
    f1 = float(metrics.get("f1", 0.0))
    return auc + 0.08 * f1 - 0.30 * ece - 0.08 * brier


class TrainingService:
    def __init__(self, repository: DataRepository, settings: Settings | None = None):
        self.repository = repository
        self.settings = settings or get_settings()

    def create_run(self, request: TrainingRunRequest) -> dict[str, Any]:
        run_id = "run_" + uuid.uuid4().hex[:16]
        config = request.model_dump()
        return self.repository.create_training_run(run_id, request.model_types, config)

    def execute(self, run_id: str) -> dict[str, Any]:
        run = self.repository.get_training_run(run_id)
        if run is None:
            raise KeyError(run_id)
        config = run["config"]
        model_types: list[str] = list(run["model_types"])
        self.repository.update_training_run(
            run_id,
            status="running",
            progress=0.01,
            started_at=utc_now(),
            error=None,
        )
        try:
            interactions = self.repository.get_interactions()
            if len(interactions) < 12:
                raise ValueError("At least 12 mapped interactions are required before training")
            dataset = prepare_dataset(
                interactions,
                max_sequence_length=max(
                    self.settings.max_sequence_length,
                    int(config.get("max_sequence_length", self.settings.max_sequence_length)),
                ),
                min_sequence_length=self.settings.min_sequence_length,
            )
            training_config = TrainingConfig(
                epochs=int(config.get("epochs") or self.settings.neural_epochs),
                batch_size=int(config.get("batch_size") or self.settings.neural_batch_size),
                learning_rate=float(
                    config.get("learning_rate") or self.settings.neural_learning_rate
                ),
                seed=int(config.get("seed") or self.settings.default_seed),
                max_sequence_length=self.settings.max_sequence_length,
                device=self.settings.device,
            )
            artifact_dir = Path(self.settings.artifact_dir)
            artifact_dir.mkdir(parents=True, exist_ok=True)
            model_metrics: dict[str, Any] = {}
            model_ids: dict[str, str] = {}
            total_models = len(model_types)

            for index, model_type in enumerate(model_types):
                base_progress = index / total_models
                span = 1 / total_models

                def callback(
                    value: float,
                    message: str,
                    base: float = base_progress,
                    width: float = span,
                ) -> None:
                    self.repository.update_training_run(
                        run_id,
                        progress=round(0.02 + 0.93 * (base + width * value), 4),
                        metrics={
                            "stage": message,
                            "completed_models": list(model_metrics.keys()),
                        },
                    )

                artifact = train_and_save(
                    model_type,
                    dataset,
                    training_config,
                    artifact_dir,
                    f"{run_id}-{model_type}",
                    callback,
                )
                model_id = "mdl_" + uuid.uuid4().hex[:16]
                version = datetime.now().strftime("%Y.%m.%d") + f"-{run_id[-4:]}"
                created = self.repository.create_model_version(
                    {
                        "id": model_id,
                        "name": f"CodeTrace {model_type.upper()}",
                        "version": version,
                        "model_type": model_type,
                        "metrics": artifact.metrics,
                        "config": {
                            **artifact.config,
                            "dataset": dataset.summary(),
                            "run_id": run_id,
                        },
                        "artifact_path": artifact.artifact_path,
                        "created_at": utc_now(),
                    },
                    activate=False,
                )
                model_metrics[model_type] = artifact.metrics
                model_ids[model_type] = created["id"]

            active_model_id: str | None = None
            if config.get("activate_best", True) and model_metrics:
                best_type = max(
                    model_metrics, key=lambda name: estimate_model_score(model_metrics[name])
                )
                active_model_id = model_ids[best_type]
                self.repository.activate_model(active_model_id)
            finished_metrics = {
                "dataset": dataset.summary(),
                "models": model_metrics,
                "model_ids": model_ids,
                "active_model_id": active_model_id,
            }
            return self.repository.update_training_run(
                run_id,
                status="completed",
                progress=1.0,
                metrics=finished_metrics,
                finished_at=utc_now(),
            )  # type: ignore[return-value]
        except Exception as exc:
            self.repository.update_training_run(
                run_id,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                finished_at=utc_now(),
            )
            raise

    def bootstrap_if_needed(self) -> None:
        if not self.settings.bootstrap_demo:
            return
        if not self.repository.list_repositories():
            from codetrace.services.importing import ImportService

            ImportService(self.repository, self.settings).import_demo(force=False)
        if self.repository.list_model_versions(limit=1):
            return
        available = ["logistic"]
        if _package_available("lightgbm"):
            available.append("lightgbm")
        if _package_available("torch"):
            available.extend(["dkt", "sakt"])
        request = TrainingRunRequest(
            model_types=available,  # type: ignore[arg-type]
            epochs=min(8, self.settings.neural_epochs),
            batch_size=self.settings.neural_batch_size,
            learning_rate=self.settings.neural_learning_rate,
            seed=self.settings.default_seed,
            activate_best=True,
        )
        run = self.create_run(request)
        self.execute(run["id"])
