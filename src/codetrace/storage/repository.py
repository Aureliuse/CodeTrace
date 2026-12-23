from __future__ import annotations

from typing import Any

from sqlalchemy import case, delete, func, select, update

from codetrace.domain import BehaviorEvent, Interaction, ensure_utc, utc_now
from codetrace.pipeline.processor import PipelineResult
from codetrace.storage.database import (
    BehaviorEventRow,
    Database,
    InteractionRow,
    ModelVersionRow,
    RepositoryRow,
    TrainingRunRow,
)


def _as_dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


class DataRepository:
    def __init__(self, database: Database):
        self.db = database

    def save_pipeline(self, result: PipelineResult, metadata: dict[str, Any] | None = None) -> None:
        with self.db.session() as session:
            repository = session.get(RepositoryRow, result.repository_id)
            if repository is None:
                repository = RepositoryRow(
                    id=result.repository_id,
                    full_name=result.repository_full_name,
                    url=f"https://github.com/{result.repository_full_name}",
                    default_branch=str((metadata or {}).get("default_branch") or "main"),
                    language=str((metadata or {}).get("primary_language") or "unknown"),
                    imported_at=utc_now(),
                )
                session.add(repository)
            else:
                repository.imported_at = utc_now()
                repository.default_branch = str(
                    (metadata or {}).get("default_branch") or repository.default_branch
                )
                repository.language = str(
                    (metadata or {}).get("primary_language") or repository.language
                )
            repository.quality_report = result.quality.to_dict()
            repository.metadata_ = {
                **(metadata or {}),
                "split_boundaries": result.split_boundaries,
            }

            # Re-importing a repository replaces its events atomically, preserving idempotency.
            session.execute(
                delete(InteractionRow).where(InteractionRow.repository_id == result.repository_id)
            )
            session.execute(
                delete(BehaviorEventRow).where(
                    BehaviorEventRow.repository_id == result.repository_id
                )
            )

            from codetrace.pipeline.features import extract_event_features

            for event in result.events:
                session.add(
                    BehaviorEventRow(
                        id=event.id,
                        repository_id=result.repository_id,
                        source=event.source,
                        external_id=event.external_id,
                        actor=event.actor,
                        event_type=event.event_type,
                        occurred_at=ensure_utc(event.occurred_at),
                        title=event.title,
                        body=event.body,
                        files=event.files,
                        language=event.language,
                        additions=event.additions,
                        deletions=event.deletions,
                        file_count=event.file_count,
                        status=event.status,
                        evidence_url=event.evidence_url,
                        labels=event.labels,
                        features=extract_event_features(event),
                        raw=event.raw,
                    )
                )
            session.flush()
            for interaction in result.interactions:
                session.add(
                    InteractionRow(
                        id=interaction.id,
                        event_id=interaction.event_id,
                        repository_id=result.repository_id,
                        actor=interaction.actor,
                        skill_id=interaction.skill_id,
                        occurred_at=ensure_utc(interaction.occurred_at),
                        correct=interaction.correct,
                        difficulty=float(interaction.difficulty),
                        features=interaction.features,
                        evidence=interaction.evidence,
                        split=interaction.split,
                    )
                )

    def list_repositories(self) -> list[dict[str, Any]]:
        with self.db.session() as session:
            rows = session.scalars(
                select(RepositoryRow).order_by(RepositoryRow.imported_at.desc())
            ).all()
            return [
                {
                    "id": row.id,
                    "full_name": row.full_name,
                    "url": row.url,
                    "default_branch": row.default_branch,
                    "language": row.language,
                    "imported_at": ensure_utc(row.imported_at),
                    "quality_report": _as_dict(row.quality_report),
                    "metadata": _as_dict(row.metadata_),
                }
                for row in rows
            ]

    def get_repository_by_name(self, full_name: str) -> dict[str, Any] | None:
        with self.db.session() as session:
            row = session.scalar(select(RepositoryRow).where(RepositoryRow.full_name == full_name))
            if row is None:
                return None
            return {
                "id": row.id,
                "full_name": row.full_name,
                "url": row.url,
                "default_branch": row.default_branch,
                "language": row.language,
                "imported_at": ensure_utc(row.imported_at),
                "quality_report": _as_dict(row.quality_report),
                "metadata": _as_dict(row.metadata_),
            }

    def get_interactions(
        self,
        *,
        repository_id: str | None = None,
        actor: str | None = None,
        skill_id: str | None = None,
    ) -> list[Interaction]:
        statement = select(InteractionRow)
        if repository_id:
            statement = statement.where(InteractionRow.repository_id == repository_id)
        if actor:
            statement = statement.where(InteractionRow.actor == actor)
        if skill_id:
            statement = statement.where(InteractionRow.skill_id == skill_id)
        statement = statement.order_by(
            InteractionRow.occurred_at, InteractionRow.actor, InteractionRow.id
        )
        with self.db.session() as session:
            rows = session.scalars(statement).all()
            return [
                Interaction(
                    id=row.id,
                    event_id=row.event_id,
                    repository_id=row.repository_id,
                    actor=row.actor,
                    skill_id=row.skill_id,
                    occurred_at=ensure_utc(row.occurred_at),
                    correct=bool(row.correct),
                    difficulty=float(row.difficulty),
                    features={key: float(value) for key, value in _as_dict(row.features).items()},
                    evidence=_as_dict(row.evidence),
                    split=row.split,
                )
                for row in rows
            ]

    def get_events(
        self,
        *,
        repository_id: str | None = None,
        actor: str | None = None,
        limit: int = 200,
    ) -> list[BehaviorEvent]:
        statement = select(BehaviorEventRow)
        if repository_id:
            statement = statement.where(BehaviorEventRow.repository_id == repository_id)
        if actor:
            statement = statement.where(BehaviorEventRow.actor == actor)
        statement = statement.order_by(BehaviorEventRow.occurred_at.desc()).limit(limit)
        with self.db.session() as session:
            rows = session.scalars(statement).all()
            return [
                BehaviorEvent(
                    id=row.id,
                    repository_id=row.repository_id,
                    repository_full_name=self._repository_name(session, row.repository_id),
                    source=row.source,
                    external_id=row.external_id,
                    actor=row.actor,
                    event_type=row.event_type,
                    occurred_at=ensure_utc(row.occurred_at),
                    title=row.title,
                    body=row.body,
                    files=list(row.files or []),
                    language=row.language,
                    additions=int(row.additions or 0),
                    deletions=int(row.deletions or 0),
                    file_count=int(row.file_count or 0),
                    status=row.status,
                    evidence_url=row.evidence_url,
                    labels=list(row.labels or []),
                    raw=_as_dict(row.raw),
                )
                for row in rows
            ]

    @staticmethod
    def _repository_name(session: Any, repository_id: str) -> str:
        repository = session.get(RepositoryRow, repository_id)
        return repository.full_name if repository else repository_id

    def list_learners(self) -> list[dict[str, Any]]:
        with self.db.session() as session:
            rows = session.execute(
                select(
                    InteractionRow.actor,
                    func.count(InteractionRow.id),
                    func.avg(
                        case(
                            (InteractionRow.correct.is_(True), 1.0),
                            else_=0.0,
                        )
                    ),
                    func.min(InteractionRow.occurred_at),
                    func.max(InteractionRow.occurred_at),
                ).group_by(InteractionRow.actor)
            ).all()
            event_counts = dict(
                session.execute(
                    select(
                        BehaviorEventRow.actor,
                        func.count(func.distinct(BehaviorEventRow.external_id)),
                    ).group_by(BehaviorEventRow.actor)
                ).all()
            )
            repo_names = dict(
                session.execute(select(RepositoryRow.id, RepositoryRow.full_name)).all()
            )
            learner_repos: dict[str, set[str]] = {}
            for actor, repository_id in session.execute(
                select(InteractionRow.actor, InteractionRow.repository_id).distinct()
            ).all():
                learner_repos.setdefault(actor, set()).add(
                    repo_names.get(repository_id, repository_id)
                )

            learners: list[dict[str, Any]] = []
            for actor, interaction_count, success_rate, first_seen, last_seen in rows:
                learners.append(
                    {
                        "actor": actor,
                        "event_count": int(event_counts.get(actor, 0)),
                        "interaction_count": int(interaction_count or 0),
                        "success_rate": float(success_rate or 0.0),
                        "first_seen": ensure_utc(first_seen),
                        "last_seen": ensure_utc(last_seen),
                        "repositories": sorted(learner_repos.get(actor, set())),
                    }
                )
            return sorted(learners, key=lambda item: item["actor"])

    def stats(self) -> dict[str, Any]:
        with self.db.session() as session:
            repos = int(session.scalar(select(func.count(RepositoryRow.id))) or 0)
            events = int(session.scalar(select(func.count(BehaviorEventRow.id))) or 0)
            interactions = int(session.scalar(select(func.count(InteractionRow.id))) or 0)
            learners = int(
                session.scalar(select(func.count(func.distinct(InteractionRow.actor)))) or 0
            )
            models = int(session.scalar(select(func.count(ModelVersionRow.id))) or 0)
            runs = int(session.scalar(select(func.count(TrainingRunRow.id))) or 0)
            active = session.scalar(
                select(ModelVersionRow).where(ModelVersionRow.is_active.is_(True))
            )
            split_counts = dict(
                session.execute(
                    select(InteractionRow.split, func.count(InteractionRow.id)).group_by(
                        InteractionRow.split
                    )
                ).all()
            )
            source_counts = dict(
                session.execute(
                    select(BehaviorEventRow.source, func.count(BehaviorEventRow.id)).group_by(
                        BehaviorEventRow.source
                    )
                ).all()
            )
            return {
                "repositories": repos,
                "events": events,
                "interactions": interactions,
                "learners": learners,
                "model_versions": models,
                "training_runs": runs,
                "split_counts": {str(k): int(v) for k, v in split_counts.items()},
                "source_counts": {str(k): int(v) for k, v in source_counts.items()},
                "active_model": self._model_row_to_dict(active) if active else None,
            }

    def create_training_run(
        self,
        run_id: str,
        model_types: list[str],
        config: dict[str, Any],
    ) -> dict[str, Any]:
        row = TrainingRunRow(
            id=run_id,
            status="queued",
            progress=0.0,
            model_types=model_types,
            config=config,
            metrics={},
            error=None,
            created_at=utc_now(),
        )
        with self.db.session() as session:
            session.add(row)
        return self.get_training_run(run_id)  # type: ignore[return-value]

    def update_training_run(self, run_id: str, **values: Any) -> dict[str, Any] | None:
        allowed = {"status", "progress", "metrics", "error", "started_at", "finished_at"}
        clean = {key: value for key, value in values.items() if key in allowed}
        with self.db.session() as session:
            row = session.get(TrainingRunRow, run_id)
            if row is None:
                return None
            for key, value in clean.items():
                setattr(row, key, value)
        return self.get_training_run(run_id)

    def get_training_run(self, run_id: str) -> dict[str, Any] | None:
        with self.db.session() as session:
            row = session.get(TrainingRunRow, run_id)
            return self._run_row_to_dict(row) if row else None

    def list_training_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.db.session() as session:
            rows = session.scalars(
                select(TrainingRunRow).order_by(TrainingRunRow.created_at.desc()).limit(limit)
            ).all()
            return [self._run_row_to_dict(row) for row in rows]

    @staticmethod
    def _run_row_to_dict(row: TrainingRunRow) -> dict[str, Any]:
        return {
            "id": row.id,
            "status": row.status,
            "progress": float(row.progress or 0.0),
            "model_types": list(row.model_types or []),
            "config": _as_dict(row.config),
            "metrics": _as_dict(row.metrics),
            "error": row.error,
            "created_at": ensure_utc(row.created_at),
            "started_at": ensure_utc(row.started_at) if row.started_at else None,
            "finished_at": ensure_utc(row.finished_at) if row.finished_at else None,
        }

    def create_model_version(
        self, payload: dict[str, Any], activate: bool = False
    ) -> dict[str, Any]:
        with self.db.session() as session:
            if activate:
                session.execute(update(ModelVersionRow).values(is_active=False))
            row = ModelVersionRow(
                id=payload["id"],
                name=payload["name"],
                version=payload["version"],
                model_type=payload["model_type"],
                is_active=activate,
                metrics=payload.get("metrics", {}),
                config=payload.get("config", {}),
                artifact_path=payload["artifact_path"],
                created_at=ensure_utc(payload.get("created_at") or utc_now()),
            )
            session.add(row)
        return self.get_model_version(payload["id"])  # type: ignore[return-value]

    def activate_model(self, model_id: str) -> dict[str, Any] | None:
        with self.db.session() as session:
            row = session.get(ModelVersionRow, model_id)
            if row is None:
                return None
            session.execute(update(ModelVersionRow).values(is_active=False))
            row.is_active = True
        return self.get_model_version(model_id)

    def get_model_version(self, model_id: str) -> dict[str, Any] | None:
        with self.db.session() as session:
            row = session.get(ModelVersionRow, model_id)
            return self._model_row_to_dict(row) if row else None

    def get_active_model(self) -> dict[str, Any] | None:
        with self.db.session() as session:
            row = session.scalar(select(ModelVersionRow).where(ModelVersionRow.is_active.is_(True)))
            return self._model_row_to_dict(row) if row else None

    def list_model_versions(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.db.session() as session:
            rows = session.scalars(
                select(ModelVersionRow).order_by(ModelVersionRow.created_at.desc()).limit(limit)
            ).all()
            return [self._model_row_to_dict(row) for row in rows]

    @staticmethod
    def _model_row_to_dict(row: ModelVersionRow) -> dict[str, Any]:
        return {
            "id": row.id,
            "name": row.name,
            "version": row.version,
            "model_type": row.model_type,
            "is_active": bool(row.is_active),
            "metrics": _as_dict(row.metrics),
            "config": _as_dict(row.config),
            "artifact_path": row.artifact_path,
            "created_at": ensure_utc(row.created_at),
        }

    def get_event_counts_by_actor(self) -> dict[str, dict[str, int]]:
        result: dict[str, dict[str, int]] = {}
        with self.db.session() as session:
            for actor, source, count in session.execute(
                select(
                    BehaviorEventRow.actor, BehaviorEventRow.source, func.count(BehaviorEventRow.id)
                ).group_by(BehaviorEventRow.actor, BehaviorEventRow.source)
            ).all():
                result.setdefault(actor, {})[source] = int(count)
        return result
