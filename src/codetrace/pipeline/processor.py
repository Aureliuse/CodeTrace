from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from codetrace.domain import BehaviorEvent, Interaction, ensure_utc
from codetrace.pipeline.features import extract_event_features, module_distribution
from codetrace.pipeline.mapping import map_event_to_interactions

RATIO_PRESETS = {"train": 0.70, "validation": 0.15, "test": 0.15}


@dataclass
class QualityReport:
    input_events: int = 0
    accepted_events: int = 0
    duplicates_removed: int = 0
    missing_actor: int = 0
    missing_title: int = 0
    missing_timestamp: int = 0
    negative_numbers_clamped: int = 0
    generated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    module_distribution: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_events": self.input_events,
            "accepted_events": self.accepted_events,
            "duplicates_removed": self.duplicates_removed,
            "missing_actor": self.missing_actor,
            "missing_title": self.missing_title,
            "missing_timestamp": self.missing_timestamp,
            "negative_numbers_clamped": self.negative_numbers_clamped,
            "generated_at": self.generated_at,
            "module_distribution": self.module_distribution,
        }


@dataclass
class PipelineResult:
    repository_id: str
    repository_full_name: str
    events: list[BehaviorEvent]
    interactions: list[Interaction]
    quality: QualityReport
    split_boundaries: dict[str, str] = field(default_factory=dict)


def repository_id_for(full_name: str) -> str:
    return "repo_" + hashlib.sha1(full_name.lower().encode("utf-8")).hexdigest()[:16]


def event_id_for(event: BehaviorEvent) -> str:
    raw = f"{event.repository_full_name.lower()}:{event.source}:{event.external_id}"
    return "evt_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


def normalize_events(
    events: list[BehaviorEvent],
    repository_id: str,
    repository_full_name: str,
) -> tuple[list[BehaviorEvent], QualityReport]:
    report = QualityReport(input_events=len(events))
    seen: set[tuple[str, str, str]] = set()
    normalized: list[BehaviorEvent] = []
    for event in events:
        event.repository_full_name = repository_full_name
        if not event.external_id:
            payload = f"{event.source}:{event.title}:{event.occurred_at.isoformat()}".encode()
            event.external_id = hashlib.sha1(payload).hexdigest()
        dedupe_key = (event.repository_full_name.lower(), event.source, event.external_id)
        if dedupe_key in seen:
            report.duplicates_removed += 1
            continue
        seen.add(dedupe_key)

        event.id = event_id_for(event)
        event.repository_id = repository_id
        if not event.actor or event.actor.lower() in {"none", "null"}:
            event.actor = "unknown"
            report.missing_actor += 1
        if not event.title.strip():
            event.title = f"({event.source} {event.external_id[:8]})"
            report.missing_title += 1
        try:
            event.occurred_at = ensure_utc(event.occurred_at)
        except (TypeError, ValueError):
            event.occurred_at = datetime.now(UTC)
            report.missing_timestamp += 1
        if event.additions < 0 or event.deletions < 0 or event.file_count < 0:
            report.negative_numbers_clamped += 1
        event.additions = max(0, int(event.additions or 0))
        event.deletions = max(0, int(event.deletions or 0))
        event.file_count = max(0, int(event.file_count or len(event.files)))
        event.language = (event.language or "unknown").strip() or "unknown"
        event.files = [str(path).replace("\\", "/") for path in (event.files or [])]
        normalized.append(event)

    normalized.sort(key=lambda item: (ensure_utc(item.occurred_at), item.source, item.external_id))
    report.accepted_events = len(normalized)
    report.module_distribution = module_distribution(normalized)
    return normalized, report


def _quantile_timestamp(timestamps: list[datetime], ratio: float) -> datetime:
    ordered = sorted(timestamps)
    if not ordered:
        return datetime.now(UTC)
    idx = min(len(ordered) - 1, max(0, int(round(ratio * (len(ordered) - 1)))))
    return ordered[idx]


def apply_temporal_split(
    interactions: list[Interaction],
    ratios: dict[str, float] | None = None,
) -> tuple[list[Interaction], dict[str, str]]:
    """Assign train/validation/test by global chronological boundaries.

    Boundaries are computed from timestamps only, never from outcomes. Every
    interaction in a later split occurs at or after the prior split boundary.
    """
    ratios = ratios or RATIO_PRESETS
    if not interactions:
        return [], {}
    timestamps = [ensure_utc(item.occurred_at) for item in interactions]
    train_ratio = ratios.get("train", 0.70)
    val_ratio = ratios.get("validation", 0.15)
    train_end = _quantile_timestamp(timestamps, train_ratio)
    val_end = _quantile_timestamp(timestamps, train_ratio + val_ratio)
    for item in interactions:
        occurred = ensure_utc(item.occurred_at)
        if occurred <= train_end:
            item.split = "train"
        elif occurred <= val_end:
            item.split = "validation"
        else:
            item.split = "test"
    interactions.sort(
        key=lambda item: (ensure_utc(item.occurred_at), item.actor, item.event_id, item.skill_id)
    )
    return interactions, {
        "train_end": train_end.isoformat(),
        "validation_end": val_end.isoformat(),
    }


def process_events(
    events: list[BehaviorEvent],
    repository_full_name: str,
    ratios: dict[str, float] | None = None,
) -> PipelineResult:
    repo_id = repository_id_for(repository_full_name)
    normalized, report = normalize_events(events, repo_id, repository_full_name)
    interactions: list[Interaction] = []
    for event in normalized:
        extract_event_features(event)  # validate feature extraction early
        interactions.extend(map_event_to_interactions(event, repo_id))
    interactions, boundaries = apply_temporal_split(interactions, ratios)
    return PipelineResult(
        repository_id=repo_id,
        repository_full_name=repository_full_name,
        events=normalized,
        interactions=interactions,
        quality=report,
        split_boundaries=boundaries,
    )
