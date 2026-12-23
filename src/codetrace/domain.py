from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any


def utc_now() -> datetime:
    return datetime.now(UTC)


def ensure_utc(value: datetime | str | None) -> datetime:
    if value is None:
        return utc_now()
    parsed = (
        value
        if isinstance(value, datetime)
        else datetime.fromisoformat(value.replace("Z", "+00:00"))
    )
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


@dataclass
class BehaviorEvent:
    id: str
    repository_id: str
    repository_full_name: str
    source: str
    external_id: str
    actor: str
    event_type: str
    occurred_at: datetime
    title: str
    body: str = ""
    files: list[str] = field(default_factory=list)
    language: str = "unknown"
    additions: int = 0
    deletions: int = 0
    file_count: int = 0
    status: str = "completed"
    evidence_url: str = ""
    labels: list[str] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def changed_lines(self) -> int:
        return self.additions + self.deletions

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["occurred_at"] = self.occurred_at.isoformat()
        data["changed_lines"] = self.changed_lines
        return data


@dataclass
class Interaction:
    id: str
    event_id: str
    repository_id: str
    actor: str
    skill_id: str
    occurred_at: datetime
    correct: bool
    difficulty: float
    features: dict[str, float] = field(default_factory=dict)
    evidence: dict[str, Any] = field(default_factory=dict)
    split: str = "train"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "event_id": self.event_id,
            "repository_id": self.repository_id,
            "actor": self.actor,
            "skill_id": self.skill_id,
            "occurred_at": self.occurred_at.isoformat(),
            "correct": self.correct,
            "difficulty": self.difficulty,
            "features": self.features,
            "evidence": self.evidence,
            "split": self.split,
        }
