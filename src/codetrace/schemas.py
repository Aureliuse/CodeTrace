from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ApiModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class HealthResponse(ApiModel):
    status: str
    version: str
    database: str
    demo_ready: bool
    models_available: int


class RepositoryImportRequest(ApiModel):
    full_name: str = Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
    max_commits: int = Field(default=80, ge=1, le=500)
    max_pull_requests: int = Field(default=40, ge=0, le=200)
    max_issues: int = Field(default=40, ge=0, le=200)
    include_details: bool = True

    @field_validator("full_name")
    @classmethod
    def strip_name(cls, value: str) -> str:
        return value.strip()


class EventIn(ApiModel):
    source: Literal["commit", "pull_request", "issue", "manual"]
    external_id: str
    actor: str = "unknown"
    event_type: str = "commit"
    occurred_at: datetime
    title: str = ""
    body: str = ""
    files: list[str] = Field(default_factory=list)
    language: str = "unknown"
    additions: int = Field(default=0, ge=0)
    deletions: int = Field(default=0, ge=0)
    status: str = "completed"
    evidence_url: str = ""
    labels: list[str] = Field(default_factory=list)


class IncrementalPredictRequest(ApiModel):
    actor: str = Field(min_length=1, max_length=120)
    repository_full_name: str = "incremental/manual"
    events: list[EventIn] = Field(min_length=1, max_length=200)
    model_version_id: str | None = None


class TrainingRunRequest(ApiModel):
    model_types: list[Literal["dkt", "sakt", "logistic", "lightgbm"]] = Field(
        default_factory=lambda: ["logistic", "lightgbm", "dkt", "sakt"],
        min_length=1,
    )
    epochs: int = Field(default=12, ge=1, le=200)
    batch_size: int = Field(default=32, ge=2, le=2048)
    learning_rate: float = Field(default=0.003, gt=0, le=1)
    seed: int = 42
    activate_best: bool = True


class TrainingRunOut(ApiModel):
    id: str
    status: str
    progress: float
    model_types: list[str]
    metrics: dict[str, Any]
    error: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


class ModelVersionOut(ApiModel):
    id: str
    name: str
    version: str
    model_type: str
    is_active: bool
    metrics: dict[str, Any]
    config: dict[str, Any]
    artifact_path: str
    created_at: datetime


class IncrementalEvent(ApiModel):
    skill_id: str
    correct: bool
    occurred_at: str
    title: str = ""
    evidence_url: str = ""


class IncrementalPredictResponse(ApiModel):
    actor: str
    model_version_id: str
    model_type: str
    generated_at: str
    mastery: list[dict[str, Any]]
    weak_skills: list[dict[str, Any]]
    overall_mastery: float
    interactions_used: int
    new_interactions: list[IncrementalEvent]


class LearnerSummary(ApiModel):
    actor: str
    event_count: int
    interaction_count: int
    success_rate: float
    first_seen: datetime
    last_seen: datetime
    repositories: list[str]


class DiagnosisResponse(ApiModel):
    actor: str
    model_id: str | None
    model_type: str
    generated_at: str
    overall_mastery: float
    mastery: list[dict[str, Any]]
    weak_items: list[dict[str, Any]]
    learning_curve: list[dict[str, Any]]
    evidence: dict[str, list[dict[str, Any]]]
    stats: dict[str, Any]
