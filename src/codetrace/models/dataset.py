from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from codetrace.catalog import SKILL_IDS, SKILL_TO_INDEX
from codetrace.domain import Interaction, ensure_utc
from codetrace.pipeline.features import FEATURE_NAMES

CONTEXT_FEATURE_NAMES: tuple[str, ...] = (
    "prior_attempts_log",
    "prior_success_rate",
    "skill_attempts_log",
    "skill_success_rate",
    "skill_mastery_ema",
    "days_since_last_log",
    "days_since_skill_log",
    "difficulty",
)
SKILL_ONE_HOT_NAMES: tuple[str, ...] = tuple(f"skill_{skill_id}" for skill_id in SKILL_IDS)
TABULAR_FEATURE_NAMES: tuple[str, ...] = (
    *FEATURE_NAMES,
    *CONTEXT_FEATURE_NAMES,
    *SKILL_ONE_HOT_NAMES,
)


class HistoryTracker:
    """Causal per-learner history used by tabular features and diagnosis."""

    def __init__(self) -> None:
        self.total_attempts = 0
        self.total_correct = 0
        self.skill_attempts: Counter[str] = Counter()
        self.skill_correct: Counter[str] = Counter()
        self.skill_ema: dict[str, float] = {}
        self.last_seen: datetime | None = None
        self.last_skill_seen: dict[str, datetime] = {}

    def context(self, skill_id: str, occurred_at: datetime, difficulty: float) -> dict[str, float]:
        timestamp = ensure_utc(occurred_at)
        prior_success = self.total_correct / self.total_attempts if self.total_attempts else 0.45
        skill_attempts = self.skill_attempts[skill_id]
        skill_success = (
            self.skill_correct[skill_id] / skill_attempts if skill_attempts else prior_success
        )
        ema = self.skill_ema.get(skill_id, prior_success)
        days_since_last = (
            (timestamp - self.last_seen).total_seconds() / 86400 if self.last_seen else 0.0
        )
        last_skill = self.last_skill_seen.get(skill_id)
        days_since_skill = (timestamp - last_skill).total_seconds() / 86400 if last_skill else 0.0
        return {
            "prior_attempts_log": math.log1p(self.total_attempts),
            "prior_success_rate": max(0.0, min(1.0, prior_success)),
            "skill_attempts_log": math.log1p(skill_attempts),
            "skill_success_rate": max(0.0, min(1.0, skill_success)),
            "skill_mastery_ema": max(0.0, min(1.0, ema)),
            "days_since_last_log": math.log1p(max(0.0, days_since_last)),
            "days_since_skill_log": math.log1p(max(0.0, days_since_skill)),
            "difficulty": float(difficulty),
        }

    def observe(self, skill_id: str, correct: bool, occurred_at: datetime) -> None:
        timestamp = ensure_utc(occurred_at)
        prior_success = self.total_correct / self.total_attempts if self.total_attempts else 0.45
        current_ema = self.skill_ema.get(skill_id, prior_success)
        self.skill_ema[skill_id] = 0.68 * current_ema + 0.32 * float(correct)
        self.total_attempts += 1
        self.total_correct += int(correct)
        self.skill_attempts[skill_id] += 1
        self.skill_correct[skill_id] += int(correct)
        self.last_seen = timestamp
        self.last_skill_seen[skill_id] = timestamp


def tabular_feature_row(
    interaction: Interaction,
    context: dict[str, float],
) -> list[float]:
    values = [float(interaction.features.get(name, 0.0)) for name in FEATURE_NAMES]
    values.extend(float(context.get(name, 0.0)) for name in CONTEXT_FEATURE_NAMES)
    one_hot = [0.0] * len(SKILL_IDS)
    one_hot[SKILL_TO_INDEX[interaction.skill_id]] = 1.0
    values.extend(one_hot)
    return values


def candidate_tabular_row(
    skill_id: str,
    occurred_at: datetime,
    difficulty: float,
    tracker: HistoryTracker,
    template_features: dict[str, float] | None = None,
) -> list[float]:
    context = tracker.context(skill_id, occurred_at, difficulty)
    template = template_features or {}
    dummy = Interaction(
        id="candidate",
        event_id="candidate",
        repository_id="candidate",
        actor="candidate",
        skill_id=skill_id,
        occurred_at=occurred_at,
        correct=False,
        difficulty=difficulty,
        features={name: float(template.get(name, 0.0)) for name in FEATURE_NAMES},
    )
    return tabular_feature_row(dummy, context)


@dataclass
class SequenceSample:
    actor: str
    q: list[int]
    r: list[int]
    splits: list[str]
    skills: list[str]
    occurred_at: list[datetime]
    event_ids: list[str]


@dataclass
class PreparedDataset:
    sequences: list[SequenceSample]
    feature_names: tuple[str, ...]
    x_train: np.ndarray
    y_train: np.ndarray
    x_validation: np.ndarray
    y_validation: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    split_counts: dict[str, int]

    def summary(self) -> dict[str, object]:
        return {
            "sequences": len(self.sequences),
            "train": len(self.y_train),
            "validation": len(self.y_validation),
            "test": len(self.y_test),
            "feature_count": len(self.feature_names),
            "split_counts": self.split_counts,
        }


def _chunk_sample(sequence: list[Interaction], max_sequence_length: int) -> list[list[Interaction]]:
    if len(sequence) <= max_sequence_length:
        return [sequence]
    chunks = [
        sequence[start : start + max_sequence_length]
        for start in range(0, len(sequence), max_sequence_length)
    ]
    if len(chunks) > 1 and len(chunks[-1]) < 3:
        chunks[-2] = [*chunks[-2], *chunks[-1]]
        chunks.pop()
    return chunks


def prepare_dataset(
    interactions: list[Interaction],
    max_sequence_length: int = 80,
    min_sequence_length: int = 3,
) -> PreparedDataset:
    ordered = sorted(
        interactions,
        key=lambda item: (ensure_utc(item.occurred_at), item.actor, item.event_id, item.skill_id),
    )
    grouped: dict[str, list[Interaction]] = {}
    for item in ordered:
        grouped.setdefault(item.actor, []).append(item)

    rows: list[list[float]] = []
    labels: list[int] = []
    row_splits: list[str] = []
    sequences: list[SequenceSample] = []

    for actor in sorted(grouped):
        tracker = HistoryTracker()
        actor_history = sorted(
            grouped[actor], key=lambda item: (ensure_utc(item.occurred_at), item.id)
        )
        for interaction in actor_history:
            context = tracker.context(
                interaction.skill_id,
                interaction.occurred_at,
                interaction.difficulty,
            )
            rows.append(tabular_feature_row(interaction, context))
            labels.append(int(interaction.correct))
            row_splits.append(interaction.split)
            tracker.observe(interaction.skill_id, interaction.correct, interaction.occurred_at)

        for chunk in _chunk_sample(actor_history, max_sequence_length):
            if len(chunk) < min_sequence_length:
                continue
            sequences.append(
                SequenceSample(
                    actor=actor,
                    q=[SKILL_TO_INDEX[item.skill_id] for item in chunk],
                    r=[int(item.correct) for item in chunk],
                    splits=[item.split for item in chunk],
                    skills=[item.skill_id for item in chunk],
                    occurred_at=[ensure_utc(item.occurred_at) for item in chunk],
                    event_ids=[item.id for item in chunk],
                )
            )

    matrix = np.asarray(rows, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    splits = np.asarray(row_splits, dtype=object)
    empty = np.empty((0, len(TABULAR_FEATURE_NAMES)), dtype=np.float64)
    empty_y = np.empty((0,), dtype=np.int64)

    def select(split: str) -> tuple[np.ndarray, np.ndarray]:
        mask = splits == split
        if not mask.any():
            return empty, empty_y
        return matrix[mask], y[mask]

    x_train, y_train = select("train")
    x_validation, y_validation = select("validation")
    x_test, y_test = select("test")
    counts = {
        str(name): int(count)
        for name, count in zip(*np.unique(splits, return_counts=True), strict=False)
    }
    return PreparedDataset(
        sequences=sequences,
        feature_names=TABULAR_FEATURE_NAMES,
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        x_test=x_test,
        y_test=y_test,
        split_counts=counts,
    )
