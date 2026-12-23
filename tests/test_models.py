from __future__ import annotations

import importlib.util
from datetime import UTC, datetime, timedelta

import pytest

from codetrace.catalog import SKILL_IDS
from codetrace.domain import Interaction
from codetrace.models.dataset import CONTEXT_FEATURE_NAMES, prepare_dataset


def make_interactions() -> list[Interaction]:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows: list[Interaction] = []
    for actor_index in range(4):
        for step in range(9):
            rows.append(
                Interaction(
                    id=f"i-{actor_index}-{step}",
                    event_id=f"e-{actor_index}-{step}",
                    repository_id="repo",
                    actor=f"user-{actor_index}",
                    skill_id=SKILL_IDS[(step + actor_index) % len(SKILL_IDS)],
                    occurred_at=start + timedelta(days=step),
                    correct=(step + actor_index) % 3 != 0,
                    difficulty=0.4 + (step % 4) * 0.1,
                    features={"changed_lines_log": 2.0 + step * 0.1, "has_tests": float(step % 2)},
                    evidence={"title": f"event {step}"},
                    split="train" if step < 6 else "validation" if step < 7 else "test",
                )
            )
    return rows


def test_dataset_features_only_use_prior_history() -> None:
    dataset = prepare_dataset(make_interactions(), max_sequence_length=20)
    assert dataset.x_train.shape[0] > 0
    assert dataset.x_validation.shape[0] > 0
    assert dataset.x_test.shape[0] > 0
    assert dataset.x_train.shape[1] == len(dataset.feature_names)
    assert len(dataset.sequences) == 4
    first_actor_rows = dataset.x_train[:6]
    prior_index = dataset.feature_names.index(CONTEXT_FEATURE_NAMES[0])
    rate_index = dataset.feature_names.index(CONTEXT_FEATURE_NAMES[1])
    assert first_actor_rows[0, prior_index] == 0.0
    assert first_actor_rows[0, rate_index] == 0.45
    assert first_actor_rows[1, prior_index] > first_actor_rows[0, prior_index]
    # The first training row of the second learner must not inherit another learner's history.
    assert dataset.x_train[6, prior_index] == 0.0
    assert dataset.x_train[6, rate_index] == 0.45


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="PyTorch is not installed")
def test_dkt_and_sakt_forward_shapes_and_no_target_leakage() -> None:
    import torch

    from codetrace.models.neural import DKTModel, SAKTModel

    torch.manual_seed(1)
    batch, length, num_skills = 2, 7, len(SKILL_IDS)
    question = torch.randint(0, num_skills, (batch, length))
    response = torch.randint(0, 2, (batch, length))
    dkt = DKTModel(num_skills=num_skills)
    dkt.eval()
    dkt_one_step = dkt.predict_one_step(question, response)
    assert dkt_one_step.shape == (batch, length - 1, num_skills)
    assert dkt.predict_mastery_logits(question, response).shape == (batch, num_skills)

    sakt = SAKTModel(num_skills=num_skills, embedding_dim=32, num_heads=4)
    sakt.eval()
    assert sakt.predict_one_step(question, response).shape == (batch, length - 1)
    skill_queries = torch.arange(num_skills).unsqueeze(0).repeat(batch, 1)
    assert sakt.predict_mastery_logits(question, response, skill_queries).shape == (
        batch,
        num_skills,
    )

    # Mutating the final outcome cannot change predictions for earlier targets.
    changed = response.clone()
    changed[:, -1] = 1 - changed[:, -1]
    original_logits = dkt.predict_one_step(question, response)
    changed_logits = dkt.predict_one_step(question, changed)
    assert torch.allclose(original_logits[:, :-1], changed_logits[:, :-1])
