from __future__ import annotations

from datetime import UTC, datetime, timedelta

from codetrace.domain import BehaviorEvent, Interaction
from codetrace.pipeline.demo import ACTORS, generate_demo_events
from codetrace.pipeline.features import FEATURE_NAMES, extract_event_features
from codetrace.pipeline.mapping import infer_event_correctness, map_event_to_interactions
from codetrace.pipeline.processor import (
    apply_temporal_split,
    normalize_events,
    process_events,
)


def make_event(
    external_id: str,
    *,
    source: str = "pull_request",
    occurred_at: datetime | None = None,
    actor: str = "alice",
    title: str = "feat: expose FastAPI endpoint",
    body: str = "Add API validation and tests",
    files: list[str] | None = None,
    status: str = "merged",
    additions: int = 50,
    deletions: int = 10,
) -> BehaviorEvent:
    return BehaviorEvent(
        id="",
        repository_id="",
        repository_full_name="acme/demo",
        source=source,
        external_id=external_id,
        actor=actor,
        event_type=f"{source}_{status}",
        occurred_at=occurred_at or datetime(2026, 1, 1, 10, tzinfo=UTC),
        title=title,
        body=body,
        files=files if files is not None else ["src/api/routes.py", "tests/test_api.py"],
        language="Python",
        additions=additions,
        deletions=deletions,
        file_count=2,
        status=status,
        evidence_url=f"https://github.com/acme/demo/pull/{external_id}",
    )


def test_feature_extraction_is_fixed_length_and_scale_stable() -> None:
    event = make_event("1")
    features = extract_event_features(event)
    assert tuple(features) == FEATURE_NAMES
    assert features["test_file_ratio"] == 0.5
    assert features["has_tests"] == 1.0
    assert features["is_pull_request"] == 1.0
    assert features["changed_lines_log"] > 0
    assert -1 <= features["hour_sin"] <= 1


def test_normalize_deduplicates_and_fills_missing_fields() -> None:
    first = make_event("same", actor="", title="", additions=40, deletions=-5)
    duplicate = make_event("same")
    second = make_event("other", occurred_at=datetime(2026, 1, 2, 10, tzinfo=UTC))
    events, report = normalize_events([first, duplicate, second], "repo_test", "acme/demo")
    assert report.input_events == 3
    assert report.accepted_events == 2
    assert report.duplicates_removed == 1
    assert report.missing_actor == 1
    assert report.missing_title == 1
    assert report.negative_numbers_clamped == 1
    assert events[0].additions == 40
    assert events[0].deletions == 0
    assert events[0].actor == "unknown"
    assert events[0].id


def test_event_mapping_keeps_evidence_and_observable_label() -> None:
    event = make_event(
        "pr-7",
        title="feat: expose FastAPI endpoint",
        files=["src/api/routes.py", "tests/test_api.py"],
        status="merged",
    )
    interactions = map_event_to_interactions(event, "repo_test")
    skill_ids = {item.skill_id for item in interactions}
    assert "backend_api" in skill_ids
    assert len(interactions) == 1
    assert all(item.correct for item in interactions)
    assert all(item.evidence["label_reason"] == "pull_request_merged" for item in interactions)
    assert all(
        item.evidence["evidence_url"].startswith("https://github.com/acme/demo")
        for item in interactions
    )
    assert all(item.evidence["mapping_confidence"] > 0 for item in interactions)


def test_correctness_rules() -> None:
    assert infer_event_correctness(make_event("1", status="merged"))[0] is True
    assert infer_event_correctness(make_event("2", status="closed"))[0] is False
    issue_closed = make_event("3", source="issue", status="closed", files=[])
    issue_open = make_event("4", source="issue", status="open", files=[])
    revert = make_event(
        "5", source="commit", status="completed", title="Revert bad change", files=[]
    )
    assert infer_event_correctness(issue_closed) == (True, "issue_closed")
    assert infer_event_correctness(issue_open) == (False, "issue_still_open")
    assert infer_event_correctness(revert) == (False, "commit_reverted")


def test_temporal_split_is_monotonic_and_leak_free() -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    interactions = [
        Interaction(
            id=f"i{index}",
            event_id=f"e{index}",
            repository_id="repo",
            actor=f"u{index % 3}",
            skill_id="backend_api",
            occurred_at=start + timedelta(days=index),
            correct=index % 2 == 0,
            difficulty=0.5,
            features={},
            evidence={},
        )
        for index in range(30)
    ]
    split, boundaries = apply_temporal_split(interactions)
    by_split = {
        name: [item.occurred_at for item in split if item.split == name]
        for name in ("train", "validation", "test")
    }
    assert all(by_split.values())
    assert max(by_split["train"]) <= min(by_split["validation"])
    assert max(by_split["validation"]) <= min(by_split["test"])
    assert boundaries["train_end"] <= boundaries["validation_end"]
    assert len({item.id for item in split}) == 30


def test_demo_pipeline_is_reproducible_and_covers_all_splits() -> None:
    first = generate_demo_events(seed=42, events_per_actor=8)
    second = generate_demo_events(seed=42, events_per_actor=8)
    assert len(first) == len(ACTORS) * 8
    assert [item.external_id for item in first] == [item.external_id for item in second]
    result = process_events(first, "codetrace/demo-engineering")
    assert result.quality.duplicates_removed == 0
    assert result.quality.accepted_events == len(first)
    assert {item.split for item in result.interactions} == {"train", "validation", "test"}
    assert all(item.evidence["event_id"] for item in result.interactions)
    assert all(item.evidence["evidence_url"] for item in result.interactions)
