from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass

from codetrace.catalog import KNOWLEDGE_POINTS, KnowledgePoint
from codetrace.domain import BehaviorEvent, Interaction
from codetrace.pipeline.features import classify_module, extract_event_features


@dataclass(frozen=True)
class SkillMatch:
    skill_id: str
    score: float
    matched_terms: tuple[str, ...]


def _contains_cjk(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def _term_hit(term: str, haystack: str) -> bool:
    lowered = term.lower()
    if _contains_cjk(lowered):
        return lowered in haystack
    return bool(re.search(rf"(?<![a-z0-9_]){re.escape(lowered)}(?![a-z0-9_])", haystack))


def _skill_scores(event: BehaviorEvent) -> list[SkillMatch]:
    path_text = " ".join(event.files).lower()
    body_text = f"{event.title} {event.body} {' '.join(event.labels)}".lower()
    matches: list[SkillMatch] = []
    for point in KNOWLEDGE_POINTS:
        score = 0.0
        terms: list[str] = []
        for keyword in point.path_keywords:
            if _term_hit(keyword, path_text):
                score += 2.0
                terms.append(keyword)
        for keyword in point.text_keywords:
            if _term_hit(keyword, body_text):
                score += 1.1
                terms.append(keyword)
        if point.id == "engineering_workflow":
            if event.source == "pull_request":
                score += 0.9
            elif event.source == "issue":
                score += 0.7
            if event.files and any(path.lower().startswith(".github/") for path in event.files):
                score += 2.2
                terms.append("github-workflow")
        if point.id == "testing_debugging" and any(
            re.search(r"(^|/)(tests?|__tests__)(/|$)|(_test|\.test|\.spec)\.", path, re.I)
            for path in event.files
        ):
            score += 2.7
            terms.append("test-path")
        if point.id == "python_fundamentals" and event.language.lower() == "python":
            score += 0.35
            terms.append("python")
        if score > 0:
            matches.append(
                SkillMatch(
                    skill_id=point.id,
                    score=score,
                    matched_terms=tuple(dict.fromkeys(terms)),
                )
            )
    return sorted(matches, key=lambda item: (-item.score, item.skill_id))


def infer_event_correctness(event: BehaviorEvent) -> tuple[bool, str]:
    """Map observable GitHub status to a learning observation.

    The rule intentionally uses only information available on the event itself and
    keeps the reason in evidence so downstream users can audit the label.
    """
    status = event.status.lower()
    event_type = event.event_type.lower()
    if event.source == "pull_request":
        if status == "merged":
            return True, "pull_request_merged"
        if status == "closed":
            return False, "pull_request_closed_unmerged"
        return False, "pull_request_still_open"
    if event.source == "issue":
        if status == "closed":
            return True, "issue_closed"
        return False, "issue_still_open"
    if event.source == "commit":
        display = f"{event.title} {event.body}".lower()
        if (
            status == "reverted"
            or event_type == "commit_revert"
            or display.startswith(("revert ", "rollback "))
            or "revert:" in display[:24]
        ):
            return False, "commit_reverted"
        if event_type in {"commit_fix", "commit_test", "commit_feature"}:
            return True, f"{event_type}_completed"
        return True, "commit_completed"
    if status in {"failed", "reverted", "closed_unmerged", "open"}:
        return False, f"manual_{status}"
    return True, "manual_completed"


def estimate_difficulty(event: BehaviorEvent, features: dict[str, float]) -> float:
    changed = math.expm1(features.get("changed_lines_log", 0.0))
    files = math.expm1(features.get("file_count_log", 0.0))
    score = 0.22 + 0.055 * math.log1p(changed) + 0.07 * math.log1p(files)
    score += 0.10 * float(event.source == "pull_request")
    score += 0.08 * bool(
        re.search(r"\b(algorithm|model|auth|migration|refactor)\b", event.title, re.I)
    )
    return round(min(0.95, max(0.20, score)), 3)


def stable_interaction_id(event: BehaviorEvent, skill_id: str) -> str:
    raw = f"{event.repository_full_name}:{event.source}:{event.external_id}:{skill_id}"
    return "int_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


def map_event_to_interactions(
    event: BehaviorEvent,
    repository_id: str,
    max_skills: int = 1,
) -> list[Interaction]:
    features = extract_event_features(event)
    matches = _skill_scores(event)
    if not matches:
        fallback = (
            "engineering_workflow"
            if event.source in {"pull_request", "issue"}
            else "python_fundamentals"
        )
        matches = [SkillMatch(skill_id=fallback, score=0.25, matched_terms=("fallback",))]

    primary_score = matches[0].score
    selected = [
        match
        for idx, match in enumerate(matches)
        if idx == 0 or (idx < max_skills and match.score >= max(2.0, primary_score * 0.72))
    ]
    correct, label_reason = infer_event_correctness(event)
    difficulty = estimate_difficulty(event, features)
    module = classify_module(event.files)
    interactions: list[Interaction] = []
    for match in selected:
        mapping_confidence = min(1.0, 0.35 + match.score / 6.0)
        evidence = {
            "event_id": event.id,
            "source": event.source,
            "external_id": event.external_id,
            "title": event.title,
            "actor": event.actor,
            "repository": event.repository_full_name,
            "occurred_at": event.occurred_at.isoformat(),
            "files": event.files[:8],
            "module": module,
            "status": event.status,
            "correct": correct,
            "label_reason": label_reason,
            "evidence_url": event.evidence_url,
            "matched_terms": list(match.matched_terms),
            "mapping_confidence": round(mapping_confidence, 3),
        }
        interactions.append(
            Interaction(
                id=stable_interaction_id(event, match.skill_id),
                event_id=event.id,
                repository_id=repository_id,
                actor=event.actor,
                skill_id=match.skill_id,
                occurred_at=event.occurred_at,
                correct=correct,
                difficulty=difficulty,
                features=features,
                evidence=evidence,
            )
        )
    return interactions


def knowledge_point_for(skill_id: str) -> KnowledgePoint:
    for point in KNOWLEDGE_POINTS:
        if point.id == skill_id:
            return point
    raise KeyError(skill_id)
