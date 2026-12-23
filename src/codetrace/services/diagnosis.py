from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from codetrace.catalog import KNOWLEDGE_BY_ID, SKILL_IDS, knowledge_catalog
from codetrace.config import Settings, get_settings
from codetrace.domain import BehaviorEvent, Interaction, ensure_utc, utc_now
from codetrace.models.trainer import predict_mastery_from_artifact
from codetrace.pipeline.processor import process_events
from codetrace.schemas import IncrementalPredictRequest
from codetrace.storage.repository import DataRepository


class ModelUnavailableError(RuntimeError):
    pass


class DiagnosisService:
    def __init__(self, repository: DataRepository, settings: Settings | None = None):
        self.repository = repository
        self.settings = settings or get_settings()

    def _resolve_model(self, model_version_id: str | None) -> dict[str, Any]:
        model = (
            self.repository.get_model_version(model_version_id)
            if model_version_id
            else self.repository.get_active_model()
        )
        if model is None:
            raise ModelUnavailableError("No trained model is available; run a training task first")
        return model

    def _predict(self, model: dict[str, Any], interactions: list[Interaction]) -> dict[str, float]:
        return predict_mastery_from_artifact(
            model["artifact_path"],
            model["model_type"],
            interactions,
            max_sequence_length=self.settings.max_sequence_length,
            device=self.settings.device,
        )

    def predict_incremental(self, request: IncrementalPredictRequest) -> dict[str, Any]:
        model = self._resolve_model(request.model_version_id)
        events: list[BehaviorEvent] = []
        for index, raw in enumerate(request.events):
            external_id = (
                raw.external_id
                or hashlib.sha1(
                    f"{raw.source}:{raw.title}:{raw.occurred_at}:{index}".encode()
                ).hexdigest()
            )
            events.append(
                BehaviorEvent(
                    id="",
                    repository_id="",
                    repository_full_name=request.repository_full_name,
                    source=raw.source,
                    external_id=external_id,
                    actor=request.actor,
                    event_type=raw.event_type,
                    occurred_at=ensure_utc(raw.occurred_at),
                    title=raw.title,
                    body=raw.body,
                    files=list(raw.files),
                    language=raw.language,
                    additions=max(0, raw.additions),
                    deletions=max(0, raw.deletions),
                    file_count=len(raw.files),
                    status=raw.status,
                    evidence_url=raw.evidence_url,
                    labels=list(raw.labels),
                    raw={"incremental": True},
                )
            )
        processed = process_events(events, request.repository_full_name)
        new_interactions = processed.interactions
        existing = self.repository.get_interactions(actor=request.actor)
        combined = sorted(
            [*existing, *new_interactions],
            key=lambda item: (ensure_utc(item.occurred_at), item.id),
        )
        predicted = self._predict(model, combined)
        mastery = self._build_mastery(predicted, combined)
        weak = [item for item in mastery if item["mastery"] < self.settings.mastery_threshold]
        weak.sort(key=lambda item: item["mastery"])
        new_payload = [
            {
                "skill_id": item.skill_id,
                "correct": item.correct,
                "occurred_at": ensure_utc(item.occurred_at).isoformat(),
                "title": str(item.evidence.get("title") or ""),
                "evidence_url": str(item.evidence.get("evidence_url") or ""),
            }
            for item in new_interactions
        ]
        return {
            "actor": request.actor,
            "model_version_id": model["id"],
            "model_type": model["model_type"],
            "generated_at": utc_now().isoformat(),
            "mastery": mastery,
            "weak_skills": weak,
            "overall_mastery": round(float(np.mean([item["mastery"] for item in mastery])), 4),
            "interactions_used": len(combined),
            "new_interactions": new_payload,
        }

    def diagnose_actor(self, actor: str, model_version_id: str | None = None) -> dict[str, Any]:
        interactions = self.repository.get_interactions(actor=actor)
        if not interactions:
            raise KeyError(actor)
        model = self._resolve_model(model_version_id)
        predicted = self._predict(model, interactions)
        mastery = self._build_mastery(predicted, interactions)
        weak_items = [
            {
                **item,
                "severity": "high" if item["mastery"] < 0.45 else "medium",
                "evidence_count": item["attempts"],
            }
            for item in mastery
            if item["mastery"] < self.settings.mastery_threshold
        ]
        weak_items.sort(key=lambda item: item["mastery"])
        evidence = self._evidence_by_skill(interactions)
        stats = self._actor_stats(actor, interactions)
        return {
            "actor": actor,
            "model_id": model["id"],
            "model_type": model["model_type"],
            "generated_at": utc_now().isoformat(),
            "overall_mastery": round(float(np.mean([item["mastery"] for item in mastery])), 4),
            "mastery": mastery,
            "weak_items": weak_items,
            "learning_curve": self._learning_curve(interactions),
            "evidence": evidence,
            "stats": stats,
        }

    @staticmethod
    def _build_mastery(
        predicted: dict[str, float],
        interactions: list[Interaction],
    ) -> list[dict[str, Any]]:
        by_skill: dict[str, list[Interaction]] = {}
        for item in interactions:
            by_skill.setdefault(item.skill_id, []).append(item)
        result: list[dict[str, Any]] = []
        for skill_id in SKILL_IDS:
            point = KNOWLEDGE_BY_ID[skill_id]
            attempts = by_skill.get(skill_id, [])
            ordered = sorted(attempts, key=lambda item: ensure_utc(item.occurred_at))
            model_score = float(predicted.get(skill_id, 0.45))
            if ordered:
                empirical = (sum(int(item.correct) for item in ordered) + 1.0) / (
                    len(ordered) + 2.0
                )
                empirical_weight = min(0.22, len(ordered) * 0.025)
                mastery = (1 - empirical_weight) * model_score + empirical_weight * empirical
                if len(ordered) >= 4:
                    recent = ordered[-3:]
                    previous = ordered[:-3]
                    recent_rate = sum(int(item.correct) for item in recent) / len(recent)
                    previous_rate = sum(int(item.correct) for item in previous) / len(previous)
                    trend = round(recent_rate - previous_rate, 3)
                else:
                    trend = 0.0
                last_observed = ensure_utc(ordered[-1].occurred_at).isoformat()
            else:
                mastery = model_score
                trend = 0.0
                last_observed = None
            result.append(
                {
                    "skill_id": skill_id,
                    "name": point.name,
                    "name_zh": point.name_zh,
                    "category": point.category,
                    "color": point.color,
                    "description": point.description,
                    "recommendation": point.recommendation,
                    "mastery": round(float(np.clip(mastery, 0.0, 1.0)), 4),
                    "model_score": round(float(np.clip(model_score, 0.0, 1.0)), 4),
                    "attempts": len(ordered),
                    "success_rate": round(
                        sum(int(item.correct) for item in ordered) / len(ordered), 3
                    )
                    if ordered
                    else None,
                    "trend": trend,
                    "last_observed": last_observed,
                }
            )
        return result

    @staticmethod
    def _evidence_by_skill(interactions: list[Interaction]) -> dict[str, list[dict[str, Any]]]:
        grouped: dict[str, list[Interaction]] = {skill_id: [] for skill_id in SKILL_IDS}
        for interaction in interactions:
            grouped.setdefault(interaction.skill_id, []).append(interaction)
        output: dict[str, list[dict[str, Any]]] = {}
        for skill_id, items in grouped.items():
            ordered = sorted(items, key=lambda item: ensure_utc(item.occurred_at), reverse=True)[:5]
            output[skill_id] = [
                {
                    "interaction_id": item.id,
                    "event_id": item.event_id,
                    "occurred_at": ensure_utc(item.occurred_at).isoformat(),
                    "correct": item.correct,
                    "title": str(item.evidence.get("title") or ""),
                    "source": str(item.evidence.get("source") or ""),
                    "status": str(item.evidence.get("status") or ""),
                    "module": str(item.evidence.get("module") or "unknown"),
                    "files": list(item.evidence.get("files") or []),
                    "evidence_url": str(item.evidence.get("evidence_url") or ""),
                    "matched_terms": list(item.evidence.get("matched_terms") or []),
                    "mapping_confidence": float(item.evidence.get("mapping_confidence") or 0.0),
                    "label_reason": str(item.evidence.get("label_reason") or ""),
                    "difficulty": item.difficulty,
                }
                for item in ordered
            ]
        return output

    @staticmethod
    def _learning_curve(interactions: list[Interaction]) -> list[dict[str, Any]]:
        ordered = sorted(interactions, key=lambda item: (ensure_utc(item.occurred_at), item.id))
        window: list[int] = []
        ema = 0.45
        points: list[dict[str, Any]] = []
        for index, item in enumerate(ordered, start=1):
            window.append(int(item.correct))
            if len(window) > 12:
                window.pop(0)
            ema = 0.72 * ema + 0.28 * int(item.correct)
            trend_window = window[-6:]
            points.append(
                {
                    "step": index,
                    "occurred_at": ensure_utc(item.occurred_at).isoformat(),
                    "skill_id": item.skill_id,
                    "skill_name": KNOWLEDGE_BY_ID[item.skill_id].name_zh,
                    "correct": item.correct,
                    "rolling_success": round(float(np.mean(window)), 4),
                    "short_term_success": round(float(np.mean(trend_window)), 4),
                    "mastery_ema": round(float(ema), 4),
                }
            )
        if len(points) > 120:
            stride = max(1, len(points) // 100)
            sampled = points[::stride]
            if sampled[-1]["step"] != points[-1]["step"]:
                sampled.append(points[-1])
            return sampled
        return points

    def _actor_stats(self, actor: str, interactions: list[Interaction]) -> dict[str, Any]:
        event_counts = self.repository.get_event_counts_by_actor().get(actor, {})
        successes = sum(int(item.correct) for item in interactions)
        return {
            "interactions": len(interactions),
            "events": sum(event_counts.values()),
            "source_counts": event_counts,
            "success_rate": round(successes / len(interactions), 4) if interactions else 0.0,
            "skills_practiced": len({item.skill_id for item in interactions}),
            "skills_total": len(SKILL_IDS),
            "first_seen": ensure_utc(min(item.occurred_at for item in interactions)).isoformat(),
            "last_seen": ensure_utc(max(item.occurred_at for item in interactions)).isoformat(),
            "knowledge_catalog": knowledge_catalog(),
        }
