from __future__ import annotations

from fastapi.testclient import TestClient


def test_health_and_catalog(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    payload = health.json()
    assert payload["status"] == "ok"
    assert payload["database"] == "sqlite"
    assert payload["models_available"] == 0

    catalog = client.get("/api/v1/catalog")
    assert catalog.status_code == 200
    assert len(catalog.json()) == 8
    assert {item["id"] for item in catalog.json()} >= {
        "algorithms",
        "backend_api",
        "testing_debugging",
        "ml_modeling",
    }


def test_demo_to_diagnosis_end_to_end(client: TestClient) -> None:
    imported = client.post("/api/v1/repositories/demo/import?force=true")
    assert imported.status_code == 200, imported.text
    imported_payload = imported.json()
    assert imported_payload["full_name"] == "codetrace/demo-engineering"
    assert imported_payload["quality_report"]["accepted_events"] == 448
    assert imported_payload["quality_report"]["duplicates_removed"] == 0

    stats = client.get("/api/v1/stats").json()
    assert stats["events"] == 448
    assert stats["learners"] == 16
    assert set(stats["split_counts"]) == {"train", "validation", "test"}

    learners = client.get("/api/v1/learners")
    assert learners.status_code == 200
    learner_payload = learners.json()
    assert len(learner_payload) == 16
    actor = learner_payload[0]["actor"]

    training = client.post(
        "/api/v1/training/runs",
        json={
            "model_types": ["logistic"],
            "epochs": 3,
            "batch_size": 16,
            "learning_rate": 0.003,
            "seed": 42,
            "activate_best": True,
        },
    )
    assert training.status_code == 202, training.text
    run_id = training.json()["id"]
    run = client.get(f"/api/v1/training/runs/{run_id}")
    assert run.status_code == 200
    run_payload = run.json()
    assert run_payload["status"] == "completed", run_payload
    assert run_payload["progress"] == 1.0
    assert "logistic" in run_payload["metrics"]["models"]
    assert {"auc", "f1", "ece", "brier"} <= set(run_payload["metrics"]["models"]["logistic"])

    comparison = client.get("/api/v1/models/compare").json()
    assert comparison["best_model_id"]
    assert comparison["active_model_id"] == comparison["best_model_id"]
    assert comparison["models"][0]["model_type"] == "logistic"

    diagnosis = client.get(f"/api/v1/learners/{actor}/diagnosis")
    assert diagnosis.status_code == 200, diagnosis.text
    report = diagnosis.json()
    assert len(report["mastery"]) == 8
    assert report["stats"]["interactions"] > 0
    assert report["learning_curve"]
    assert set(report["evidence"]) == {item["skill_id"] for item in report["mastery"]}
    assert all(0 <= item["mastery"] <= 1 for item in report["mastery"])
    assert any(report["evidence"].values())

    evidence = client.get(
        f"/api/v1/learners/{actor}/evidence",
        params={"skill_id": report["mastery"][0]["skill_id"]},
    )
    assert evidence.status_code == 200
    assert set(evidence.json()["evidence"]) == {report["mastery"][0]["skill_id"]}

    incremental = client.post(
        "/api/v1/predictions/incremental",
        json={
            "actor": actor,
            "repository_full_name": "acme/incremental",
            "events": [
                {
                    "source": "pull_request",
                    "external_id": "incremental-1",
                    "actor": actor,
                    "event_type": "pull_request_merged",
                    "occurred_at": "2026-12-01T10:00:00Z",
                    "title": "feat: add FastAPI endpoint and tests",
                    "body": "Add API route and pytest coverage",
                    "files": ["src/api/routes.py", "tests/test_api.py"],
                    "language": "Python",
                    "additions": 64,
                    "deletions": 9,
                    "status": "merged",
                    "evidence_url": "https://github.com/acme/incremental/pull/1",
                }
            ],
        },
    )
    assert incremental.status_code == 200, incremental.text
    prediction = incremental.json()
    assert prediction["actor"] == actor
    assert len(prediction["mastery"]) == 8
    assert prediction["interactions_used"] > report["stats"]["interactions"]
    assert len(prediction["new_interactions"]) == 1
    assert prediction["new_interactions"][0]["skill_id"] in {
        "backend_api",
        "testing_debugging",
    }


def test_api_key_protects_write_endpoints(test_settings, database) -> None:
    from codetrace.api.app import create_app

    secured = test_settings.model_copy(update={"api_key": "secret-key"})
    app = create_app(settings=secured, database=database, bootstrap=False)
    with TestClient(app) as client:
        denied = client.post("/api/v1/repositories/demo/import?force=true")
        assert denied.status_code == 401
        accepted = client.post(
            "/api/v1/repositories/demo/import?force=true",
            headers={"X-API-Key": "secret-key"},
        )
        assert accepted.status_code == 200
