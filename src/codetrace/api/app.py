from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware

from codetrace import __version__
from codetrace.catalog import knowledge_catalog
from codetrace.config import Settings, get_settings
from codetrace.pipeline.features import classify_module, extract_event_features
from codetrace.pipeline.github import GitHubError
from codetrace.schemas import (
    DiagnosisResponse,
    HealthResponse,
    IncrementalPredictRequest,
    IncrementalPredictResponse,
    LearnerSummary,
    ModelVersionOut,
    RepositoryImportRequest,
    TrainingRunOut,
    TrainingRunRequest,
)
from codetrace.services.diagnosis import DiagnosisService, ModelUnavailableError
from codetrace.services.importing import ImportService
from codetrace.services.training import TrainingService, estimate_model_score
from codetrace.storage.database import Database
from codetrace.storage.repository import DataRepository


def _database_name(url: str) -> str:
    if url.startswith("sqlite"):
        return "sqlite"
    if url.startswith("postgres"):
        return "postgresql"
    return url.split(":", 1)[0]


def _api_key_guard(settings: Settings):
    def guard(x_api_key: Annotated[str | None, Header()] = None) -> None:
        if settings.api_key and x_api_key != settings.api_key:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")

    return guard


def create_app(
    settings: Settings | None = None,
    database: Database | None = None,
    *,
    bootstrap: bool | None = None,
) -> FastAPI:
    app_settings = settings or get_settings()
    owned_database = database is None
    db = database or Database(app_settings)
    repository = DataRepository(db)
    import_service = ImportService(repository, app_settings)
    training_service = TrainingService(repository, app_settings)
    diagnosis_service = DiagnosisService(repository, app_settings)
    should_bootstrap = app_settings.bootstrap_demo if bootstrap is None else bootstrap
    api_key_guard = _api_key_guard(app_settings)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.database = db
        application.state.repository = repository
        application.state.import_service = import_service
        application.state.training_service = training_service
        application.state.diagnosis_service = diagnosis_service
        if should_bootstrap:
            training_service.bootstrap_if_needed()
        yield
        if owned_database:
            db.dispose()

    application = FastAPI(
        title="CodeTrace API",
        summary="Programming knowledge tracing from GitHub development behavior",
        description=(
            "Collect development behavior, map it to knowledge points, train DKT/SAKT and "
            "feature baselines, and generate evidence-backed learner diagnoses."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(GitHubError)
    async def github_error_handler(_: Request, exc: GitHubError) -> Any:
        from fastapi.responses import JSONResponse

        return JSONResponse(
            status_code=502, content={"detail": str(exc), "error": "github_upstream"}
        )

    @application.exception_handler(ModelUnavailableError)
    async def unavailable_handler(_: Request, exc: ModelUnavailableError) -> Any:
        from fastapi.responses import JSONResponse

        return JSONResponse(
            status_code=409, content={"detail": str(exc), "error": "model_unavailable"}
        )

    @application.get("/", include_in_schema=False)
    def root() -> dict[str, Any]:
        return {
            "name": "CodeTrace",
            "version": __version__,
            "docs": "/docs",
            "health": "/health",
            "api": "/api/v1",
        }

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        stats = repository.stats()
        db.ping()
        return HealthResponse(
            status="ok",
            version=__version__,
            database=_database_name(app_settings.database_url),
            demo_ready=bool(stats["repositories"]),
            models_available=int(stats["model_versions"]),
        )

    @application.get("/api/v1/catalog", tags=["catalog"])
    def catalog() -> list[dict[str, Any]]:
        return knowledge_catalog()

    @application.get("/api/v1/stats", tags=["system"])
    def stats() -> dict[str, Any]:
        return repository.stats()

    @application.get("/api/v1/repositories", tags=["repositories"])
    def list_repositories() -> list[dict[str, Any]]:
        return repository.list_repositories()

    @application.post(
        "/api/v1/repositories/demo/import",
        dependencies=[Depends(api_key_guard)],
        tags=["repositories"],
    )
    def import_demo(force: bool = Query(default=False)) -> dict[str, Any]:
        return import_service.import_demo(force=force)

    @application.post(
        "/api/v1/repositories/import",
        dependencies=[Depends(api_key_guard)],
        tags=["repositories"],
    )
    def import_github(request: RepositoryImportRequest) -> dict[str, Any]:
        return import_service.import_github(request)

    @application.get("/api/v1/events", tags=["repositories"])
    def list_events(
        repository_id: str | None = None,
        actor: str | None = None,
        limit: int = Query(default=100, ge=1, le=500),
    ) -> list[dict[str, Any]]:
        payloads = []
        for event in repository.get_events(
            repository_id=repository_id,
            actor=actor,
            limit=limit,
        ):
            payload = event.to_dict()
            payload["features"] = {
                **extract_event_features(event),
                "module": classify_module(event.files),
            }
            payloads.append(payload)
        return payloads

    @application.get("/api/v1/learners", response_model=list[LearnerSummary], tags=["diagnosis"])
    def list_learners() -> list[dict[str, Any]]:
        return repository.list_learners()

    @application.get(
        "/api/v1/learners/{actor}/diagnosis",
        response_model=DiagnosisResponse,
        tags=["diagnosis"],
    )
    def diagnose(
        actor: str,
        model_version_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        try:
            return diagnosis_service.diagnose_actor(actor, model_version_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Learner not found: {actor}") from exc

    @application.get("/api/v1/learners/{actor}/evidence", tags=["diagnosis"])
    def learner_evidence(
        actor: str,
        skill_id: str | None = Query(default=None),
        model_version_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        try:
            report = diagnosis_service.diagnose_actor(actor, model_version_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Learner not found: {actor}") from exc
        evidence = report["evidence"]
        if skill_id:
            if skill_id not in evidence:
                raise HTTPException(status_code=404, detail=f"Unknown skill: {skill_id}")
            evidence = {skill_id: evidence[skill_id]}
        return {
            "actor": actor,
            "model_id": report["model_id"],
            "evidence": evidence,
        }

    @application.post(
        "/api/v1/predictions/incremental",
        response_model=IncrementalPredictResponse,
        dependencies=[Depends(api_key_guard)],
        tags=["diagnosis"],
    )
    def incremental_prediction(request: IncrementalPredictRequest) -> dict[str, Any]:
        return diagnosis_service.predict_incremental(request)

    def _run_safely(run_id: str) -> None:
        try:
            training_service.execute(run_id)
        except Exception:
            # Status, metrics and error are persisted by TrainingService.
            return

    @application.post(
        "/api/v1/training/runs",
        response_model=TrainingRunOut,
        status_code=status.HTTP_202_ACCEPTED,
        dependencies=[Depends(api_key_guard)],
        tags=["training"],
    )
    def create_training_run(
        request: TrainingRunRequest, background_tasks: BackgroundTasks
    ) -> dict[str, Any]:
        run = training_service.create_run(request)
        background_tasks.add_task(_run_safely, run["id"])
        return run

    @application.get(
        "/api/v1/training/runs", response_model=list[TrainingRunOut], tags=["training"]
    )
    def list_training_runs(limit: int = Query(default=30, ge=1, le=200)) -> list[dict[str, Any]]:
        return repository.list_training_runs(limit=limit)

    @application.get(
        "/api/v1/training/runs/{run_id}", response_model=TrainingRunOut, tags=["training"]
    )
    def get_training_run(run_id: str) -> dict[str, Any]:
        run = repository.get_training_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Training run not found: {run_id}")
        return run

    @application.get("/api/v1/models", response_model=list[ModelVersionOut], tags=["models"])
    def list_models(limit: int = Query(default=100, ge=1, le=300)) -> list[dict[str, Any]]:
        return repository.list_model_versions(limit=limit)

    @application.post(
        "/api/v1/models/{model_id}/activate",
        response_model=ModelVersionOut,
        dependencies=[Depends(api_key_guard)],
        tags=["models"],
    )
    def activate_model(model_id: str) -> dict[str, Any]:
        model = repository.activate_model(model_id)
        if model is None:
            raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
        return model

    @application.get("/api/v1/models/compare", tags=["models"])
    def compare_models(limit: int = Query(default=40, ge=1, le=200)) -> dict[str, Any]:
        models = repository.list_model_versions(limit=limit)
        rows = []
        for model in models:
            metrics = model["metrics"]
            rows.append(
                {
                    "id": model["id"],
                    "name": model["name"],
                    "version": model["version"],
                    "model_type": model["model_type"],
                    "is_active": model["is_active"],
                    "created_at": model["created_at"],
                    "auc": metrics.get("auc"),
                    "f1": metrics.get("f1"),
                    "ece": metrics.get("ece"),
                    "brier": metrics.get("brier"),
                    "score": round(estimate_model_score(metrics), 6),
                }
            )
        rows.sort(key=lambda item: float(item["score"]), reverse=True)
        return {
            "models": rows,
            "best_model_id": rows[0]["id"] if rows else None,
            "active_model_id": next((row["id"] for row in rows if row["is_active"]), None),
        }

    return application


app = create_app()
