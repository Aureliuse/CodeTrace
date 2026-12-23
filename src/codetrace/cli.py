from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from codetrace.config import get_settings
from codetrace.schemas import RepositoryImportRequest, TrainingRunRequest
from codetrace.services.diagnosis import DiagnosisService
from codetrace.services.importing import ImportService
from codetrace.services.training import TrainingService
from codetrace.storage.database import get_database
from codetrace.storage.repository import DataRepository


def _services() -> tuple[ImportService, TrainingService, DiagnosisService]:
    settings = get_settings()
    repository = DataRepository(get_database(settings))
    return (
        ImportService(repository, settings),
        TrainingService(repository, settings),
        DiagnosisService(repository, settings),
    )


def _print(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "codetrace.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


def _demo(args: argparse.Namespace) -> int:
    importer, _, _ = _services()
    _print(importer.import_demo(force=args.force))
    return 0


def _import_github(args: argparse.Namespace) -> int:
    importer, _, _ = _services()
    result = importer.import_github(
        RepositoryImportRequest(
            full_name=args.repository,
            max_commits=args.commits,
            max_pull_requests=args.pulls,
            max_issues=args.issues,
            include_details=not args.skip_details,
        )
    )
    _print(result)
    return 0


def _train(args: argparse.Namespace) -> int:
    _, trainer, _ = _services()
    model_types = [item.strip() for item in args.models.split(",") if item.strip()]
    run = trainer.create_run(
        TrainingRunRequest(
            model_types=model_types,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
            activate_best=not args.no_activate,
        )
    )
    try:
        result = trainer.execute(run["id"])
        _print(result)
        return 0
    except Exception as exc:
        failed = trainer.repository.get_training_run(run["id"])
        _print(failed or {"error": str(exc)})
        return 1


def _diagnose(args: argparse.Namespace) -> int:
    _, _, diagnosis = _services()
    _print(diagnosis.diagnose_actor(args.actor, args.model))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="codetrace",
        description="CodeTrace programming knowledge tracing platform",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser("serve", help="Run the FastAPI service")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")
    serve.set_defaults(handler=_serve)

    demo = subparsers.add_parser("demo", help="Import deterministic demo data")
    demo.add_argument("--force", action="store_true")
    demo.set_defaults(handler=_demo)

    github = subparsers.add_parser("import-github", help="Import a public GitHub repository")
    github.add_argument("repository", help="owner/repository")
    github.add_argument("--commits", type=int, default=80)
    github.add_argument("--pulls", type=int, default=40)
    github.add_argument("--issues", type=int, default=40)
    github.add_argument("--skip-details", action="store_true")
    github.set_defaults(handler=_import_github)

    train = subparsers.add_parser("train", help="Train and evaluate knowledge tracing models")
    train.add_argument("--models", default="logistic,lightgbm,dkt,sakt")
    train.add_argument("--epochs", type=int, default=12)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--learning-rate", type=float, default=0.003)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--no-activate", action="store_true")
    train.set_defaults(handler=_train)

    diagnose = subparsers.add_parser("diagnose", help="Generate a learner diagnosis report")
    diagnose.add_argument("actor")
    diagnose.add_argument("--model")
    diagnose.set_defaults(handler=_diagnose)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    sys.exit(main())
