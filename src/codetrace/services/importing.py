from __future__ import annotations

from typing import Any

from codetrace.config import Settings, get_settings
from codetrace.pipeline.demo import REPO_NAME, generate_demo_events
from codetrace.pipeline.github import GitHubClient, GitHubError
from codetrace.pipeline.processor import process_events
from codetrace.schemas import RepositoryImportRequest
from codetrace.storage.repository import DataRepository


class ImportService:
    def __init__(
        self,
        repository: DataRepository,
        settings: Settings | None = None,
        github_client: GitHubClient | None = None,
    ):
        self.repository = repository
        self.settings = settings or get_settings()
        self.github_client = github_client

    def import_demo(self, force: bool = False) -> dict[str, Any]:
        existing = self.repository.get_repository_by_name(REPO_NAME)
        if existing and not force:
            return self._summary(existing)
        events = generate_demo_events(seed=self.settings.default_seed)
        result = process_events(events, REPO_NAME)
        self.repository.save_pipeline(
            result,
            metadata={
                "default_branch": "main",
                "primary_language": "Python",
                "source": "offline-demo",
                "description": "Deterministic synthetic engineering behavior for local demos",
            },
        )
        repository = self.repository.get_repository_by_name(REPO_NAME)
        if repository is None:
            raise RuntimeError("Demo repository was not persisted")
        return self._summary(repository)

    def import_github(self, request: RepositoryImportRequest) -> dict[str, Any]:
        client = self.github_client or GitHubClient(self.settings)
        owns_client = self.github_client is None
        try:
            metadata, events = client.fetch_all(
                request.full_name,
                max_commits=request.max_commits,
                max_pull_requests=request.max_pull_requests,
                max_issues=request.max_issues,
                include_details=request.include_details,
            )
            result = process_events(events, request.full_name)
            repository_metadata = {
                "default_branch": metadata.get("default_branch", "main"),
                "primary_language": metadata.get("primary_language", "unknown"),
                "source": "github",
                "description": metadata.get("description") or "",
                "stars": int(metadata.get("stargazers_count") or 0),
                "requested_limits": {
                    "commits": request.max_commits,
                    "pull_requests": request.max_pull_requests,
                    "issues": request.max_issues,
                },
            }
            self.repository.save_pipeline(result, metadata=repository_metadata)
            repository = self.repository.get_repository_by_name(request.full_name)
            if repository is None:
                raise RuntimeError("Imported repository was not persisted")
            return self._summary(repository)
        except GitHubError:
            raise
        finally:
            if owns_client:
                client.close()

    @staticmethod
    def _summary(repository: dict[str, Any]) -> dict[str, Any]:
        return {
            "repository_id": repository["id"],
            "full_name": repository["full_name"],
            "url": repository["url"],
            "default_branch": repository["default_branch"],
            "language": repository["language"],
            "imported_at": repository["imported_at"],
            "quality_report": repository["quality_report"],
            "split_boundaries": repository["metadata"].get("split_boundaries", {}),
            "metadata": repository["metadata"],
        }
