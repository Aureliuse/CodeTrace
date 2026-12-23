from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

import httpx

from codetrace.config import Settings, get_settings
from codetrace.domain import BehaviorEvent, ensure_utc

_FIX = re.compile(r"\b(fix|bug|hotfix|patch|修复)\b", re.I)
_FEATURE = re.compile(r"\b(feat|feature|add|implement|新增|实现)\b", re.I)
_TEST = re.compile(r"\b(test|spec|pytest|测试)\b", re.I)
_DOCS = re.compile(r"\b(doc|readme|docs|文档)\b", re.I)


def commit_event_type(message: str) -> str:
    if message.lower().startswith(("revert", "rollback")):
        return "commit_revert"
    if _FIX.search(message):
        return "commit_fix"
    if _TEST.search(message):
        return "commit_test"
    if _DOCS.search(message):
        return "commit_docs"
    if _FEATURE.search(message):
        return "commit_feature"
    return "commit"


class GitHubError(RuntimeError):
    pass


class GitHubClient:
    def __init__(self, settings: Settings | None = None, client: httpx.Client | None = None):
        self.settings = settings or get_settings()
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "CodeTrace/0.1",
        }
        if self.settings.github_token:
            headers["Authorization"] = f"Bearer {self.settings.github_token}"
        self._client = client or httpx.Client(
            base_url=self.settings.github_api_url.rstrip("/"),
            headers=headers,
            timeout=self.settings.github_request_timeout,
            follow_redirects=True,
        )
        self._owns_client = client is None

    def __enter__(self) -> GitHubClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        response = self._client.get(path, params=params)
        if response.status_code == 404:
            raise GitHubError(f"GitHub resource not found: {path}")
        if response.status_code == 403:
            reset = response.headers.get("x-ratelimit-reset", "unknown")
            raise GitHubError(f"GitHub API rate limit or permission error (reset={reset})")
        if response.status_code >= 400:
            raise GitHubError(
                f"GitHub API request failed ({response.status_code}): {response.text[:240]}"
            )
        return response.json()

    def fetch_repository(self, full_name: str) -> dict[str, Any]:
        return self._get(f"/repos/{full_name}")

    def fetch_commits(
        self, full_name: str, max_items: int, include_details: bool = True
    ) -> list[BehaviorEvent]:
        listing = self._get(
            f"/repos/{full_name}/commits",
            params={"per_page": min(max_items, 100), "page": 1},
        )
        events: list[BehaviorEvent] = []
        for item in listing[:max_items]:
            sha = str(item.get("sha", ""))
            if not sha:
                continue
            detail = item
            if include_details:
                try:
                    detail = self._get(f"/repos/{full_name}/commits/{sha}")
                except GitHubError:
                    detail = item
            commit = detail.get("commit") or {}
            author = detail.get("author") or {}
            commit_author = commit.get("author") or {}
            message = str(commit.get("message") or detail.get("message") or "")
            lines = message.splitlines()
            title = lines[0].strip() if lines else ""
            stats = detail.get("stats") or {}
            files = [
                str(file.get("filename"))
                for file in (detail.get("files") or [])
                if file.get("filename")
            ]
            actor = author.get("login") or commit_author.get("name") or "unknown"
            occurred = (
                commit_author.get("date") or commit.get("authored_date") or detail.get("created_at")
            )
            events.append(
                BehaviorEvent(
                    id="",
                    repository_id="",
                    repository_full_name=full_name,
                    source="commit",
                    external_id=sha,
                    actor=str(actor),
                    event_type=commit_event_type(message),
                    occurred_at=ensure_utc(occurred),
                    title=title or "(untitled commit)",
                    body="\n".join(lines[1:]).strip(),
                    files=files,
                    language="unknown",
                    additions=int(stats.get("additions") or 0),
                    deletions=int(stats.get("deletions") or 0),
                    file_count=len(files),
                    status="completed",
                    evidence_url=str(
                        detail.get("html_url") or f"https://github.com/{full_name}/commit/{sha}"
                    ),
                    labels=[],
                    raw={"sha": sha, "parents": len(detail.get("parents") or [])},
                )
            )
        return events

    def fetch_pull_requests(
        self,
        full_name: str,
        max_items: int,
        include_details: bool = True,
    ) -> list[BehaviorEvent]:
        if max_items <= 0:
            return []
        listing = self._get(
            f"/repos/{full_name}/pulls",
            params={
                "state": "all",
                "per_page": min(max_items, 100),
                "sort": "updated",
                "direction": "desc",
            },
        )
        events: list[BehaviorEvent] = []
        for item in listing[:max_items]:
            number = int(item.get("number") or 0)
            merged_at = item.get("merged_at")
            closed_at = item.get("closed_at")
            created_at = item.get("created_at")
            state = str(item.get("state") or "open")
            merged = bool(item.get("merged_at")) or bool(item.get("merged"))
            status = "merged" if merged else state
            occurred = merged_at or closed_at or created_at or item.get("updated_at")
            files: list[str] = []
            if include_details and number:
                try:
                    file_items = self._get(
                        f"/repos/{full_name}/pulls/{number}/files", params={"per_page": 100}
                    )
                    files = [
                        str(entry.get("filename")) for entry in file_items if entry.get("filename")
                    ]
                except GitHubError:
                    files = []
            user = item.get("user") or {}
            events.append(
                BehaviorEvent(
                    id="",
                    repository_id="",
                    repository_full_name=full_name,
                    source="pull_request",
                    external_id=str(number or item.get("id") or ""),
                    actor=str(user.get("login") or "unknown"),
                    event_type=f"pull_request_{status}",
                    occurred_at=ensure_utc(occurred),
                    title=str(item.get("title") or "(untitled pull request)"),
                    body=str(item.get("body") or ""),
                    files=files,
                    language="unknown",
                    additions=int(item.get("additions") or 0),
                    deletions=int(item.get("deletions") or 0),
                    file_count=len(files) or int(item.get("changed_files") or 0),
                    status=status,
                    evidence_url=str(
                        item.get("html_url") or f"https://github.com/{full_name}/pull/{number}"
                    ),
                    labels=[
                        str(label.get("name"))
                        for label in (item.get("labels") or [])
                        if label.get("name")
                    ],
                    raw={"number": number, "draft": bool(item.get("draft"))},
                )
            )
        return events

    def fetch_issues(self, full_name: str, max_items: int) -> list[BehaviorEvent]:
        if max_items <= 0:
            return []
        listing = self._get(
            f"/repos/{full_name}/issues",
            params={
                "state": "all",
                "per_page": min(max_items * 2, 100),
                "sort": "updated",
                "direction": "desc",
            },
        )
        events: list[BehaviorEvent] = []
        for item in listing:
            if item.get("pull_request") is not None:
                continue
            number = int(item.get("number") or 0)
            state = str(item.get("state") or "open")
            occurred = item.get("closed_at") if state == "closed" else item.get("created_at")
            user = item.get("user") or {}
            events.append(
                BehaviorEvent(
                    id="",
                    repository_id="",
                    repository_full_name=full_name,
                    source="issue",
                    external_id=str(number or item.get("id") or ""),
                    actor=str(user.get("login") or "unknown"),
                    event_type=f"issue_{state}",
                    occurred_at=ensure_utc(occurred or item.get("updated_at")),
                    title=str(item.get("title") or "(untitled issue)"),
                    body=str(item.get("body") or ""),
                    files=[],
                    language="unknown",
                    additions=0,
                    deletions=0,
                    file_count=0,
                    status=state,
                    evidence_url=str(
                        item.get("html_url") or f"https://github.com/{full_name}/issues/{number}"
                    ),
                    labels=[
                        str(label.get("name"))
                        for label in (item.get("labels") or [])
                        if label.get("name")
                    ],
                    raw={"number": number, "comments": int(item.get("comments") or 0)},
                )
            )
            if len(events) >= max_items:
                break
        return events

    def fetch_all(
        self,
        full_name: str,
        max_commits: int = 80,
        max_pull_requests: int = 40,
        max_issues: int = 40,
        include_details: bool = True,
    ) -> tuple[dict[str, Any], list[BehaviorEvent]]:
        repository = self.fetch_repository(full_name)
        default_branch = str(repository.get("default_branch") or "main")
        repo_language = str(repository.get("language") or "unknown")
        languages = self._get(f"/repos/{full_name}/languages")
        primary_language = max(languages, key=languages.get) if languages else repo_language

        events = [
            *self.fetch_commits(full_name, max_commits, include_details),
            *self.fetch_pull_requests(full_name, max_pull_requests, include_details),
            *self.fetch_issues(full_name, max_issues),
        ]
        for event in events:
            if event.language == "unknown":
                event.language = primary_language
        repository["primary_language"] = primary_language
        repository["default_branch"] = default_branch
        return repository, events


def github_timestamp(value: Any) -> datetime:
    if isinstance(value, datetime):
        return ensure_utc(value)
    if value:
        return ensure_utc(str(value))
    return datetime.now(UTC)
