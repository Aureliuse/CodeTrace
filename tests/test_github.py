from __future__ import annotations

import httpx

from codetrace.config import Settings
from codetrace.pipeline.github import GitHubClient


def test_github_client_normalizes_commit_pull_request_and_issue() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/repos/acme/demo":
            return httpx.Response(
                200,
                json={"full_name": "acme/demo", "default_branch": "main", "language": "Python"},
            )
        if path == "/repos/acme/demo/languages":
            return httpx.Response(200, json={"Python": 900, "JavaScript": 100})
        if path == "/repos/acme/demo/commits":
            return httpx.Response(
                200,
                json=[
                    {
                        "sha": "abc123",
                        "html_url": "https://github.com/acme/demo/commit/abc123",
                        "author": {"login": "alice"},
                        "commit": {
                            "message": "fix: handle empty input\n\nAdd regression coverage",
                            "author": {"name": "Alice", "date": "2026-01-01T10:00:00Z"},
                        },
                    }
                ],
            )
        if path == "/repos/acme/demo/commits/abc123":
            return httpx.Response(
                200,
                json={
                    "sha": "abc123",
                    "html_url": "https://github.com/acme/demo/commit/abc123",
                    "author": {"login": "alice"},
                    "commit": {
                        "message": "fix: handle empty input\n\nAdd regression coverage",
                        "author": {"name": "Alice", "date": "2026-01-01T10:00:00Z"},
                    },
                    "stats": {"additions": 30, "deletions": 4},
                    "files": [
                        {"filename": "src/api/parser.py"},
                        {"filename": "tests/test_parser.py"},
                    ],
                    "parents": [{"sha": "parent"}],
                },
            )
        if path == "/repos/acme/demo/pulls":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": 99,
                        "number": 7,
                        "state": "closed",
                        "merged": True,
                        "merged_at": "2026-01-02T10:00:00Z",
                        "closed_at": "2026-01-02T10:00:00Z",
                        "created_at": "2026-01-01T10:00:00Z",
                        "updated_at": "2026-01-02T10:00:00Z",
                        "title": "feat: add API endpoint",
                        "body": "FastAPI route",
                        "user": {"login": "bob"},
                        "html_url": "https://github.com/acme/demo/pull/7",
                        "additions": 80,
                        "deletions": 12,
                        "changed_files": 2,
                        "labels": [{"name": "backend"}],
                    }
                ],
            )
        if path == "/repos/acme/demo/pulls/7/files":
            return httpx.Response(
                200,
                json=[{"filename": "src/api/routes.py"}, {"filename": "tests/test_api.py"}],
            )
        if path == "/repos/acme/demo/issues":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": 10,
                        "number": 10,
                        "state": "closed",
                        "created_at": "2026-01-03T10:00:00Z",
                        "closed_at": "2026-01-04T10:00:00Z",
                        "updated_at": "2026-01-04T10:00:00Z",
                        "title": "Database migration fails",
                        "body": "Fix PostgreSQL index",
                        "user": {"login": "carol"},
                        "html_url": "https://github.com/acme/demo/issues/10",
                        "labels": [{"name": "bug"}],
                        "comments": 3,
                    },
                    {
                        "id": 11,
                        "number": 11,
                        "state": "open",
                        "pull_request": {"url": "https://api.github.com/repos/acme/demo/pulls/11"},
                    },
                ],
            )
        return httpx.Response(404, json={"message": "not found"})

    settings = Settings(github_api_url="https://api.github.test", bootstrap_demo=False)
    transport = httpx.MockTransport(handler)
    client = httpx.Client(base_url="https://api.github.test", transport=transport)
    github = GitHubClient(settings=settings, client=client)
    repository, events = github.fetch_all(
        "acme/demo",
        max_commits=5,
        max_pull_requests=5,
        max_issues=5,
        include_details=True,
    )
    assert repository["default_branch"] == "main"
    assert repository["primary_language"] == "Python"
    assert {event.source for event in events} == {"commit", "pull_request", "issue"}
    assert len(events) == 3
    commit = next(event for event in events if event.source == "commit")
    assert commit.actor == "alice"
    assert commit.additions == 30
    assert commit.files == ["src/api/parser.py", "tests/test_parser.py"]
    pull = next(event for event in events if event.source == "pull_request")
    assert pull.status == "merged"
    assert pull.file_count == 2
    issue = next(event for event in events if event.source == "issue")
    assert issue.status == "closed"
    client.close()
