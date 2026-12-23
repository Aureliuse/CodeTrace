from __future__ import annotations

import hashlib
import random
from datetime import UTC, datetime, timedelta

from codetrace.catalog import SKILL_IDS
from codetrace.domain import BehaviorEvent

REPO_NAME = "codetrace/demo-engineering"
ACTORS = (
    "lin.wei",
    "chen.yu",
    "wang.hao",
    "zhao.min",
    "liu.yang",
    "sun.qi",
    "zhou.ran",
    "wu.xin",
    "xu.lei",
    "he.jia",
    "gao.feng",
    "luo.yan",
    "song.tian",
    "tang.ke",
    "han.bo",
    "deng.lu",
)

_SKILL_EVENT_TEMPLATES: dict[str, list[dict[str, object]]] = {
    "python_fundamentals": [
        {
            "source": "commit",
            "title": "refactor: add typing and validation to package utils",
            "body": "Refactor Python package functions and dependencies.",
            "files": ["src/common/utils.py", "pyproject.toml"],
            "language": "Python",
            "additions": 84,
            "deletions": 23,
        },
        {
            "source": "pull_request",
            "title": "feat: modularize Python utility package",
            "body": "Add type hints, package configuration and function-level tests.",
            "files": ["src/common/parsing.py", "tests/test_parsing.py"],
            "language": "Python",
            "additions": 132,
            "deletions": 36,
        },
    ],
    "data_structures": [
        {
            "source": "commit",
            "title": "feat: implement dependency graph and traversal queue",
            "body": "Add graph and queue data structures with cycle detection.",
            "files": ["src/codetrace/graph.py", "tests/test_graph.py"],
            "language": "Python",
            "additions": 154,
            "deletions": 18,
        },
        {
            "source": "pull_request",
            "title": "fix: correct heap ordering in scheduler",
            "body": "Fix priority queue and heap invariants for the scheduler.",
            "files": ["src/codetrace/heap.py", "tests/test_heap.py"],
            "language": "Python",
            "additions": 56,
            "deletions": 27,
        },
    ],
    "algorithms": [
        {
            "source": "commit",
            "title": "feat: add dynamic programming sequence alignment",
            "body": "Implement algorithm with complexity documentation.",
            "files": ["src/codetrace/algorithm/alignment.py", "tests/test_alignment.py"],
            "language": "Python",
            "additions": 118,
            "deletions": 12,
        },
        {
            "source": "pull_request",
            "title": "fix: search boundary in sliding window algorithm",
            "body": "Fix binary search edge case and add regression tests.",
            "files": ["src/codetrace/algorithm/search.py", "tests/test_search.py"],
            "language": "Python",
            "additions": 45,
            "deletions": 19,
        },
    ],
    "backend_api": [
        {
            "source": "commit",
            "title": "feat: expose FastAPI endpoint for learner diagnosis",
            "body": "Add request validation, response schema and API route.",
            "files": ["src/codetrace/api/routes.py", "src/codetrace/schemas.py"],
            "language": "Python",
            "additions": 146,
            "deletions": 21,
        },
        {
            "source": "pull_request",
            "title": "fix: handle conflict response in prediction API",
            "body": "Fix API error handling and endpoint response contract.",
            "files": ["src/codetrace/api/routes.py", "tests/test_api.py"],
            "language": "Python",
            "additions": 52,
            "deletions": 17,
        },
    ],
    "databases": [
        {
            "source": "commit",
            "title": "feat: add PostgreSQL migration and interaction index",
            "body": "Design schema migration, index and transaction repository.",
            "files": ["migrations/001_init.sql", "src/codetrace/db/repository.py"],
            "language": "Python",
            "additions": 97,
            "deletions": 8,
        },
        {
            "source": "pull_request",
            "title": "fix: serialize model registry transaction",
            "body": "Fix database transaction around active model switch.",
            "files": ["src/codetrace/db/registry.py", "tests/test_registry.py"],
            "language": "Python",
            "additions": 64,
            "deletions": 25,
        },
    ],
    "testing_debugging": [
        {
            "source": "commit",
            "title": "test: add regression test for empty sequence handling",
            "body": "Add pytest fixture and edge-case test for bug fix.",
            "files": ["tests/test_dataset.py", "src/codetrace/pipeline/processor.py"],
            "language": "Python",
            "additions": 71,
            "deletions": 11,
        },
        {
            "source": "pull_request",
            "title": "fix: prevent leakage in temporal split tests",
            "body": "Fix cutoff boundaries and add regression test.",
            "files": ["tests/test_split.py", "src/codetrace/pipeline/processor.py"],
            "language": "Python",
            "additions": 48,
            "deletions": 14,
        },
    ],
    "ml_modeling": [
        {
            "source": "commit",
            "title": "feat: implement SAKT training and calibration metrics",
            "body": "Train PyTorch model, compare feature baseline, AUC and ECE.",
            "files": ["src/codetrace/models/neural.py", "src/codetrace/models/metrics.py"],
            "language": "Python",
            "additions": 206,
            "deletions": 12,
        },
        {
            "source": "pull_request",
            "title": "fix: calibrate LightGBM predictions after training",
            "body": "Fix model evaluation and feature leakage in predictor.",
            "files": ["src/codetrace/models/baselines.py", "tests/test_metrics.py"],
            "language": "Python",
            "additions": 86,
            "deletions": 31,
        },
    ],
    "engineering_workflow": [
        {
            "source": "pull_request",
            "title": "feat: add Docker delivery workflow for API and dashboard",
            "body": "Add CI workflow, container deployment and PR review checks.",
            "files": ["Dockerfile", ".github/workflows/ci.yml", "docker-compose.yml"],
            "language": "Dockerfile",
            "additions": 121,
            "deletions": 5,
        },
        {
            "source": "issue",
            "title": "release: document reproducible deployment and merge process",
            "body": "Issue tracks Docker CI deployment and pull request checklist.",
            "files": [],
            "language": "Markdown",
            "additions": 0,
            "deletions": 0,
        },
    ],
}


def _deterministic_index(actor: str, iteration: int, modulus: int) -> int:
    digest = hashlib.sha1(f"{actor}:{iteration}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % modulus


def generate_demo_events(seed: int = 42, events_per_actor: int = 28) -> list[BehaviorEvent]:
    """Generate reproducible, correlated engineering behavior for offline demos."""
    rng = random.Random(seed)
    start = datetime(2025, 1, 6, 9, 0, tzinfo=UTC)
    events: list[BehaviorEvent] = []
    total_days = events_per_actor * 4
    mastery_state = {actor: [rng.uniform(0.30, 0.66) for _ in SKILL_IDS] for actor in ACTORS}
    completed: dict[tuple[str, str], int] = {}

    for event_index in range(events_per_actor):
        day = int(event_index * total_days / events_per_actor)
        for actor_index, actor in enumerate(ACTORS):
            cycles = len(SKILL_IDS) * 3
            if event_index < cycles or rng.random() < 0.72:
                skill = SKILL_IDS[(event_index + actor_index) % len(SKILL_IDS)]
            else:
                weighted = [
                    (
                        skill,
                        0.20 + (1.0 - mastery_state[actor][idx]) * 0.65 + rng.random() * 0.12,
                    )
                    for idx, skill in enumerate(SKILL_IDS)
                ]
                skill = max(weighted, key=lambda pair: pair[1])[0]

            template_list = _SKILL_EVENT_TEMPLATES[skill]
            template_index = _deterministic_index(actor, event_index, len(template_list))
            template = template_list[template_index]
            attempts = completed.get((actor, skill), 0)
            skill_idx = SKILL_IDS.index(skill)
            latent = mastery_state[actor][skill_idx]
            probability = min(
                0.94,
                max(0.10, 0.12 + latent * 0.78 + min(attempts, 5) * 0.012),
            )
            desired_success = rng.random() < probability
            if desired_success:
                mastery_state[actor][skill_idx] = min(0.96, latent + 0.10 * (1.0 - latent))
            else:
                mastery_state[actor][skill_idx] = max(0.12, latent * 0.91)

            source = str(template["source"])
            if source == "commit":
                status = "completed" if desired_success else "reverted"
                event_type = "commit_feature" if desired_success else "commit_revert"
            elif source == "pull_request":
                status = "merged" if desired_success else "closed"
                event_type = f"pull_request_{status}"
            else:
                status = "closed" if desired_success else "open"
                event_type = f"issue_{status}"

            occurred = start + timedelta(
                days=day,
                hours=(actor_index * 3 + event_index * 5) % 12 + 1,
                minutes=(actor_index * 11 + event_index * 7) % 60,
            )
            external_id = f"{source[:3]}-{actor}-{event_index:03d}"
            files = list(template["files"])
            additions = (
                max(1, int(template.get("additions", 1)) + rng.randint(-12, 24)) if files else 0
            )
            deletions = (
                max(0, int(template.get("deletions", 0)) + rng.randint(-5, 12)) if files else 0
            )
            evidence_base = "https://github.com/codetrace/demo-engineering"
            if source == "pull_request":
                evidence_url = f"{evidence_base}/pull/{event_index * len(ACTORS) + actor_index + 1}"
            elif source == "issue":
                evidence_url = (
                    f"{evidence_base}/issues/{event_index * len(ACTORS) + actor_index + 1}"
                )
            else:
                evidence_url = (
                    f"{evidence_base}/commit/{hashlib.sha1(external_id.encode()).hexdigest()[:12]}"
                )

            events.append(
                BehaviorEvent(
                    id="",
                    repository_id="",
                    repository_full_name=REPO_NAME,
                    source=source,
                    external_id=external_id,
                    actor=actor,
                    event_type=event_type,
                    occurred_at=occurred,
                    title=str(template["title"]),
                    body=str(template["body"]),
                    files=files,
                    language=str(template["language"]),
                    additions=additions,
                    deletions=deletions,
                    file_count=len(files),
                    status=status,
                    evidence_url=evidence_url,
                    labels=[skill.replace("_", "-")],
                    raw={"demo": True, "difficulty_seed": latent},
                )
            )
            completed[(actor, skill)] = attempts + 1

    events.sort(key=lambda item: item.occurred_at)
    return events
