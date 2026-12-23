from __future__ import annotations

import math
import re
from pathlib import PurePosixPath
from typing import Any

from codetrace.domain import BehaviorEvent

FEATURE_NAMES: tuple[str, ...] = (
    "additions_log",
    "deletions_log",
    "changed_lines_log",
    "file_count_log",
    "churn_per_file_log",
    "additions_ratio",
    "test_file_ratio",
    "source_file_ratio",
    "doc_file_ratio",
    "config_file_ratio",
    "has_tests",
    "is_pull_request",
    "is_issue",
    "is_commit",
    "is_fix",
    "is_feature",
    "is_revert",
    "is_merge",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
)

_SOURCE_EXTENSIONS = {
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".java",
    ".go",
    ".rs",
    ".c",
    ".cc",
    ".cpp",
    ".h",
    ".hpp",
    ".cs",
    ".rb",
    ".php",
    ".swift",
    ".kt",
    ".scala",
    ".sql",
    ".sh",
}
_DOC_EXTENSIONS = {".md", ".rst", ".txt", ".adoc"}
_CONFIG_EXTENSIONS = {".yml", ".yaml", ".toml", ".json", ".ini", ".cfg", ".env"}
_TEST_PATH = re.compile(
    r"(^|/)(tests?|__tests__|spec|specs)(/|$)|(^|/).*(_test|\.test|\.spec)\.[^.]+$", re.I
)
_FIX_TEXT = re.compile(r"\b(fix|bug|hotfix|patch|issue|error|crash|失败|修复)\b", re.I)
_FEATURE_TEXT = re.compile(r"\b(feat|feature|add|implement|support|新增|实现)\b", re.I)
_REVERT_TEXT = re.compile(r"\b(revert|rollback|回滚)\b", re.I)
_MERGE_TEXT = re.compile(r"^merge\b|\bmerge branch\b", re.I)


def classify_module(paths: list[str]) -> str:
    if not paths:
        return "unknown"
    buckets: dict[str, int] = {}
    for path in paths:
        parts = PurePosixPath(path.replace("\\", "/")).parts
        if not parts:
            continue
        lower = path.lower()
        if _TEST_PATH.search(lower):
            module = "tests"
        elif len(parts) >= 2 and parts[0].lower() in {"apps", "packages", "services", "modules"}:
            module = parts[1].lower()
        elif len(parts) >= 2:
            module = parts[0].lower()
        else:
            module = "root"
        buckets[module] = buckets.get(module, 0) + 1
    return max(buckets, key=buckets.get) if buckets else "unknown"


def classify_file_kind(path: str) -> str:
    normalized = path.replace("\\", "/")
    if _TEST_PATH.search(normalized):
        return "test"
    suffix = PurePosixPath(normalized).suffix.lower()
    if suffix in _DOC_EXTENSIONS:
        return "doc"
    if suffix in _CONFIG_EXTENSIONS or PurePosixPath(normalized).name.lower().startswith(
        "dockerfile"
    ):
        return "config"
    if suffix in _SOURCE_EXTENSIONS:
        return "source"
    return "other"


def _safe_log(value: float) -> float:
    return math.log1p(max(0.0, float(value)))


def extract_event_features(event: BehaviorEvent) -> dict[str, float]:
    """Extract scale-stable numeric features without fitting across future data."""
    changed = max(0, event.changed_lines)
    additions = max(0, event.additions)
    file_count = max(0, event.file_count or len(event.files))
    kinds = [classify_file_kind(path) for path in event.files]
    denominator = max(1, len(kinds))
    text = f"{event.title} {event.body}"
    timestamp = event.occurred_at

    return {
        "additions_log": _safe_log(additions),
        "deletions_log": _safe_log(max(0, event.deletions)),
        "changed_lines_log": _safe_log(changed),
        "file_count_log": _safe_log(file_count),
        "churn_per_file_log": _safe_log(changed / max(1, file_count)),
        "additions_ratio": additions / changed if changed else 0.0,
        "test_file_ratio": kinds.count("test") / denominator,
        "source_file_ratio": kinds.count("source") / denominator,
        "doc_file_ratio": kinds.count("doc") / denominator,
        "config_file_ratio": kinds.count("config") / denominator,
        "has_tests": float(kinds.count("test") > 0),
        "is_pull_request": float(event.source == "pull_request"),
        "is_issue": float(event.source == "issue"),
        "is_commit": float(event.source == "commit"),
        "is_fix": float(bool(_FIX_TEXT.search(text))),
        "is_feature": float(bool(_FEATURE_TEXT.search(text))),
        "is_revert": float(bool(_REVERT_TEXT.search(text))),
        "is_merge": float(bool(_MERGE_TEXT.search(event.title))),
        "hour_sin": math.sin(2 * math.pi * timestamp.hour / 24),
        "hour_cos": math.cos(2 * math.pi * timestamp.hour / 24),
        "weekday_sin": math.sin(2 * math.pi * timestamp.weekday() / 7),
        "weekday_cos": math.cos(2 * math.pi * timestamp.weekday() / 7),
    }


def module_distribution(events: list[BehaviorEvent]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for event in events:
        module = classify_module(event.files)
        counts[module] = counts.get(module, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def feature_summary(features: dict[str, float]) -> dict[str, Any]:
    return {
        "changed_lines": round(math.expm1(features.get("changed_lines_log", 0.0))),
        "file_count": round(math.expm1(features.get("file_count_log", 0.0))),
        "test_file_ratio": round(features.get("test_file_ratio", 0.0), 3),
    }
