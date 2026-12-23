from .features import FEATURE_NAMES, extract_event_features
from .github import GitHubClient
from .mapping import infer_event_correctness, map_event_to_interactions
from .processor import (
    PipelineResult,
    apply_temporal_split,
    normalize_events,
    process_events,
)

__all__ = [
    "FEATURE_NAMES",
    "GitHubClient",
    "PipelineResult",
    "apply_temporal_split",
    "extract_event_features",
    "infer_event_correctness",
    "map_event_to_interactions",
    "normalize_events",
    "process_events",
]
