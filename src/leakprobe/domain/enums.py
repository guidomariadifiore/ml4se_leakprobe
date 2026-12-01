"""Domain enumerations for SE tasks, storage backends, and contamination labels."""

from __future__ import annotations

from enum import Enum


class StorageBackendType(str, Enum):
    """Supported persistence backends mandated by DT1052 Section 2."""

    MEMORY = "memory"
    FILE = "file"


class TaskType(str, Enum):
    """Software Engineering benchmark task categories."""

    CODE_GENERATION = "code_generation"
    PROGRAM_REPAIR = "program_repair"
    ISSUE_RESOLUTION = "issue_resolution"
    CLONE_DETECTION = "clone_detection"
    CODE_EDITING = "code_editing"
    OTHER_SE = "other_se"


class ContaminationStatus(str, Enum):
    """Benchmark-level or sample-level contamination status."""

    VERIFIED_LEAKED = "verified_leaked"
    VERIFIED_CLEAN = "verified_clean"
    PRE_CUTOFF_EXPOSED = "pre_cutoff_exposed"
    POST_CUTOFF_CLEAN = "post_cutoff_clean"
    UNKNOWN = "unknown"
