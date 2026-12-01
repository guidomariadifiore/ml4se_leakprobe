"""
Repository Factory enabling 1-line switching between RAM and File-System persistence.

Demonstrates strict adherence to ML4SE (DT1052) Section 2: client code constructs
a `LeakageRepository` via `create_repository(mode="memory")` or
`create_repository(mode="file", storage_dir=...)` and passes that interface into
all services with zero changes to business logic or domain models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from leakprobe.config import AppConfig, StorageModeLiteral
from leakprobe.domain.enums import StorageBackendType
from leakprobe.persistence.file_repository import FileSystemLeakageRepository
from leakprobe.persistence.memory_repository import InMemoryLeakageRepository
from leakprobe.persistence.repository import LeakageRepository


def create_repository(
    mode: StorageModeLiteral | StorageBackendType = "memory",
    storage_dir: Optional[str | Path] = None,
) -> LeakageRepository:
    """
    Instantiate the requested `LeakageRepository` persistence backend.

    Args:
        mode: `'memory'` for `InMemoryLeakageRepository` or `'file'` for
            `FileSystemLeakageRepository`.
        storage_dir: Target directory for file persistence (defaults to `./data_store`
            when `mode == 'file'`).

    Returns:
        Concrete repository implementing the `LeakageRepository` interface.
    """
    normalized = mode.value if isinstance(mode, StorageBackendType) else str(mode).strip().lower()
    if normalized == StorageBackendType.MEMORY.value:
        return InMemoryLeakageRepository()
    if normalized == StorageBackendType.FILE.value:
        resolved_dir = Path(storage_dir) if storage_dir is not None else Path("./data_store")
        return FileSystemLeakageRepository(root_dir=resolved_dir)
    raise ValueError(
        f"Unsupported persistence mode {mode!r}. Expected 'memory' or 'file'."
    )


def create_repository_from_config(config: AppConfig) -> LeakageRepository:
    """Instantiate a `LeakageRepository` directly from an `AppConfig` instance."""
    return create_repository(mode=config.storage_mode, storage_dir=config.storage_dir)
