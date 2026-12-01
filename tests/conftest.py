"""Shared pytest fixtures for ml4se-leakprobe."""

from __future__ import annotations

from pathlib import Path

import pytest

from leakprobe.persistence.factory import create_repository
from leakprobe.persistence.repository import LeakageRepository


@pytest.fixture(params=["memory", "file"])
def any_repo(request: pytest.FixtureRequest, tmp_path: Path) -> LeakageRepository:
    """Yield both `InMemoryLeakageRepository` and `FileSystemLeakageRepository`."""
    mode = request.param
    return create_repository(mode=mode, storage_dir=tmp_path / "repo_store")
