"""
Dual Persistence Layer satisfying DT1052 Section 2 Common Requirements.

Exposes the abstract `LeakageRepository` contract alongside interchangeable
`InMemoryLeakageRepository` and `FileSystemLeakageRepository` implementations
and a single-parameter `create_repository` factory.
"""

from leakprobe.persistence.factory import create_repository
from leakprobe.persistence.file_repository import FileSystemLeakageRepository
from leakprobe.persistence.memory_repository import InMemoryLeakageRepository
from leakprobe.persistence.repository import LeakageRepository

__all__ = [
    "FileSystemLeakageRepository",
    "InMemoryLeakageRepository",
    "LeakageRepository",
    "create_repository",
]
