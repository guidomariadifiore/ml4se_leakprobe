"""
Abstract Repository Contract decoupling business logic from data persistence.

Per ML4SE (DT1052) Section 2 ("Common requirements"):
  - Data must be managed both in memory and through files in the file system.
  - Switching between the two persistence layers must involve minimal changes to the
    application, and the representation (classes/interfaces and relative methods) and
    interaction with business logic must remain completely unchanged.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Sequence

from leakprobe.domain.entities import (
    BenchmarkSample,
    PerturbedSamplePair,
    ProbeScoreRecord,
    TaskExecutionResult,
)


class LeakageRepository(ABC):
    """Abstract persistence interface injected into all domain and analytics services."""

    @abstractmethod
    def save_samples(self, samples: Sequence[BenchmarkSample]) -> None:
        """Persist benchmark samples using idempotent upsert keyed by `sample_id`."""

    @abstractmethod
    def get_samples(
        self,
        benchmark_name: Optional[str] = None,
        language: Optional[str] = None,
    ) -> list[BenchmarkSample]:
        """Retrieve stored benchmark samples with optional benchmark/language filters."""

    @abstractmethod
    def get_sample_by_id(self, sample_id: str) -> Optional[BenchmarkSample]:
        """Retrieve a single benchmark sample by `sample_id`, or `None` if absent."""

    @abstractmethod
    def save_perturbed_pairs(self, pairs: Sequence[PerturbedSamplePair]) -> None:
        """Persist complexity-preserving perturbed twins keyed by `sample_id`."""

    @abstractmethod
    def get_perturbed_pairs(
        self,
        benchmark_name: Optional[str] = None,
    ) -> dict[str, PerturbedSamplePair]:
        """Retrieve perturbed code twins indexed by `sample_id`."""

    @abstractmethod
    def save_probe_scores(self, records: Sequence[ProbeScoreRecord]) -> None:
        """Persist prompt-extracted leakage probe scores keyed by `(sample_id, model_name)`."""

    @abstractmethod
    def get_probe_scores(
        self,
        model_name: Optional[str] = None,
        benchmark_name: Optional[str] = None,
    ) -> list[ProbeScoreRecord]:
        """Retrieve probe score records filtered optionally by `model_name` and/or `benchmark_name`."""

    @abstractmethod
    def save_execution_results(self, results: Sequence[TaskExecutionResult]) -> None:
        """Persist downstream SE task execution records keyed by `(sample_id, model_name, variant)`."""

    @abstractmethod
    def get_execution_results(
        self,
        model_name: Optional[str] = None,
        benchmark_name: Optional[str] = None,
    ) -> list[TaskExecutionResult]:
        """Retrieve downstream SE task execution records."""

    @abstractmethod
    def count_summary(self) -> dict[str, int]:
        """Return entity counts across all four domain collections."""

    @abstractmethod
    def clear(self) -> None:
        """Remove all stored entities from the persistence store."""
