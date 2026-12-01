"""
In-Memory Persistence Implementation (`InMemoryLeakageRepository`).

Stores domain entities in deterministic insertion-ordered Python dictionaries in RAM.
Deep-copies entities on read and write boundaries so callers cannot accidentally mutate
internal repository state, guaranteeing 100% behavioral parity with file persistence.
"""

from __future__ import annotations

import copy
from typing import Optional, Sequence

from leakprobe.domain.entities import (
    BenchmarkSample,
    PerturbedSamplePair,
    ProbeScoreRecord,
    TaskExecutionResult,
)
from leakprobe.persistence.repository import LeakageRepository


class InMemoryLeakageRepository(LeakageRepository):
    """RAM-backed implementation of `LeakageRepository`."""

    def __init__(self) -> None:
        self._samples: dict[str, BenchmarkSample] = {}
        self._pairs: dict[str, PerturbedSamplePair] = {}
        self._scores: dict[tuple[str, str], ProbeScoreRecord] = {}
        self._executions: dict[tuple[str, str, str], TaskExecutionResult] = {}

    def save_samples(self, samples: Sequence[BenchmarkSample]) -> None:
        """Upsert benchmark samples in RAM keyed by `sample_id`."""
        for sample in samples:
            self._samples[sample.sample_id] = copy.deepcopy(sample)

    def get_samples(
        self,
        benchmark_name: Optional[str] = None,
        language: Optional[str] = None,
    ) -> list[BenchmarkSample]:
        """Return matching benchmark samples in deterministic insertion order."""
        lang_norm = language.strip().lower() if language else None
        results: list[BenchmarkSample] = []
        for sample in self._samples.values():
            if benchmark_name is not None and sample.benchmark_name != benchmark_name:
                continue
            if lang_norm is not None and sample.language.strip().lower() != lang_norm:
                continue
            results.append(copy.deepcopy(sample))
        return results

    def get_sample_by_id(self, sample_id: str) -> Optional[BenchmarkSample]:
        """Return a deep copy of a single sample by `sample_id`, or `None`."""
        found = self._samples.get(sample_id)
        return copy.deepcopy(found) if found is not None else None

    def save_perturbed_pairs(self, pairs: Sequence[PerturbedSamplePair]) -> None:
        """Upsert perturbed code twins in RAM keyed by `sample_id`."""
        for pair in pairs:
            self._pairs[pair.sample_id] = copy.deepcopy(pair)

    def get_perturbed_pairs(
        self,
        benchmark_name: Optional[str] = None,
    ) -> dict[str, PerturbedSamplePair]:
        """Return perturbed pairs indexed by `sample_id`."""
        out: dict[str, PerturbedSamplePair] = {}
        for sample_id, pair in self._pairs.items():
            if benchmark_name is not None and pair.benchmark_name != benchmark_name:
                continue
            out[sample_id] = copy.deepcopy(pair)
        return out

    def save_probe_scores(self, records: Sequence[ProbeScoreRecord]) -> None:
        """Upsert black-box probe scores keyed by `(sample_id, model_name)`."""
        for record in records:
            key = (record.sample_id, record.model_name)
            self._scores[key] = copy.deepcopy(record)

    def get_probe_scores(
        self,
        model_name: Optional[str] = None,
        benchmark_name: Optional[str] = None,
    ) -> list[ProbeScoreRecord]:
        """Return probe score records filtered optionally by model and/or benchmark."""
        out: list[ProbeScoreRecord] = []
        for record in self._scores.values():
            if model_name is not None and record.model_name != model_name:
                continue
            if benchmark_name is not None and record.benchmark_name != benchmark_name:
                continue
            out.append(copy.deepcopy(record))
        return out

    def save_execution_results(self, results: Sequence[TaskExecutionResult]) -> None:
        """Upsert downstream execution records keyed by `(sample_id, model_name, variant)`."""
        for res in results:
            key = (res.sample_id, res.model_name, res.variant)
            self._executions[key] = copy.deepcopy(res)

    def get_execution_results(
        self,
        model_name: Optional[str] = None,
        benchmark_name: Optional[str] = None,
    ) -> list[TaskExecutionResult]:
        """Return downstream execution records filtered optionally by model and/or benchmark."""
        out: list[TaskExecutionResult] = []
        for res in self._executions.values():
            if model_name is not None and res.model_name != model_name:
                continue
            if benchmark_name is not None and res.benchmark_name != benchmark_name:
                continue
            out.append(copy.deepcopy(res))
        return out

    def count_summary(self) -> dict[str, int]:
        """Return entity counts across all four collections."""
        return {
            "samples": len(self._samples),
            "perturbed_pairs": len(self._pairs),
            "probe_scores": len(self._scores),
            "execution_results": len(self._executions),
        }

    def clear(self) -> None:
        """Clear all stored entities in memory."""
        self._samples.clear()
        self._pairs.clear()
        self._scores.clear()
        self._executions.clear()
