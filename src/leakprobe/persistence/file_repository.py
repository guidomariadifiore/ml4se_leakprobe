"""
File-System Persistence Implementation (`FileSystemLeakageRepository`).

Persists all domain entities on disk using structured UTF-8 JSON Lines (`.jsonl`) files
for lossless serialization plus human-readable `.csv` tabular exports for spreadsheet
and Colab inspection. Uses atomic temp-file replacement (`os.replace`) so Colab session
interruptions never leave partially written checkpoint files.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, TypeVar

from leakprobe.domain.entities import (
    BenchmarkSample,
    PerturbedSamplePair,
    ProbeScoreRecord,
    TaskExecutionResult,
)
from leakprobe.persistence.repository import LeakageRepository

T = TypeVar("T")


class FileSystemLeakageRepository(LeakageRepository):
    """File-system backed implementation of `LeakageRepository`."""

    SAMPLES_JSONL = "benchmark_samples.jsonl"
    PAIRS_JSONL = "perturbed_pairs.jsonl"
    SCORES_JSONL = "probe_scores.jsonl"
    SCORES_CSV = "probe_scores_summary.csv"
    EXECUTIONS_JSONL = "execution_results.jsonl"
    EXECUTIONS_CSV = "execution_results_summary.csv"

    def __init__(self, root_dir: str | Path) -> None:
        self._root_dir = Path(root_dir)
        self._root_dir.mkdir(parents=True, exist_ok=True)

    @property
    def root_dir(self) -> Path:
        """Directory containing persisted `.jsonl` and `.csv` store files."""
        return self._root_dir

    # ------------------------------------------------------------------
    # Internal atomic JSONL & CSV helpers
    # ------------------------------------------------------------------

    def _read_jsonl(
        self,
        filename: str,
        deserializer: Callable[[dict[str, Any]], T],
    ) -> list[T]:
        path = self._root_dir / filename
        if not path.exists():
            return []
        items: list[T] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_num, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    payload = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Corrupted JSONL record in {path} at line {line_num}: {exc}"
                    ) from exc
                items.append(deserializer(payload))
        return items

    def _write_jsonl_atomic(self, filename: str, rows: Sequence[dict[str, Any]]) -> None:
        self._root_dir.mkdir(parents=True, exist_ok=True)
        target = self._root_dir / filename
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self._root_dir),
            prefix=f".{filename}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def _write_csv_atomic(
        self,
        filename: str,
        fieldnames: Sequence[str],
        rows: Sequence[dict[str, Any]],
    ) -> None:
        self._root_dir.mkdir(parents=True, exist_ok=True)
        target = self._root_dir / filename
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self._root_dir),
            prefix=f".{filename}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
                writer.writeheader()
                for row in rows:
                    writer.writerow(row)
                handle.flush()
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    # ------------------------------------------------------------------
    # LeakageRepository contract implementation
    # ------------------------------------------------------------------

    def save_samples(self, samples: Sequence[BenchmarkSample]) -> None:
        """Upsert benchmark samples into `benchmark_samples.jsonl` keyed by `sample_id`."""
        if not samples:
            return
        existing = {
            item.sample_id: item
            for item in self._read_jsonl(self.SAMPLES_JSONL, BenchmarkSample.from_dict)
        }
        for sample in samples:
            existing[sample.sample_id] = sample
        self._write_jsonl_atomic(
            self.SAMPLES_JSONL,
            [item.to_dict() for item in existing.values()],
        )

    def get_samples(
        self,
        benchmark_name: Optional[str] = None,
        language: Optional[str] = None,
    ) -> list[BenchmarkSample]:
        """Read benchmark samples from disk with optional benchmark/language filters."""
        all_samples = self._read_jsonl(self.SAMPLES_JSONL, BenchmarkSample.from_dict)
        lang_norm = language.strip().lower() if language else None
        results: list[BenchmarkSample] = []
        for sample in all_samples:
            if benchmark_name is not None and sample.benchmark_name != benchmark_name:
                continue
            if lang_norm is not None and sample.language.strip().lower() != lang_norm:
                continue
            results.append(sample)
        return results

    def get_sample_by_id(self, sample_id: str) -> Optional[BenchmarkSample]:
        """Retrieve a single benchmark sample from disk by `sample_id`."""
        for sample in self._read_jsonl(self.SAMPLES_JSONL, BenchmarkSample.from_dict):
            if sample.sample_id == sample_id:
                return sample
        return None

    def save_perturbed_pairs(self, pairs: Sequence[PerturbedSamplePair]) -> None:
        """Upsert perturbed code twins into `perturbed_pairs.jsonl` keyed by `sample_id`."""
        if not pairs:
            return
        existing = {
            item.sample_id: item
            for item in self._read_jsonl(self.PAIRS_JSONL, PerturbedSamplePair.from_dict)
        }
        for pair in pairs:
            existing[pair.sample_id] = pair
        self._write_jsonl_atomic(
            self.PAIRS_JSONL,
            [item.to_dict() for item in existing.values()],
        )

    def get_perturbed_pairs(
        self,
        benchmark_name: Optional[str] = None,
    ) -> dict[str, PerturbedSamplePair]:
        """Read perturbed pairs from disk indexed by `sample_id`."""
        all_pairs = self._read_jsonl(self.PAIRS_JSONL, PerturbedSamplePair.from_dict)
        out: dict[str, PerturbedSamplePair] = {}
        for pair in all_pairs:
            if benchmark_name is not None and pair.benchmark_name != benchmark_name:
                continue
            out[pair.sample_id] = pair
        return out

    def save_probe_scores(self, records: Sequence[ProbeScoreRecord]) -> None:
        """Upsert probe scores into `probe_scores.jsonl` and refresh `probe_scores_summary.csv`."""
        if not records:
            return
        existing = {
            (item.sample_id, item.model_name): item
            for item in self._read_jsonl(self.SCORES_JSONL, ProbeScoreRecord.from_dict)
        }
        for record in records:
            existing[(record.sample_id, record.model_name)] = record

        serialized = [item.to_dict() for item in existing.values()]
        self._write_jsonl_atomic(self.SCORES_JSONL, serialized)
        self._write_csv_atomic(
            self.SCORES_CSV,
            fieldnames=[
                "sample_id",
                "benchmark_name",
                "model_name",
                "perplexity",
                "zlib_ratio",
                "min_k_20",
                "min_k_plus_plus",
                "ast_delta_min_k",
                "ast_delta_min_k_pp",
                "ast_likelihood_ratio",
                "prefix_exact_sim",
                "cdd_peakedness",
                "codec_score",
                "num_tokens",
                "ground_truth_leaked",
                "cyclomatic_complexity",
            ],
            rows=serialized,
        )

    def get_probe_scores(
        self,
        model_name: Optional[str] = None,
        benchmark_name: Optional[str] = None,
    ) -> list[ProbeScoreRecord]:
        """Read probe score records from disk with optional model and benchmark filters."""
        all_scores = self._read_jsonl(self.SCORES_JSONL, ProbeScoreRecord.from_dict)
        out: list[ProbeScoreRecord] = []
        for record in all_scores:
            if model_name is not None and record.model_name != model_name:
                continue
            if benchmark_name is not None and record.benchmark_name != benchmark_name:
                continue
            out.append(record)
        return out

    def save_execution_results(self, results: Sequence[TaskExecutionResult]) -> None:
        """Upsert task execution records into `execution_results.jsonl` and `.csv`."""
        if not results:
            return
        existing = {
            (item.sample_id, item.model_name, item.variant): item
            for item in self._read_jsonl(self.EXECUTIONS_JSONL, TaskExecutionResult.from_dict)
        }
        for res in results:
            existing[(res.sample_id, res.model_name, res.variant)] = res

        serialized = [item.to_dict() for item in existing.values()]
        self._write_jsonl_atomic(self.EXECUTIONS_JSONL, serialized)
        self._write_csv_atomic(
            self.EXECUTIONS_CSV,
            fieldnames=[
                "sample_id",
                "benchmark_name",
                "model_name",
                "variant",
                "passed",
                "execution_time_ms",
                "error_type",
                "error_message",
            ],
            rows=serialized,
        )

    def get_execution_results(
        self,
        model_name: Optional[str] = None,
        benchmark_name: Optional[str] = None,
    ) -> list[TaskExecutionResult]:
        """Read downstream SE task execution records from disk."""
        all_execs = self._read_jsonl(self.EXECUTIONS_JSONL, TaskExecutionResult.from_dict)
        out: list[TaskExecutionResult] = []
        for res in all_execs:
            if model_name is not None and res.model_name != model_name:
                continue
            if benchmark_name is not None and res.benchmark_name != benchmark_name:
                continue
            out.append(res)
        return out

    def count_summary(self) -> dict[str, int]:
        """Return persisted entity counts across all four collections."""
        return {
            "samples": len(self._read_jsonl(self.SAMPLES_JSONL, BenchmarkSample.from_dict)),
            "perturbed_pairs": len(
                self._read_jsonl(self.PAIRS_JSONL, PerturbedSamplePair.from_dict)
            ),
            "probe_scores": len(
                self._read_jsonl(self.SCORES_JSONL, ProbeScoreRecord.from_dict)
            ),
            "execution_results": len(
                self._read_jsonl(self.EXECUTIONS_JSONL, TaskExecutionResult.from_dict)
            ),
        }

    def clear(self) -> None:
        """Remove all managed `.jsonl` and `.csv` store files in `root_dir`."""
        for fname in (
            self.SAMPLES_JSONL,
            self.PAIRS_JSONL,
            self.SCORES_JSONL,
            self.SCORES_CSV,
            self.EXECUTIONS_JSONL,
            self.EXECUTIONS_CSV,
        ):
            target = self._root_dir / fname
            if target.exists():
                target.unlink()
