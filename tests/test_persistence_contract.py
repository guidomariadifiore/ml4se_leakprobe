"""
Persistence Contract & Section 2 Architecture Compliance Tests.

Proves that `InMemoryLeakageRepository` and `FileSystemLeakageRepository` satisfy the
exact same `LeakageRepository` contract and produce 100% identical outputs when injected
into `LeakProbeOrchestrator` without changing a single line of business logic.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from leakprobe.config import ProbeConfig
from leakprobe.domain.entities import (
    BenchmarkSample,
    PerturbedSamplePair,
    ProbeScoreRecord,
    TaskExecutionResult,
)
from leakprobe.models.llm_backends import SimulatedLLMBackend
from leakprobe.persistence.factory import create_repository
from leakprobe.persistence.file_repository import FileSystemLeakageRepository
from leakprobe.persistence.repository import LeakageRepository
from leakprobe.pipeline import LeakProbeOrchestrator


def test_crud_upsert_and_filtering_parity(any_repo: LeakageRepository) -> None:
    """Verify idempotent upserts, filters, counts, and clear() on both backends."""
    s1 = BenchmarkSample(
        sample_id="b1::1",
        benchmark_name="BenchA",
        language="Python",
        task_type="code_generation",
        prompt_text="def f(x):",
        canonical_code="def f(x):\n    return x + 1\n",
        ground_truth_leaked=True,
        cyclomatic_complexity=1.0,
        metadata={"tag": "v1"},
    )
    s2 = BenchmarkSample(
        sample_id="b2::1",
        benchmark_name="BenchB",
        language="Java",
        task_type="clone_detection",
        prompt_text="int g(int x)",
        canonical_code="int g(int x) { return x; }",
        ground_truth_leaked=False,
        cyclomatic_complexity=1.0,
    )
    any_repo.save_samples([s1, s2])
    assert any_repo.count_summary()["samples"] == 2
    assert len(any_repo.get_samples(benchmark_name="BenchA")) == 1
    assert len(any_repo.get_samples(language="java")) == 1
    assert any_repo.get_sample_by_id("b1::1") == s1
    assert any_repo.get_sample_by_id("nonexistent") is None

    # Upsert update on existing sample_id must not duplicate
    s1_updated = BenchmarkSample(
        sample_id="b1::1",
        benchmark_name="BenchA",
        language="Python",
        task_type="code_generation",
        prompt_text="def f(x):",
        canonical_code="def f(x):\n    return x + 2\n",
        ground_truth_leaked=False,
        cyclomatic_complexity=2.0,
        metadata={"tag": "v2"},
    )
    any_repo.save_samples([s1_updated])
    assert any_repo.count_summary()["samples"] == 2
    fetched = any_repo.get_sample_by_id("b1::1")
    assert fetched is not None
    assert fetched.ground_truth_leaked is False
    assert fetched.metadata["tag"] == "v2"

    # Perturbed pair round-trip
    pair = PerturbedSamplePair(
        sample_id="b1::1",
        benchmark_name="BenchA",
        language="python",
        original_code="x = 1",
        perturbed_code="coord_x = 1",
        perturbation_ratio=1.0,
        orig_complexity=1.0,
        pert_complexity=1.0,
        num_identifiers_total=1,
        num_identifiers_renamed=1,
        identifier_mapping={"x": "coord_x"},
    )
    any_repo.save_perturbed_pairs([pair])
    assert any_repo.get_perturbed_pairs()["b1::1"] == pair

    # ProbeScoreRecord round-trip including None optional fields and float fields
    score = ProbeScoreRecord(
        sample_id="b1::1",
        benchmark_name="BenchA",
        model_name="llama",
        perplexity=3.25,
        zlib_ratio=-0.42,
        min_k_20=-1.8,
        min_k_plus_plus=-0.9,
        ast_delta_min_k=0.65,
        cdd_peakedness=None,
        codec_score=0.12,
        num_tokens=12,
        ground_truth_leaked=True,
    )
    any_repo.save_probe_scores([score])
    assert any_repo.get_probe_scores(model_name="llama") == [score]
    assert any_repo.get_probe_scores(model_name="qwen") == []

    # Execution result round-trip
    exec_res = TaskExecutionResult(
        sample_id="b1::1",
        benchmark_name="BenchA",
        model_name="llama",
        variant="original",
        passed=True,
        generated_code="def f(x):\n    return x + 2\n",
        execution_time_ms=15.5,
    )
    any_repo.save_execution_results([exec_res])
    assert any_repo.get_execution_results(model_name="llama") == [exec_res]

    any_repo.clear()
    assert any_repo.count_summary() == {
        "samples": 0,
        "perturbed_pairs": 0,
        "probe_scores": 0,
        "execution_results": 0,
    }


def test_mutation_isolation(any_repo: LeakageRepository) -> None:
    """Mutating caller-side objects after save/get must never mutate repository state."""
    meta = {"nested": [1, 2]}
    sample = BenchmarkSample(
        sample_id="iso::1",
        benchmark_name="BenchIso",
        language="python",
        task_type="code_generation",
        prompt_text="p",
        canonical_code="x = 1",
        metadata=meta,
    )
    any_repo.save_samples([sample])
    meta["nested"].append(999)
    sample.canonical_code = "MUTATED"

    read_1 = any_repo.get_sample_by_id("iso::1")
    assert read_1 is not None
    assert read_1.canonical_code == "x = 1"
    assert read_1.metadata["nested"] == [1, 2]

    read_1.metadata["nested"].append(888)
    read_2 = any_repo.get_sample_by_id("iso::1")
    assert read_2 is not None
    assert read_2.metadata["nested"] == [1, 2]


def test_filesystem_session_reload_and_corruption_detection(tmp_path: Path) -> None:
    """Simulate Colab disconnect/reconnect by opening a new FileSystemLeakageRepository."""
    store_dir = tmp_path / "colab_ckpt"
    repo_session_1 = FileSystemLeakageRepository(store_dir)
    repo_session_1.save_samples(
        [
            BenchmarkSample(
                sample_id="ckpt::1",
                benchmark_name="QuixBugs",
                language="python",
                task_type="program_repair",
                prompt_text="bug",
                canonical_code="fix",
                ground_truth_leaked=True,
            )
        ]
    )

    # Re-open in a brand-new repository instance pointing to the same directory
    repo_session_2 = FileSystemLeakageRepository(store_dir)
    recovered = repo_session_2.get_samples()
    assert len(recovered) == 1
    assert recovered[0].sample_id == "ckpt::1"
    assert recovered[0].ground_truth_leaked is True

    # Corrupt JSONL line must raise a clear ValueError rather than failing silently
    jsonl_file = store_dir / FileSystemLeakageRepository.SAMPLES_JSONL
    with jsonl_file.open("a", encoding="utf-8") as fh:
        fh.write("{corrupted_json_line\n")
    with pytest.raises(ValueError, match="Corrupted JSONL record"):
        repo_session_2.get_samples()


def test_entity_validation_errors() -> None:
    """Domain entities and factory must reject empty IDs or invalid modes."""
    with pytest.raises(ValueError):
        BenchmarkSample(
            sample_id="   ",
            benchmark_name="B",
            language="python",
            task_type="t",
            prompt_text="p",
            canonical_code="c",
        )
    with pytest.raises(ValueError):
        TaskExecutionResult(
            sample_id="s1",
            benchmark_name="B",
            model_name="m1",
            variant="invalid_variant",  # type: ignore[arg-type]
            passed=False,
            generated_code="",
        )
    with pytest.raises(ValueError):
        create_repository(mode="sqlite")  # type: ignore[arg-type]


def test_end_to_end_business_logic_identical_across_memory_and_file(tmp_path: Path) -> None:
    """
    Core DT1052 Section 2 Proof: Running the full LeakProbeOrchestrator over RAM vs. Disk
    produces 100% identical AST twins, probe scores, AUROCs, and Pass@1 summaries.
    """
    cfg = ProbeConfig(cdd_num_samples=3, execution_timeout_sec=3.0)
    mem_repo = create_repository("memory")
    file_repo = create_repository("file", storage_dir=tmp_path / "e2e_store")

    mem_orch = LeakProbeOrchestrator(mem_repo, probe_config=cfg)
    file_orch = LeakProbeOrchestrator(file_repo, probe_config=cfg)

    mem_samples = mem_orch.datasets.ingest_builtin_seed_suite("ParityBench")
    file_samples = file_orch.datasets.ingest_builtin_seed_suite("ParityBench")
    assert mem_samples == file_samples

    mem_llm = SimulatedLLMBackend("llama", memorized_samples=mem_samples, seed=42)
    file_llm = SimulatedLLMBackend("llama", memorized_samples=file_samples, seed=42)

    mem_summary = mem_orch.run_benchmark_audit(
        backend=mem_llm,
        benchmark_name="ParityBench",
        run_pass_at_1=True,
    )
    file_summary = file_orch.run_benchmark_audit(
        backend=file_llm,
        benchmark_name="ParityBench",
        run_pass_at_1=True,
    )

    assert mem_summary.perturbed_pairs == file_summary.perturbed_pairs
    assert mem_summary.probe_scores == file_summary.probe_scores
    assert mem_summary.pass_at_1_summaries == file_summary.pass_at_1_summaries

    assert len(mem_summary.detection_metrics) == len(file_summary.detection_metrics)
    for m_met, f_met in zip(mem_summary.detection_metrics, file_summary.detection_metrics):
        assert m_met.probe_field == f_met.probe_field
        assert np.isclose(m_met.auroc, f_met.auroc)
        assert np.isclose(m_met.cliffs_delta, f_met.cliffs_delta)
        assert m_met.topk_accuracy == f_met.topk_accuracy
