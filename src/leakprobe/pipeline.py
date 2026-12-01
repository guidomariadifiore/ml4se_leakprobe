"""
End-to-End Application Orchestrator (`LeakProbeOrchestrator`).

Wires together Dataset Ingestion, Complexity-Preserving AST Perturbation, Black-Box
Prompt Probing, Subprocess Functional Evaluation, and Statistical Analytics purely
through the abstract `LeakageRepository` interface.

Guarantees ML4SE (DT1052) Section 2 compliance: passing `InMemoryLeakageRepository`
or `FileSystemLeakageRepository` executes the exact same business-logic code path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from leakprobe.config import ProbeConfig
from leakprobe.domain.entities import PerturbedSamplePair, ProbeScoreRecord, TaskExecutionResult
from leakprobe.models.llm_backends import LLMBackend
from leakprobe.persistence.repository import LeakageRepository
from leakprobe.services.ast_perturbation import ASTPerturbationService
from leakprobe.services.dataset_loader import DatasetIngestionService
from leakprobe.services.evaluator import (
    LeakageAnalyticsService,
    ModelExposureSummary,
    PassAt1DropSummary,
    ProbeDetectionMetrics,
)
from leakprobe.services.execution_sandbox import TaskExecutionService
from leakprobe.services.probes import BlackBoxProbeEngine


@dataclass
class AuditRunSummary:
    """Structured output returned by a full Stage A or Stage B pipeline run."""

    model_name: str
    benchmark_name: str
    perturbed_pairs: list[PerturbedSamplePair]
    probe_scores: list[ProbeScoreRecord]
    detection_metrics: list[ProbeDetectionMetrics]
    execution_results: list[TaskExecutionResult]
    pass_at_1_summaries: list[PassAt1DropSummary]


class LeakProbeOrchestrator:
    """Storage-agnostic facade coordinating all LeakProbe business-logic services."""

    def __init__(
        self,
        repository: LeakageRepository,
        probe_config: ProbeConfig = ProbeConfig(),
    ) -> None:
        self.repository = repository
        self.probe_config = probe_config
        self.datasets = DatasetIngestionService(repository, random_seed=probe_config.random_seed)
        self.perturbation = ASTPerturbationService(
            repository,
            target_perturbation_ratio=probe_config.target_perturbation_ratio,
        )
        self.probes = BlackBoxProbeEngine(repository, config=probe_config)
        self.sandbox = TaskExecutionService(
            repository,
            timeout_sec=probe_config.execution_timeout_sec,
        )
        self.analytics = LeakageAnalyticsService(repository)

    def run_benchmark_audit(
        self,
        backend: LLMBackend,
        benchmark_name: str,
        include_sampling_probes: bool = True,
        include_codec_probe: bool = True,
        run_pass_at_1: bool = False,
        skip_existing_scores: bool = True,
    ) -> AuditRunSummary:
        """
        Execute AST twin generation, black-box probing, optional Pass@1, and evaluation.
        """
        pairs = self.perturbation.generate_and_persist_twins(benchmark_name=benchmark_name)
        scores = self.probes.run_probes_for_model(
            backend=backend,
            benchmark_name=benchmark_name,
            include_sampling_probes=include_sampling_probes,
            include_codec_probe=include_codec_probe,
            skip_existing=skip_existing_scores,
        )
        det_metrics = self.analytics.evaluate_detection_probes(
            model_name=backend.model_name,
            benchmark_name=benchmark_name,
        )

        exec_results: list[TaskExecutionResult] = []
        pass_summaries: list[PassAt1DropSummary] = []
        if run_pass_at_1:
            exec_results = self.sandbox.evaluate_model_pass_at_1(
                backend=backend,
                benchmark_name=benchmark_name,
            )
            pass_summaries = self.analytics.summarize_pass_at_1_inflation(
                model_name=backend.model_name,
                benchmark_name=benchmark_name,
            )

        return AuditRunSummary(
            model_name=backend.model_name,
            benchmark_name=benchmark_name,
            perturbed_pairs=pairs,
            probe_scores=scores,
            detection_metrics=det_metrics,
            execution_results=exec_results,
            pass_at_1_summaries=pass_summaries,
        )

    def compare_multi_llm_exposure(
        self,
        model_names: Sequence[str],
        leaked_benchmark: str,
        clean_benchmark: str,
        probe_field: str = "ast_delta_min_k",
    ) -> list[ModelExposureSummary]:
        """Compare confidential leakage signals across `Llama`, `gpt-oss-20B`, `Qwen`, `Mistral`."""
        return self.analytics.compare_models_leakage_exposure(
            model_names=model_names,
            leaked_benchmark=leaked_benchmark,
            clean_benchmark=clean_benchmark,
            probe_field=probe_field,
        )
