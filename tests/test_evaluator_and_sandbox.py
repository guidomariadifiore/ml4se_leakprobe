"""
Tests for Statistical Evaluator, Subprocess Sandbox, Visualizations & Multi-Model Audit.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from leakprobe.config import ProbeConfig
from leakprobe.models.llm_backends import create_llm_backend
from leakprobe.persistence.memory_repository import InMemoryLeakageRepository
from leakprobe.pipeline import LeakProbeOrchestrator
from leakprobe.services.evaluator import (
    compute_mann_whitney_and_cliffs_delta,
    compute_roc_curve_and_auroc,
    compute_topk_detection_accuracy,
    format_detection_metrics_latex,
    format_detection_metrics_markdown,
)
from leakprobe.services.execution_sandbox import run_python_code_with_tests
from leakprobe.visualization.plots import (
    plot_complexity_confounder_diagnostics,
    plot_lessleak_topk_accuracy,
    plot_multi_model_audit_summary,
    plot_roc_curves,
    plot_stage_b_probe_comparison,
)


def test_roc_tie_handling_and_statistical_tests() -> None:
    """Verify AUROC tie invariance, degenerate classes, Top-k, and Cliff's delta."""
    # Perfect separation -> AUROC = 1.0, FPR@95%TPR = 0.0
    _, _, auroc_perf, fpr95_perf = compute_roc_curve_and_auroc(
        [True, True, False, False],
        [0.9, 0.8, 0.2, 0.1],
    )
    assert np.isclose(auroc_perf, 1.0)
    assert np.isclose(fpr95_perf, 0.0)

    # All identical tied scores -> exact diagonal AUROC = 0.5 regardless of label ordering!
    _, _, auroc_tie_a, _ = compute_roc_curve_and_auroc(
        [True, True, False, False],
        [0.5, 0.5, 0.5, 0.5],
    )
    _, _, auroc_tie_b, _ = compute_roc_curve_and_auroc(
        [False, False, True, True],
        [0.5, 0.5, 0.5, 0.5],
    )
    assert np.isclose(auroc_tie_a, 0.5)
    assert np.isclose(auroc_tie_b, 0.5)

    # Single-class degenerate input -> safe 0.5 fallback
    _, _, auroc_deg, _ = compute_roc_curve_and_auroc([True, True], [0.2, 0.9])
    assert auroc_deg == 0.5

    topk = compute_topk_detection_accuracy(
        [True, False, True, False],
        [10.0, 9.0, 8.0, 1.0],
        k_values=[1, 2, 4],
    )
    assert topk[1] == 1.0 and topk[2] == 0.5 and topk[4] == 0.5

    p_val, delta, mag = compute_mann_whitney_and_cliffs_delta(
        [10.0, 11.0, 12.0, 13.0],
        [1.0, 2.0, 3.0, 4.0],
    )
    assert p_val < 0.05
    assert np.isclose(delta, 1.0)
    assert mag == "large"

    # Constant all-zero / all-tied scores (e.g., skipped probe) must never return NaN
    p_const, d_const, mag_const = compute_mann_whitney_and_cliffs_delta(
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    )
    assert np.isfinite(p_const) and p_const == 1.0
    assert d_const == 0.0
    assert mag_const == "negligible"


def test_subprocess_sandbox_catches_infinite_loops_and_body_completions() -> None:
    """Verify timeout isolation on `while True:` and body-only completion assembly."""
    # 1. Body-only completion for HumanEval style prompt
    passed, _, err, _ = run_python_code_with_tests(
        candidate_code="    return a + b\n",
        prompt_header="def add_vals(a: int, b: int) -> int:\n",
        test_code="assert add_vals(2, 3) == 5\n",
        entry_point="add_vals",
        timeout_sec=2.0,
    )
    assert passed is True and err is None

    # 2. Infinite loop (like buggy QuixBugs bitcount) MUST time out cleanly without hanging
    passed_inf, elapsed_ms, err_inf, _ = run_python_code_with_tests(
        candidate_code="def hang(n):\n    while True:\n        pass\n",
        test_code="hang(1)\n",
        entry_point="hang",
        timeout_sec=0.5,
    )
    assert passed_inf is False
    assert err_inf == "TimeoutError"
    assert elapsed_ms >= 400.0


def test_ast_delta_mink_beats_vanilla_perplexity_and_renders_all_plots(tmp_path: Path) -> None:
    """
    Verify our core scientific thesis on the complexity-confounded suite and render all 4 charts.
    """
    repo = InMemoryLeakageRepository()
    orch = LeakProbeOrchestrator(repo, probe_config=ProbeConfig(cdd_num_samples=3))
    seed_samples = orch.datasets.ingest_builtin_seed_suite("StageA_Calib")

    starcoder = create_llm_backend("starcoder-7b", mode="simulated", memorized_samples=seed_samples)
    summary = orch.run_benchmark_audit(
        backend=starcoder,
        benchmark_name="StageA_Calib",
        run_pass_at_1=True,
    )

    by_probe = {m.probe_field: m for m in summary.detection_metrics}
    assert by_probe["ast_delta_min_k"].auroc > by_probe["perplexity"].auroc
    assert by_probe["ast_delta_min_k"].auroc >= 0.90

    md_table = format_detection_metrics_markdown(summary.detection_metrics)
    tex_table = format_detection_metrics_latex(summary.detection_metrics)
    assert "AST-Delta-MinK" in md_table
    assert r"\toprule" in tex_table

    # Stage B multi-model audit across all 4 mandatory Project 6 models
    orch.datasets.ingest_quixbugs_python(
        raw_rows_override=[
            {
                "name": f"bug_{i}",
                "buggy_program": f"def bug_{i}(n):\n    val = n\n    return val - 1\n",
                "docstring": '"""Repair"""',
                "solution": f"def bug_{i}(n):\n    val = n\n    if val > 0:\n        return val + 1\n    return 0\n",
                "tests": f"assert bug_{i}(2) == 3\n",
            }
            for i in range(6)
        ]
    )
    orch.datasets.ingest_bigcodebench_hard(
        raw_rows_override=[
            {
                "task_id": f"BigCodeBench/{i}",
                "complete_prompt": f"def task_func_{i}(items):\n",
                "code_prompt": f"def task_func_{i}(items):\n",
                "canonical_solution": f"    count = len(items)\n    return count * 2\n",
                "test": f"assert task_func_{i}([1, 2]) == 4\n",
                "entry_point": f"task_func_{i}",
            }
            for i in range(6)
        ]
    )
    all_stored = repo.get_samples()
    project6_models = ["llama", "gpt-oss-20b", "qwen", "mistral"]
    for m_key in project6_models:
        llm = create_llm_backend(m_key, mode="simulated", memorized_samples=all_stored)
        orch.run_benchmark_audit(llm, benchmark_name="QuixBugs", run_pass_at_1=True)
        orch.run_benchmark_audit(llm, benchmark_name="BigCodeBench-Hard", run_pass_at_1=False)

    exposures = orch.compare_multi_llm_exposure(
        model_names=project6_models,
        leaked_benchmark="QuixBugs",
        clean_benchmark="BigCodeBench-Hard",
    )
    assert len(exposures) == 4
    assert all(e.auroc_leaked_vs_clean > 0.75 for e in exposures)

    pass_drops = orch.analytics.summarize_pass_at_1_inflation(benchmark_name="QuixBugs")
    assert len(pass_drops) == 4

    # Verify all 5 visualizations write valid PNGs cleanly
    p1 = tmp_path / "roc.png"
    p2 = tmp_path / "topk.png"
    p3 = tmp_path / "complexity.png"
    p4 = tmp_path / "multimodel.png"
    p5 = tmp_path / "stage_b_compare.png"
    p5_empty = tmp_path / "stage_b_compare_empty.png"
    fig1 = plot_roc_curves(summary.detection_metrics[:6], save_path=p1)
    fig2 = plot_lessleak_topk_accuracy(summary.detection_metrics[:6], save_path=p2)
    fig3 = plot_complexity_confounder_diagnostics(summary.probe_scores, save_path=p3)
    fig4 = plot_multi_model_audit_summary(exposures, pass_drops=pass_drops, save_path=p4)
    # Right-panel Pass@1 model order must align with left-panel exposures order
    left_models = [t.get_text() for t in fig4.axes[0].get_xticklabels()]
    right_models = [t.get_text().splitlines()[0] for t in fig4.axes[1].get_xticklabels()]
    assert right_models == left_models
    fig5 = plot_stage_b_probe_comparison(
        {"perplexity": exposures, "ast_delta_min_k": exposures},
        save_path=p5,
    )
    assert "QuixBugs vs. BigCodeBench-Hard" in fig5.axes[0].get_ylabel()
    custom_exposures = [
        replace(e, leaked_benchmark="HumanEval", clean_benchmark="SWE-bench-Live")
        for e in exposures
    ]
    fig5_custom = plot_stage_b_probe_comparison({"ast_delta_min_k": custom_exposures})
    assert "HumanEval vs. SWE-bench-Live" in fig5_custom.axes[0].get_ylabel()
    fig5_empty = plot_stage_b_probe_comparison({}, save_path=p5_empty)
    plt.close(fig1)
    plt.close(fig2)
    plt.close(fig3)
    plt.close(fig4)
    plt.close(fig5)
    plt.close(fig5_custom)
    plt.close(fig5_empty)

    for png in (p1, p2, p3, p4, p5, p5_empty):
        assert png.exists() and png.stat().st_size > 5_000
