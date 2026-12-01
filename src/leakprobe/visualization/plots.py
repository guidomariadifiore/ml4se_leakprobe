"""
300-DPI Visualization Generators (`matplotlib` + `seaborn`).

Produces diagnostic charts for Jupyter Lab / Google Colab notebooks and future report export:
  1. ROC Curves across black-box probes (`plot_roc_curves`)
  2. Top-k Detection Accuracy reproducing & improving upon LessLeak-Bench Fig. 5 (`plot_lessleak_topk_accuracy`)
  3. Complexity Confounder Scatter (`plot_complexity_confounder_diagnostics`)
  4. Multi-LLM Confidential Exposure & Pass@1 Inflation (`plot_multi_model_audit_summary`)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib
import numpy as np

# Ensure headless safety when imported in non-GUI test runners while preserving inline Colab plots
if not matplotlib.get_backend():  # pragma: no cover
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from leakprobe.domain.entities import ProbeScoreRecord
from leakprobe.services.evaluator import (
    ModelExposureSummary,
    PassAt1DropSummary,
    ProbeDetectionMetrics,
)


def plot_roc_curves(
    metrics_list: Sequence[ProbeDetectionMetrics],
    save_path: Optional[str | Path] = None,
    title: str = "Black-Box Data Leakage Detection ROC Curves",
) -> plt.Figure:
    """Plot ROC curves comparing `AST-Delta-MinK`, `Min-K%++`, and baseline `Perplexity`."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(7.5, 6.0), dpi=150)

    palette = sns.color_palette("deep", n_colors=max(1, len(metrics_list)))
    for idx, m in enumerate(metrics_list):
        lw = 2.6 if "AST-Delta" in m.probe_display_name else 1.7
        ls = "--" if m.probe_field == "perplexity" else "-"
        ax.plot(
            m.fpr_curve,
            m.tpr_curve,
            label=f"{m.probe_display_name} (AUROC = {m.auroc:.3f})",
            linewidth=lw,
            linestyle=ls,
            color=palette[idx],
        )

    ax.plot([0.0, 1.0], [0.0, 1.0], color="gray", linestyle=":", linewidth=1.2, label="Random (0.500)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR)")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")
    return fig


def plot_lessleak_topk_accuracy(
    metrics_list: Sequence[ProbeDetectionMetrics],
    save_path: Optional[str | Path] = None,
    title: str = "Top-k Leakage Detection Accuracy (LessLeak-Bench RQ4 Protocol)",
) -> plt.Figure:
    """Plot Top-k Detection Accuracy curves directly comparable to LessLeak-Bench Fig. 5."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(7.8, 5.5), dpi=150)

    palette = sns.color_palette("tab10", n_colors=max(1, len(metrics_list)))
    for idx, m in enumerate(metrics_list):
        if not m.topk_accuracy:
            continue
        ks = sorted(m.topk_accuracy.keys())
        accs = [m.topk_accuracy[k] * 100.0 for k in ks]
        marker = "o" if "AST-Delta" in m.probe_display_name else "s"
        ax.plot(
            ks,
            accs,
            marker=marker,
            markersize=5,
            linewidth=2.2 if "AST-Delta" in m.probe_display_name else 1.5,
            label=m.probe_display_name,
            color=palette[idx],
        )

    ax.axhline(50.0, color="crimson", linestyle="--", linewidth=1.2, label="Random Baseline (50%)")
    ax.set_ylim(0.0, 105.0)
    ax.set_xlabel("Top-k Ranked Candidate Samples (k)")
    ax.set_ylabel("Detection Accuracy / Precision@k (%)")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="best", frameon=True, fontsize=8.5)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")
    return fig


def plot_complexity_confounder_diagnostics(
    records: Sequence[ProbeScoreRecord],
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """
    Side-by-side scatter comparing Complexity Confounding in `-log(PPL)` vs. `AST-Delta-MinK`.

    Visually demonstrates why vanilla Perplexity fails on complex leaked algorithms and how
    subtracting the complexity-matched AST twin's score cancels $\\Psi(x)$.
    """
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=150)

    labeled = [r for r in records if r.ground_truth_leaked is not None and np.isfinite(r.perplexity)]
    for is_leaked, label_txt, color, marker in (
        (True, "Leaked (Memorized)", "#d95f02", "o"),
        (False, "Non-Leaked (Clean)", "#1b9e77", "^"),
    ):
        sub = [r for r in labeled if bool(r.ground_truth_leaked) is is_leaked]
        if not sub:
            continue
        psi = [r.cyclomatic_complexity for r in sub]
        neg_log_ppl = [-np.log(max(r.perplexity, 1e-6)) for r in sub]
        delta_mink = [r.ast_delta_min_k for r in sub]

        axes[0].scatter(psi, neg_log_ppl, label=label_txt, color=color, marker=marker, alpha=0.8, s=48)
        axes[1].scatter(psi, delta_mink, label=label_txt, color=color, marker=marker, alpha=0.8, s=48)

    axes[0].set_title("Vanilla -log(Perplexity): Confounded by Complexity", fontweight="bold")
    axes[0].set_xlabel("McCabe Cyclomatic Complexity Ψ(x)")
    axes[0].set_ylabel("-log(Perplexity) [Higher = Predicted Leaked]")
    axes[0].legend(loc="best", fontsize=8.5)

    axes[1].axhline(0.0, color="gray", linestyle="--", linewidth=1.1)
    axes[1].set_title("AST-Delta-MinK (Ours): Complexity-Invariant Separation", fontweight="bold")
    axes[1].set_xlabel("McCabe Cyclomatic Complexity Ψ(x)")
    axes[1].set_ylabel("MinK(x) - MinK(x_tilde) [Higher = Predicted Leaked]")
    axes[1].legend(loc="best", fontsize=8.5)

    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")
    return fig


def plot_multi_model_audit_summary(
    exposures: Sequence[ModelExposureSummary],
    pass_drops: Optional[Sequence[PassAt1DropSummary]] = None,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot cross-LLM confidential leakage AUROC/effect-size and Original-vs.-Perturbed Pass@1."""
    sns.set_theme(style="whitegrid", context="notebook")
    has_pass = bool(pass_drops)
    fig, axes = plt.subplots(
        1,
        2 if has_pass else 1,
        figsize=(12.0, 5.0) if has_pass else (6.8, 4.8),
        dpi=150,
    )
    ax_left = axes[0] if has_pass else axes

    if exposures:
        models = [e.model_name for e in exposures]
        aurocs = [e.auroc_leaked_vs_clean for e in exposures]
        bars = ax_left.bar(models, aurocs, color=sns.color_palette("crest", n_colors=len(models)))
        ax_left.axhline(0.5, color="gray", linestyle="--", linewidth=1.1, label="No Leakage Signal (0.50)")
        ax_left.set_ylim(0.0, 1.08)
        ax_left.set_ylabel("AUROC (Pre-Cutoff vs. Clean Control)")
        ax_left.set_title("Confidential Leakage Signal Across Project 6 LLMs", fontweight="bold")
        for bar, exp in zip(bars, exposures):
            sig_star = "*" if exp.significant_at_005 else ""
            ax_left.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.02,
                f"{exp.auroc_leaked_vs_clean:.2f}{sig_star}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax_left.legend(loc="lower right", fontsize=8.5)

    if has_pass and pass_drops:
        ax_right = axes[1]
        labels = [f"{p.model_name}\n({p.benchmark_name})" for p in pass_drops]
        x_pos = np.arange(len(labels))
        width = 0.36
        orig_vals = [p.pass_at_1_original * 100.0 for p in pass_drops]
        pert_vals = [p.pass_at_1_perturbed * 100.0 for p in pass_drops]
        ax_right.bar(x_pos - width / 2, orig_vals, width, label="Original Prompt (x)", color="#4c72b0")
        ax_right.bar(
            x_pos + width / 2,
            pert_vals,
            width,
            label="Complexity-Matched Perturbed (x_tilde)",
            color="#dd8452",
        )
        ax_right.set_xticks(x_pos)
        ax_right.set_xticklabels(labels, fontsize=8.5)
        ax_right.set_ylim(0.0, 105.0)
        ax_right.set_ylabel("Functional Pass@1 (%)")
        ax_right.set_title("Pass@1 Inflation from Memorized Identifiers", fontweight="bold")
        ax_right.legend(loc="best", fontsize=8.5)

    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")
    return fig
