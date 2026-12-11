"""
300-DPI Visualization Generators (`matplotlib` + `seaborn`).

Produces diagnostic charts for Jupyter Lab / Google Colab notebooks and report export:
  1. ROC Curves across black-box probes (`plot_roc_curves`)
  2. Top-k Detection Accuracy reproducing & improving upon LessLeak-Bench Fig. 5 (`plot_lessleak_topk_accuracy`)
  3. Complexity Confounder Scatter (`plot_complexity_confounder_diagnostics`)
  4. Multi-LLM Confidential Exposure & Pass@1 Summary (`plot_multi_model_audit_summary`)
  5. Stage B Multi-Probe AUROC Comparison (`plot_stage_b_probe_comparison`)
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
    PROBE_MAP,
    ModelExposureSummary,
    PassAt1DropSummary,
    ProbeDetectionMetrics,
    compute_complexity_confounder_correlation,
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
    all_psi = [r.cyclomatic_complexity for r in labeled]
    all_neg_ppl = [-np.log(max(r.perplexity, 1e-6)) for r in labeled]
    all_delta_mink = [r.ast_delta_min_k for r in labeled]
    rho_ppl, _ = compute_complexity_confounder_correlation(all_psi, all_neg_ppl)
    rho_delta, _ = compute_complexity_confounder_correlation(all_psi, all_delta_mink)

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

        axes[0].scatter(psi, neg_log_ppl, label=label_txt, color=color, marker=marker, alpha=0.65, s=36)
        axes[1].scatter(psi, delta_mink, label=label_txt, color=color, marker=marker, alpha=0.65, s=36)

    use_log_x = bool(all_psi) and max(all_psi) > 50.0 and min(all_psi) >= 1.0
    x_label = (
        r"McCabe Cyclomatic Complexity $\Psi(x)$ [log scale]"
        if use_log_x
        else r"McCabe Cyclomatic Complexity $\Psi(x)$"
    )
    if use_log_x:
        axes[0].set_xscale("log")
        axes[1].set_xscale("log")

    axes[0].set_title(
        rf"Vanilla $-\log(\mathrm{{PPL}})$: Confounded by $\Psi(x)$ ($\rho_s = {rho_ppl:+.3f}$)",
        fontweight="bold",
        fontsize=10.5,
    )
    axes[0].set_xlabel(x_label)
    axes[0].set_ylabel(r"$-\log(\mathrm{Perplexity})$ [Higher = Predicted Leaked]")
    axes[0].legend(loc="lower right", fontsize=8.5)

    axes[1].axhline(0.0, color="gray", linestyle="--", linewidth=1.1)
    axes[1].set_title(
        rf"AST-Delta-MinK (Ours): Complexity-Invariant ($\rho_s = {rho_delta:+.3f}$)",
        fontweight="bold",
        fontsize=10.5,
    )
    axes[1].set_xlabel(x_label)
    axes[1].set_ylabel(r"$\mathrm{MinK}(x) - \mathrm{MinK}(\tilde{x})$ [Higher = Predicted Leaked]")
    axes[1].legend(loc="upper right", fontsize=8.5)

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
        ordered_pass_drops = list(pass_drops)
        if exposures:
            rank = {e.model_name: i for i, e in enumerate(exposures)}
            ordered_pass_drops.sort(key=lambda p: (rank.get(p.model_name, len(rank)), p.model_name))
        labels = [f"{p.model_name}\n({p.benchmark_name})" for p in ordered_pass_drops]
        x_pos = np.arange(len(labels))
        width = 0.36
        orig_vals = [p.pass_at_1_original * 100.0 for p in ordered_pass_drops]
        pert_vals = [p.pass_at_1_perturbed * 100.0 for p in ordered_pass_drops]
        bars_orig = ax_right.bar(
            x_pos - width / 2,
            orig_vals,
            width,
            label=r"Original Prompt ($x$)",
            color="#4c72b0",
        )
        bars_pert = ax_right.bar(
            x_pos + width / 2,
            pert_vals,
            width,
            label=r"Complexity-Matched Perturbed ($\tilde{x}$)",
            color="#dd8452",
        )
        for bar, val in zip(bars_orig, orig_vals):
            ax_right.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )
        for bar, val in zip(bars_pert, pert_vals):
            ax_right.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )
        ax_right.set_xticks(x_pos)
        ax_right.set_xticklabels(labels, fontsize=8.5)
        ax_right.set_ylim(0.0, 108.0)
        ax_right.set_ylabel("Functional Pass@1 (%)")
        ax_right.set_title("Original vs. Perturbed Functional Pass@1", fontweight="bold")
        ax_right.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")
    return fig


def plot_stage_b_probe_comparison(
    probe_exposures: dict[str, Sequence[ModelExposureSummary]],
    save_path: Optional[str | Path] = None,
    title: str = "Stage B Multi-Probe Leakage Detection (QuixBugs vs. BigCodeBench-Hard)",
) -> plt.Figure:
    """Plot grouped AUROC bars across Project 6 LLMs for multiple Stage B black-box probes."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(10.2, 5.2), dpi=150)

    probe_keys = [k for k, vals in probe_exposures.items() if vals]
    if not probe_keys:
        ax.set_title(title, fontweight="bold")
        fig.tight_layout()
        if save_path is not None:
            out = Path(save_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=300, bbox_inches="tight")
        return fig

    model_order: list[str] = []
    first_item: Optional[ModelExposureSummary] = None
    for key in probe_keys:
        for item in probe_exposures[key]:
            if first_item is None:
                first_item = item
            if item.model_name not in model_order:
                model_order.append(item.model_name)

    x_pos = np.arange(len(model_order), dtype=np.float64)
    n_probes = len(probe_keys)
    bar_width = min(0.8 / max(1, n_probes), 0.18)
    palette = sns.color_palette("Set2", n_colors=n_probes)

    for idx, probe_key in enumerate(probe_keys):
        by_model = {item.model_name: item for item in probe_exposures[probe_key]}
        offsets = x_pos + (idx - (n_probes - 1) / 2.0) * bar_width
        vals = [by_model[m].auroc_leaked_vs_clean if m in by_model else 0.5 for m in model_order]
        label = PROBE_MAP[probe_key].display_name if probe_key in PROBE_MAP else probe_key
        bars = ax.bar(offsets, vals, width=bar_width * 0.92, label=label, color=palette[idx])
        for bar, m in zip(bars, model_order):
            item = by_model.get(m)
            if item is None:
                continue
            star = "*" if item.significant_at_005 else ""
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.014,
                f"{item.auroc_leaked_vs_clean:.2f}{star}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold" if item.significant_at_005 else "normal",
            )

    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1.2, label="Random Baseline (0.50)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(model_order, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0.0, 1.18)
    ylabel = (
        f"AUROC ({first_item.leaked_benchmark} vs. {first_item.clean_benchmark})"
        if first_item is not None
        else "AUROC (Exposed vs. Clean Control)"
    )
    ax.set_ylabel(ylabel)
    ax.set_title(title + "  (* p < 0.05)", fontweight="bold", fontsize=11)
    ax.legend(loc="upper center", ncol=3, frameon=True, fontsize=8.0)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")
    return fig
