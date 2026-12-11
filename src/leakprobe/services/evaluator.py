"""
Statistical Leakage Evaluation & Cross-Model Analytics Service (`LeakageAnalyticsService`).

Implements tie-safe ROC/AUROC, LessLeak-Bench RQ4 Top-k Detection Accuracy curves,
FPR@95%TPR, best-F1 classification metrics, two-sided Mann-Whitney U tests (alpha = 0.05),
Cliff's delta non-parametric effect sizes, Spearman complexity-confounder correlations,
and Original-vs.-Perturbed Pass@1 drop quantification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy import stats  # type: ignore[import-untyped]

from leakprobe.domain.entities import ProbeScoreRecord
from leakprobe.persistence.repository import LeakageRepository


@dataclass(frozen=True)
class ProbeMetricDefinition:
    """Metadata describing a probe attribute on `ProbeScoreRecord` and its score orientation."""

    field_name: str
    display_name: str
    higher_is_leaked: bool


PROBE_DEFINITIONS: tuple[ProbeMetricDefinition, ...] = (
    ProbeMetricDefinition("perplexity", "Perplexity (PPL)", higher_is_leaked=False),
    ProbeMetricDefinition("zlib_ratio", "Zlib-Normalized Likelihood", higher_is_leaked=True),
    ProbeMetricDefinition("min_k_20", "Min-K% Prob (K=20%)", higher_is_leaked=True),
    ProbeMetricDefinition("min_k_plus_plus", "Min-K%++ (K=20%)", higher_is_leaked=True),
    ProbeMetricDefinition(
        "ast_delta_min_k", "AST-Delta-MinK (Ours)", higher_is_leaked=True
    ),
    ProbeMetricDefinition(
        "ast_delta_min_k_pp", "AST-Delta-MinK++ (Ours)", higher_is_leaked=True
    ),
    ProbeMetricDefinition(
        "ast_likelihood_ratio", "AST Log-Likelihood Ratio", higher_is_leaked=True
    ),
    ProbeMetricDefinition("prefix_exact_sim", "Prefix Completion Recall", higher_is_leaked=True),
    ProbeMetricDefinition("cdd_peakedness", "CDD Output Peakedness", higher_is_leaked=True),
    ProbeMetricDefinition("codec_score", "CoDeC Context Disruption", higher_is_leaked=True),
)

PROBE_MAP: dict[str, ProbeMetricDefinition] = {d.field_name: d for d in PROBE_DEFINITIONS}


@dataclass
class ProbeDetectionMetrics:
    """Comprehensive evaluation results for a single black-box leakage probe."""

    model_name: str
    benchmark_name: str
    probe_field: str
    probe_display_name: str
    num_samples: int
    num_leaked: int
    num_clean: int
    auroc: float
    fpr_at_95_tpr: float
    best_f1: float
    best_accuracy: float
    topk_accuracy: dict[int, float]
    mann_whitney_p: float
    cliffs_delta: float
    effect_magnitude: str
    complexity_spearman_rho: float
    complexity_spearman_p: float
    fpr_curve: np.ndarray
    tpr_curve: np.ndarray


@dataclass
class ModelExposureSummary:
    """Cross-benchmark confidential leakage comparison for a closed-corpus LLM (Stage B)."""

    model_name: str
    probe_field: str
    leaked_benchmark: str
    clean_benchmark: str
    mean_leaked_score: float
    mean_clean_score: float
    auroc_leaked_vs_clean: float
    mann_whitney_p: float
    cliffs_delta: float
    effect_magnitude: str
    significant_at_005: bool


@dataclass
class PassAt1DropSummary:
    """Downstream SE functional accuracy comparison between Original and Perturbed tasks."""

    model_name: str
    benchmark_name: str
    num_tasks: int
    pass_at_1_original: float
    pass_at_1_perturbed: float
    absolute_drop: float
    relative_drop_pct: float


# ----------------------------------------------------------------------
# Pure statistical functions
# ----------------------------------------------------------------------


def orient_probe_scores(
    records: Sequence[ProbeScoreRecord],
    probe_field: str,
) -> tuple[list[ProbeScoreRecord], np.ndarray]:
    """
    Extract valid finite scores for `probe_field`, oriented so **higher = more likely leaked**.
    """
    if probe_field not in PROBE_MAP:
        raise ValueError(f"Unknown probe_field {probe_field!r}. Valid: {list(PROBE_MAP)}")
    defn = PROBE_MAP[probe_field]

    valid_records: list[ProbeScoreRecord] = []
    values: list[float] = []
    for rec in records:
        raw_val = getattr(rec, probe_field, None)
        if raw_val is None or not np.isfinite(float(raw_val)):
            continue
        val = float(raw_val)
        oriented = val if defn.higher_is_leaked else -val
        valid_records.append(rec)
        values.append(oriented)

    return valid_records, np.asarray(values, dtype=np.float64)


def compute_roc_curve_and_auroc(
    labels: Sequence[bool],
    oriented_scores: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Compute tie-exact ROC curve `(fpr, tpr)`, trapezoidal `AUROC`, and `FPR@95%TPR`.

    Groups identical score thresholds together so tied predictions produce deterministic,
    order-invariant diagonal segments rather than artificial staircase artifacts.
    """
    y_true = np.asarray(labels, dtype=bool)
    scores = np.asarray(oriented_scores, dtype=np.float64)

    if y_true.size == 0 or y_true.size != scores.size:
        raise ValueError("labels and oriented_scores must be non-empty and equal length.")

    n_pos = int(np.sum(y_true))
    n_neg = int(y_true.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), 0.5, 1.0

    # Sort descending by oriented score
    desc_idx = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[desc_idx]
    sorted_labels = y_true[desc_idx]

    # Identify indices where distinct score groups end
    distinct_mask = np.r_[np.diff(sorted_scores) != 0.0, True]
    threshold_ends = np.flatnonzero(distinct_mask)

    cum_tp = np.cumsum(sorted_labels)[threshold_ends]
    cum_fp = (1 + threshold_ends) - cum_tp

    tpr = np.r_[0.0, cum_tp / n_pos]
    fpr = np.r_[0.0, cum_fp / n_neg]

    auroc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))

    # Linear interpolation of FPR at TPR = 0.95
    target_tpr = 0.95
    above = np.flatnonzero(tpr >= target_tpr)
    if above.size == 0:
        fpr_at_95 = 1.0
    else:
        idx = int(above[0])
        if idx == 0 or tpr[idx] == tpr[idx - 1]:
            fpr_at_95 = float(fpr[idx])
        else:
            weight = (target_tpr - tpr[idx - 1]) / (tpr[idx] - tpr[idx - 1])
            fpr_at_95 = float(fpr[idx - 1] + weight * (fpr[idx] - fpr[idx - 1]))

    return fpr, tpr, auroc, fpr_at_95


def compute_best_f1_and_accuracy(
    labels: Sequence[bool],
    oriented_scores: Sequence[float],
) -> tuple[float, float]:
    """Compute maximum F1 and balanced/overall accuracy across candidate thresholds."""
    y_true = np.asarray(labels, dtype=bool)
    scores = np.asarray(oriented_scores, dtype=np.float64)
    n_total = y_true.size
    n_pos = int(np.sum(y_true))
    if n_total == 0 or n_pos == 0:
        return 0.0, 0.0

    unique_thresholds = np.unique(scores)
    best_f1 = 0.0
    best_acc = 0.0
    for thresh in unique_thresholds:
        preds = scores >= thresh
        tp = int(np.sum(preds & y_true))
        fp = int(np.sum(preds & ~y_true))
        fn = int(np.sum(~preds & y_true))
        tn = n_total - tp - fp - fn

        denom_f1 = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom_f1) if denom_f1 > 0 else 0.0
        acc = (tp + tn) / n_total
        if f1 > best_f1:
            best_f1 = f1
        if acc > best_acc:
            best_acc = acc

    return float(best_f1), float(best_acc)


def compute_topk_detection_accuracy(
    labels: Sequence[bool],
    oriented_scores: Sequence[float],
    k_values: Sequence[int] = (100, 200, 300, 400, 500, 600, 700, 800, 900, 1000),
) -> dict[int, float]:
    """
    Compute Top-$k$ Detection Accuracy (Precision@$k$) matching *LessLeak-Bench* Fig. 5 (p. 20).

    Ranks all samples in descending order of `oriented_scores` (which corresponds to ascending
    Perplexity for `PPL` and descending likelihood/contrast for all other probes) and computes
    the fraction of truly leaked samples among the top $k$ candidates.
    """
    y_true = np.asarray(labels, dtype=bool)
    scores = np.asarray(oriented_scores, dtype=np.float64)
    n_total = y_true.size
    if n_total == 0:
        return {}

    order = np.argsort(-scores, kind="mergesort")
    ranked_labels = y_true[order]

    out: dict[int, float] = {}
    for k in k_values:
        if 1 <= k <= n_total:
            out[int(k)] = float(np.mean(ranked_labels[:k]))
    return out


def interpret_cliffs_delta(delta: float) -> str:
    """Classify Cliff's delta effect size per Romano et al. (2006) thresholds."""
    abs_d = abs(delta)
    if abs_d < 0.147:
        return "negligible"
    if abs_d < 0.33:
        return "small"
    if abs_d < 0.474:
        return "medium"
    return "large"


def compute_mann_whitney_and_cliffs_delta(
    leaked_scores: Sequence[float],
    clean_scores: Sequence[float],
) -> tuple[float, float, str]:
    """
    Run two-sided Mann-Whitney U test (Yang et al., ISSTA 2026) and exact Cliff's delta.
    """
    x = np.asarray(leaked_scores, dtype=np.float64)
    y = np.asarray(clean_scores, dtype=np.float64)
    if x.size == 0 or y.size == 0:
        return 1.0, 0.0, "negligible"

    if np.all(x == x[0]) and np.all(y == y[0]) and x[0] == y[0]:
        return 1.0, 0.0, "negligible"

    res = stats.mannwhitneyu(x, y, alternative="two-sided")
    p_val = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0

    # Vectorized pairwise dominance comparison: delta = P(X > Y) - P(X < Y)
    diff = x[:, None] - y[None, :]
    n_gt = int(np.sum(diff > 0.0))
    n_lt = int(np.sum(diff < 0.0))
    delta = float((n_gt - n_lt) / (x.size * y.size))
    return p_val, delta, interpret_cliffs_delta(delta)


def compute_complexity_confounder_correlation(
    complexities: Sequence[float],
    oriented_scores: Sequence[float],
) -> tuple[float, float]:
    """
    Compute Spearman rank correlation $\\rho_s(\\Psi(x), S(x))$ diagnosing complexity confounding.

    In *LessLeak-Bench* RQ4, raw `-Perplexity` has strong negative correlation with $\\Psi(x)$
    (penalizing complex leaked solutions), whereas `AST-Delta-MinK` cancels $\\Psi(x)$!
    """
    psi = np.asarray(complexities, dtype=np.float64)
    sc = np.asarray(oriented_scores, dtype=np.float64)
    if psi.size < 3 or np.all(psi == psi[0]) or np.all(sc == sc[0]):
        return 0.0, 1.0
    corr = stats.spearmanr(psi, sc)
    rho = float(corr.statistic) if np.isfinite(corr.statistic) else 0.0
    p_val = float(corr.pvalue) if np.isfinite(corr.pvalue) else 1.0
    return rho, p_val


# ----------------------------------------------------------------------
# LeakageAnalyticsService (Repository-Backed Business Logic)
# ----------------------------------------------------------------------


class LeakageAnalyticsService:
    """
    Computes Stage A calibration metrics and Stage B cross-model audit tests from `LeakageRepository`.
    """

    def __init__(self, repository: LeakageRepository) -> None:
        self._repo = repository

    def evaluate_detection_probes(
        self,
        model_name: str,
        benchmark_name: Optional[str] = None,
        k_values: Optional[Sequence[int]] = None,
    ) -> list[ProbeDetectionMetrics]:
        """
        Evaluate all recorded black-box probes on labeled ground-truth samples (`Stage A`).
        """
        raw_records = [
            rec
            for rec in self._repo.get_probe_scores(
                model_name=model_name,
                benchmark_name=benchmark_name,
            )
            if rec.ground_truth_leaked is not None
        ]
        if not raw_records:
            return []

        n_total = len(raw_records)
        if k_values is None:
            if n_total >= 1000:
                resolved_k: list[int] = list(range(100, 1001, 100))
            else:
                step = max(1, n_total // 6)
                resolved_k = sorted({min(n_total, step * i) for i in range(1, 7) if step * i >= 1})
        else:
            resolved_k = list(k_values)

        bench_label = benchmark_name or "All-Labeled"
        metrics_list: list[ProbeDetectionMetrics] = []

        for defn in PROBE_DEFINITIONS:
            valid_recs, oriented = orient_probe_scores(raw_records, defn.field_name)
            if len(valid_recs) < 2:
                continue
            labels = [bool(r.ground_truth_leaked) for r in valid_recs]
            n_leaked = sum(1 for flag in labels if flag)
            n_clean = len(labels) - n_leaked
            if n_leaked == 0 or n_clean == 0:
                continue

            fpr, tpr, auroc, fpr95 = compute_roc_curve_and_auroc(labels, oriented)
            best_f1, best_acc = compute_best_f1_and_accuracy(labels, oriented)
            topk = compute_topk_detection_accuracy(labels, oriented, k_values=resolved_k)

            leaked_vals = oriented[np.asarray(labels, dtype=bool)]
            clean_vals = oriented[~np.asarray(labels, dtype=bool)]
            mw_p, delta, mag = compute_mann_whitney_and_cliffs_delta(leaked_vals, clean_vals)

            complexities = [r.cyclomatic_complexity for r in valid_recs]
            rho_s, rho_p = compute_complexity_confounder_correlation(complexities, oriented)

            metrics_list.append(
                ProbeDetectionMetrics(
                    model_name=model_name,
                    benchmark_name=bench_label,
                    probe_field=defn.field_name,
                    probe_display_name=defn.display_name,
                    num_samples=len(valid_recs),
                    num_leaked=n_leaked,
                    num_clean=n_clean,
                    auroc=auroc,
                    fpr_at_95_tpr=fpr95,
                    best_f1=best_f1,
                    best_accuracy=best_acc,
                    topk_accuracy=topk,
                    mann_whitney_p=mw_p,
                    cliffs_delta=delta,
                    effect_magnitude=mag,
                    complexity_spearman_rho=rho_s,
                    complexity_spearman_p=rho_p,
                    fpr_curve=fpr,
                    tpr_curve=tpr,
                )
            )

        metrics_list.sort(key=lambda m: m.auroc, reverse=True)
        return metrics_list

    def compare_models_leakage_exposure(
        self,
        model_names: Sequence[str],
        leaked_benchmark: str,
        clean_benchmark: str,
        probe_field: str = "ast_delta_min_k",
    ) -> list[ModelExposureSummary]:
        """
        Quantify confidential benchmark leakage across closed-corpus LLMs (`Stage B`).

        Contrasts prompt-extracted probe distributions on a pre-cutoff contaminated benchmark
        (e.g., `QuixBugs` or `HumanEval`) against a strictly clean post-cutoff benchmark
        (e.g., `SWE-bench-Live` or `BigCodeBench-Hard`) for each model.
        """
        summaries: list[ModelExposureSummary] = []
        for model in model_names:
            leaked_recs = self._repo.get_probe_scores(
                model_name=model,
                benchmark_name=leaked_benchmark,
            )
            clean_recs = self._repo.get_probe_scores(
                model_name=model,
                benchmark_name=clean_benchmark,
            )
            _, leaked_sc = orient_probe_scores(leaked_recs, probe_field)
            _, clean_sc = orient_probe_scores(clean_recs, probe_field)
            if leaked_sc.size == 0 or clean_sc.size == 0:
                continue

            combined_labels = [True] * int(leaked_sc.size) + [False] * int(clean_sc.size)
            combined_scores = np.concatenate([leaked_sc, clean_sc])
            _, _, auroc, _ = compute_roc_curve_and_auroc(combined_labels, combined_scores)
            mw_p, delta, mag = compute_mann_whitney_and_cliffs_delta(leaked_sc, clean_sc)

            summaries.append(
                ModelExposureSummary(
                    model_name=model,
                    probe_field=probe_field,
                    leaked_benchmark=leaked_benchmark,
                    clean_benchmark=clean_benchmark,
                    mean_leaked_score=float(np.mean(leaked_sc)),
                    mean_clean_score=float(np.mean(clean_sc)),
                    auroc_leaked_vs_clean=auroc,
                    mann_whitney_p=mw_p,
                    cliffs_delta=delta,
                    effect_magnitude=mag,
                    significant_at_005=bool(mw_p < 0.05 and delta > 0.0),
                )
            )
        return summaries

    def summarize_pass_at_1_inflation(
        self,
        model_name: Optional[str] = None,
        benchmark_name: Optional[str] = None,
    ) -> list[PassAt1DropSummary]:
        """
        Compute functional `Pass@1` accuracy on Original vs. AST-Perturbed tasks per `(model, benchmark)`.
        """
        exec_records = self._repo.get_execution_results(
            model_name=model_name,
            benchmark_name=benchmark_name,
        )
        grouped: dict[tuple[str, str], dict[str, dict[str, bool]]] = {}
        for rec in exec_records:
            key = (rec.model_name, rec.benchmark_name)
            grouped.setdefault(key, {}).setdefault(rec.sample_id, {})[rec.variant] = rec.passed

        summaries: list[PassAt1DropSummary] = []
        for (m_name, b_name), by_sample in sorted(grouped.items()):
            paired = [
                (flags["original"], flags["perturbed"])
                for flags in by_sample.values()
                if "original" in flags and "perturbed" in flags
            ]
            if not paired:
                continue
            orig_rate = float(np.mean([1.0 if o else 0.0 for o, _ in paired]))
            pert_rate = float(np.mean([1.0 if p else 0.0 for _, p in paired]))
            abs_drop = orig_rate - pert_rate
            rel_drop = (abs_drop / orig_rate * 100.0) if orig_rate > 1e-9 else 0.0
            summaries.append(
                PassAt1DropSummary(
                    model_name=m_name,
                    benchmark_name=b_name,
                    num_tasks=len(paired),
                    pass_at_1_original=orig_rate,
                    pass_at_1_perturbed=pert_rate,
                    absolute_drop=abs_drop,
                    relative_drop_pct=rel_drop,
                )
            )
        return summaries


# ----------------------------------------------------------------------
# Clean Markdown & LaTeX Table Exporters
# ----------------------------------------------------------------------


def format_detection_metrics_markdown(metrics: Sequence[ProbeDetectionMetrics]) -> str:
    """Render `ProbeDetectionMetrics` as a GitHub-flavored Markdown comparison table."""
    if not metrics:
        return "_No detection metrics available._"
    lines = [
        "| Probe | AUROC | FPR@95%TPR | Best F1 | Best Acc | Cliff's δ | p-value | Complexity ρ_s |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in metrics:
        lines.append(
            f"| **{m.probe_display_name}** | {m.auroc:.3f} | {m.fpr_at_95_tpr:.3f} | "
            f"{m.best_f1:.3f} | {m.best_accuracy:.3f} | {m.cliffs_delta:+.3f} ({m.effect_magnitude}) | "
            f"{m.mann_whitney_p:.2e} | {m.complexity_spearman_rho:+.3f} |"
        )
    return "\n".join(lines)


def format_detection_metrics_latex(metrics: Sequence[ProbeDetectionMetrics]) -> str:
    """Render `ProbeDetectionMetrics` as a `booktabs` LaTeX table ready for future paper export."""
    rows = [
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Probe & AUROC $\uparrow$ & FPR@95 $\downarrow$ & Best F1 $\uparrow$"
        r" & Cliff's $\delta$ & $p$-value & $\rho_s(\Psi)$ \\",
        r"\midrule",
    ]
    for m in metrics:
        safe_name = m.probe_display_name.replace("%", r"\%")
        rows.append(
            f"{safe_name} & {m.auroc:.3f} & {m.fpr_at_95_tpr:.3f} & {m.best_f1:.3f} & "
            f"{m.cliffs_delta:+.3f} & {m.mann_whitney_p:.2e} & {m.complexity_spearman_rho:+.3f} \\\\"
        )
    rows.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(rows)
