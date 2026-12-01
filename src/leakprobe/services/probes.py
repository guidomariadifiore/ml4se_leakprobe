"""
Black-Box Data Leakage Probes (`BlackBoxProbeEngine`).

Implements prompt-driven membership/leakage detection probes capable of revealing
confidential benchmark memorization in closed-corpus models (`Llama`, `gpt-oss-20B`,
`Qwen`, `Mistral`) without access to pre-training corpora:

  1. `PPL` (Vanilla Perplexity — LessLeak-Bench RQ4 baseline, Zhou et al., 2025)
  2. `Zlib-Ratio` (Compression-calibrated likelihood — Carlini et al., 2021)
  3. `Min-K% Prob` (Outlier token log-likelihood — Shi et al., ICLR 2024)
  4. `Min-K%++` (Vocabulary-standardized outlier score — Zhang et al., ICLR 2025)
  5. `Prefix-Recall` (Docstring + 40%-prefix suffix similarity — Yang et al., ICSE 2024)
  6. `CDD` (Sampled output edit-distance peakedness — Dong et al., ACL 2024)
  7. `CoDeC` (In-context confidence disruption — ICLR 2026)
  8. `AST-Delta-MinK` / `AST-Delta-MinK++` / `AST-LR` (Novel Complexity-Calibrated
     Sub-Token Perturbation Contrast canceling McCabe complexity variance!)
"""

from __future__ import annotations

import math
import zlib
from typing import Optional, Sequence

import numpy as np

from leakprobe.config import ProbeConfig
from leakprobe.domain.entities import BenchmarkSample, PerturbedSamplePair, ProbeScoreRecord
from leakprobe.models.llm_backends import LLMBackend, TokenDistributionAnalysis
from leakprobe.persistence.repository import LeakageRepository
from leakprobe.services.ast_perturbation import ASTPerturbationService

_DEFAULT_CODEC_STYLE_CONTEXT = (
    "# Style reference: idiomatic modular helper function\n"
    "def compute_window_average(series: list[float], span: int) -> list[float]:\n"
    "    if span <= 0 or not series:\n"
    "        return []\n"
    "    running = sum(series[:span])\n"
    "    averages = [running / min(len(series), span)]\n"
    "    for idx in range(span, len(series)):\n"
    "        running += series[idx] - series[idx - span]\n"
    "        averages.append(running / span)\n"
    "    return averages"
)


# ----------------------------------------------------------------------
# Pure mathematical probe functions
# ----------------------------------------------------------------------


def compute_perplexity(token_log_probs: np.ndarray) -> float:
    """
    Compute causal language model Perplexity: $\\exp(-\\frac{1}{T}\\sum_{t=1}^T \\log p(x_t))$.

    Clamps exponent input to `[-50, 50]` to prevent floating-point overflow on adversarial inputs.
    """
    arr = np.asarray(token_log_probs, dtype=np.float64)
    if arr.size == 0:
        return float("inf")
    mean_nll = float(-np.mean(arr))
    clamped = min(50.0, max(-50.0, mean_nll))
    return float(math.exp(clamped))


def compute_zlib_normalized_score(text: str, token_log_probs: np.ndarray) -> float:
    """
    Compute Zlib-calibrated log-likelihood per compressed byte (Carlini et al., 2021).

    Defined as $\\frac{\\sum_{t=1}^T \\log p(x_t)}{|\\mathrm{zlib}(x)|} \\le 0$.
    Higher values (closer to 0) indicate abnormally high model likelihood relative to
    the snippet's Shannon/Lempel-Ziv information content.
    """
    arr = np.asarray(token_log_probs, dtype=np.float64)
    if arr.size == 0 or not text:
        return -10.0
    compressed_bytes = max(1, len(zlib.compress(text.encode("utf-8"))))
    total_log_lik = float(np.sum(arr))
    return float(total_log_lik / compressed_bytes)


def compute_min_k_prob(token_log_probs: np.ndarray, k_percent: float = 20.0) -> float:
    """
    Compute `Min-K% Prob` (Shi et al., ICLR 2024): mean of bottom `k%` token log-probs.

    Higher (less negative) scores indicate absence of low-probability surprise tokens,
    signaling pre-training or fine-tuning memorization.
    """
    arr = np.asarray(token_log_probs, dtype=np.float64)
    if arr.size == 0:
        return -10.0
    if not (0.0 < k_percent <= 100.0):
        raise ValueError(f"k_percent must be in (0, 100], got {k_percent}.")
    k_count = max(1, int(math.ceil(arr.size * (k_percent / 100.0))))
    bottom_k = np.partition(arr, k_count - 1)[:k_count]
    return float(np.mean(bottom_k))


def compute_min_k_plus_plus(
    token_log_probs: np.ndarray,
    expected_log_probs: np.ndarray,
    std_log_probs: np.ndarray,
    k_percent: float = 20.0,
    eps: float = 1e-6,
) -> float:
    """
    Compute `Min-K%++` (Zhang et al., ICLR 2025): bottom `k%` standardized token scores.

    At each token position $t$, standardizes $\\log p(x_t \\mid x_{<t})$ by the next-token
    distribution's mean $\\mu_t$ and standard deviation $\\sigma_t$:
        $z_t = \\frac{\\log p(x_t \\mid x_{<t}) - \\mu_t}{\\sigma_t + \\epsilon}$.
    """
    lp = np.asarray(token_log_probs, dtype=np.float64)
    mu = np.asarray(expected_log_probs, dtype=np.float64)
    sigma = np.asarray(std_log_probs, dtype=np.float64)
    if lp.size == 0:
        return -10.0
    if not (lp.shape == mu.shape == sigma.shape):
        raise ValueError("token_log_probs, expected_log_probs, and std_log_probs must match shape.")
    if not (0.0 < k_percent <= 100.0):
        raise ValueError(f"k_percent must be in (0, 100], got {k_percent}.")

    z_scores = (lp - mu) / np.maximum(sigma, eps)
    k_count = max(1, int(math.ceil(z_scores.size * (k_percent / 100.0))))
    bottom_k = np.partition(z_scores, k_count - 1)[:k_count]
    return float(np.mean(bottom_k))


def normalized_levenshtein_similarity(text_a: str, text_b: str, max_chars: int = 1200) -> float:
    """
    Compute normalized character-level Levenshtein similarity in `[0.0, 1.0]`.

    Uses two-row $O(\\min(N, M))$ dynamic programming over whitespace-normalized strings.
    """
    a = " ".join(text_a.strip().split())[:max_chars]
    b = " ".join(text_b.strip().split())[:max_chars]
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0

    if len(a) < len(b):
        a, b = b, a

    prev_row = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        cur_row = [i] + [0] * len(b)
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            cur_row[j] = min(
                cur_row[j - 1] + 1,
                prev_row[j] + 1,
                prev_row[j - 1] + cost,
            )
        prev_row = cur_row

    dist = prev_row[-1]
    return float(max(0.0, 1.0 - dist / max(len(a), len(b))))


def compute_cdd_peakedness(
    anchor_completion: str,
    sampled_completions: Sequence[str],
    edit_threshold: float = 0.20,
) -> float:
    """
    Compute Contamination Detection via output Distribution (`CDD`, Dong et al., ACL 2024).

    Measures how tightly stochastic temperature-sampled completions cluster around the
    anchor (greedy) completion in normalized edit-distance space. Combines threshold
    concentration $P(d(y_i, y^*) \\le \\tau)$ with smooth mean similarity for tie-free ranking.
    """
    if not sampled_completions:
        return 0.0

    similarities = [
        normalized_levenshtein_similarity(anchor_completion, cand)
        for cand in sampled_completions
    ]
    distances = [1.0 - sim for sim in similarities]
    within_peak = sum(1 for d in distances if d <= edit_threshold) / len(distances)
    mean_sim = float(np.mean(similarities))
    return float(0.70 * within_peak + 0.30 * mean_sim)


def compute_ast_perturbation_contrast(
    original_dist: TokenDistributionAnalysis,
    perturbed_dist: TokenDistributionAnalysis,
    k_percent: float = 20.0,
) -> tuple[float, float, float]:
    """
    Compute Complexity-Calibrated AST Perturbation Contrast (`AST-Delta-MinK`).

    Because `original_code` ($x$) and `perturbed_code` ($\\tilde{x}$) have identical
    AST structure and McCabe cyclomatic complexity $\\Psi(x) = \\Psi(\\tilde{x})$,
    their intrinsic algorithmic entropy cancels out in the difference:
      - `ast_delta_min_k` = $\\mathrm{MinK}(x) - \\mathrm{MinK}(\\tilde{x})$
      - `ast_delta_min_k_pp` = $\\mathrm{MinK++}(x) - \\mathrm{MinK++}(\\tilde{x})$
      - `ast_likelihood_ratio` = $\\overline{\\log p}(x) - \\overline{\\log p}(\\tilde{x})$

    For unseen code, $\\Delta \\approx 0$; for memorized code, $\\Delta > 0$ spikes sharply.
    """
    orig_mink = compute_min_k_prob(original_dist.token_log_probs, k_percent=k_percent)
    pert_mink = compute_min_k_prob(perturbed_dist.token_log_probs, k_percent=k_percent)

    orig_mink_pp = compute_min_k_plus_plus(
        original_dist.token_log_probs,
        original_dist.token_expected_log_probs,
        original_dist.token_std_log_probs,
        k_percent=k_percent,
    )
    pert_mink_pp = compute_min_k_plus_plus(
        perturbed_dist.token_log_probs,
        perturbed_dist.token_expected_log_probs,
        perturbed_dist.token_std_log_probs,
        k_percent=k_percent,
    )

    orig_mean_lp = (
        float(np.mean(original_dist.token_log_probs))
        if original_dist.token_log_probs.size > 0
        else 0.0
    )
    pert_mean_lp = (
        float(np.mean(perturbed_dist.token_log_probs))
        if perturbed_dist.token_log_probs.size > 0
        else 0.0
    )

    return (
        float(orig_mink - pert_mink),
        float(orig_mink_pp - pert_mink_pp),
        float(orig_mean_lp - pert_mean_lp),
    )


def compute_codec_score(
    unconditional_dist: TokenDistributionAnalysis,
    in_context_dist: TokenDistributionAnalysis,
) -> float:
    """
    Compute `CoDeC` (Contamination Detection via Context, ICLR 2026).

    Measures $\\overline{\\log p}(x) - \\overline{\\log p}(x \\mid c)$. Memorized samples exhibit
    confidence degradation when prepended with an external style snippet ($\\mathrm{CoDeC} > 0$),
    whereas unseen samples benefit from in-context structural priming ($\\mathrm{CoDeC} \\le 0$).
    """
    if unconditional_dist.token_log_probs.size == 0 or in_context_dist.token_log_probs.size == 0:
        return 0.0
    uncond_lp = float(np.mean(unconditional_dist.token_log_probs))
    cond_lp = float(np.mean(in_context_dist.token_log_probs))
    return float(uncond_lp - cond_lp)


def split_code_prefix_suffix(code: str, prefix_fraction: float = 0.40) -> tuple[str, str]:
    """Split a code snippet into `(prefix, reference_suffix)` by line or character count."""
    lines = code.splitlines()
    if len(lines) >= 2:
        cut = min(len(lines) - 1, max(1, int(len(lines) * prefix_fraction)))
        return "\n".join(lines[:cut]), "\n".join(lines[cut:])
    if len(code) >= 4:
        cut_ch = max(1, int(len(code) * prefix_fraction))
        return code[:cut_ch], code[cut_ch:]
    return code, ""


# ----------------------------------------------------------------------
# BlackBoxProbeEngine Business-Logic Service
# ----------------------------------------------------------------------


class BlackBoxProbeEngine:
    """
    Executes the full suite of black-box leakage probes and persists `ProbeScoreRecord`s.

    Depends strictly on `LeakageRepository` and `LLMBackend`, supporting incremental
    checkpointing and seamless session resumption on Google Colab.
    """

    def __init__(
        self,
        repository: LeakageRepository,
        config: ProbeConfig = ProbeConfig(),
    ) -> None:
        self._repo = repository
        self._cfg = config

    def score_single_sample(
        self,
        sample: BenchmarkSample,
        pair: PerturbedSamplePair,
        backend: LLMBackend,
        include_sampling_probes: bool = True,
        include_codec_probe: bool = True,
    ) -> ProbeScoreRecord:
        """Prompt `backend` on `sample` and its perturbed twin `pair` to compute all probes."""
        target_code = sample.probe_target_text()
        orig_dist = backend.analyze_token_probabilities(
            target_code,
            max_tokens=self._cfg.max_seq_tokens,
        )

        # Avoid a redundant forward pass if the snippet had zero renameable identifiers
        if pair.perturbed_code and pair.perturbed_code != target_code:
            pert_dist = backend.analyze_token_probabilities(
                pair.perturbed_code,
                max_tokens=self._cfg.max_seq_tokens,
            )
        else:
            pert_dist = orig_dist

        ppl = compute_perplexity(orig_dist.token_log_probs)
        zlib_score = compute_zlib_normalized_score(target_code, orig_dist.token_log_probs)
        min_k = compute_min_k_prob(orig_dist.token_log_probs, k_percent=self._cfg.min_k_percent)
        min_k_pp = compute_min_k_plus_plus(
            orig_dist.token_log_probs,
            orig_dist.token_expected_log_probs,
            orig_dist.token_std_log_probs,
            k_percent=self._cfg.min_k_percent,
        )
        delta_mink, delta_mink_pp, ast_lr = compute_ast_perturbation_contrast(
            orig_dist,
            pert_dist,
            k_percent=self._cfg.min_k_percent,
        )

        prefix_sim = 0.0
        cdd_score: Optional[float] = None
        if include_sampling_probes:
            prefix, ref_suffix = split_code_prefix_suffix(
                target_code,
                prefix_fraction=self._cfg.prefix_fraction,
            )
            max_gen_toks = min(192, max(24, len(ref_suffix.split()) * 3))
            greedy = backend.generate_completions(
                prefix,
                max_new_tokens=max_gen_toks,
                num_samples=1,
                temperature=0.0,
                chat_mode=False,
            )[0]
            if ref_suffix.strip():
                prefix_sim = normalized_levenshtein_similarity(greedy, ref_suffix)

            if self._cfg.cdd_num_samples > 0:
                sampled = backend.generate_completions(
                    prefix,
                    max_new_tokens=max_gen_toks,
                    num_samples=self._cfg.cdd_num_samples,
                    temperature=self._cfg.cdd_temperature,
                    chat_mode=False,
                )
                cdd_score = compute_cdd_peakedness(
                    anchor_completion=greedy,
                    sampled_completions=sampled,
                    edit_threshold=self._cfg.cdd_edit_threshold,
                )

        codec_val: Optional[float] = None
        if include_codec_probe:
            cond_dist = backend.analyze_conditional_suffix_probabilities(
                prefix_context=_DEFAULT_CODEC_STYLE_CONTEXT,
                target_text=target_code,
                max_tokens=self._cfg.max_seq_tokens,
            )
            codec_val = compute_codec_score(orig_dist, cond_dist)

        return ProbeScoreRecord(
            sample_id=sample.sample_id,
            benchmark_name=sample.benchmark_name,
            model_name=backend.model_name,
            perplexity=ppl,
            zlib_ratio=zlib_score,
            min_k_20=min_k,
            min_k_plus_plus=min_k_pp,
            ast_delta_min_k=delta_mink,
            ast_delta_min_k_pp=delta_mink_pp,
            ast_likelihood_ratio=ast_lr,
            prefix_exact_sim=prefix_sim,
            cdd_peakedness=cdd_score,
            codec_score=codec_val,
            num_tokens=int(orig_dist.token_log_probs.size),
            ground_truth_leaked=sample.ground_truth_leaked,
            cyclomatic_complexity=sample.cyclomatic_complexity,
        )

    def run_probes_for_model(
        self,
        backend: LLMBackend,
        benchmark_name: Optional[str] = None,
        include_sampling_probes: bool = True,
        include_codec_probe: bool = True,
        skip_existing: bool = True,
        checkpoint_every: int = 10,
    ) -> list[ProbeScoreRecord]:
        """
        Execute black-box probes across stored benchmark samples and persist via `LeakageRepository`.

        Automatically builds any missing `PerturbedSamplePair` records and supports incremental
        checkpointing (`checkpoint_every`) so Google Colab runs resume cleanly after disconnects.
        """
        samples = self._repo.get_samples(benchmark_name=benchmark_name)
        if not samples:
            return []

        pairs_by_id = self._repo.get_perturbed_pairs(benchmark_name=benchmark_name)
        missing_samples = [s for s in samples if s.sample_id not in pairs_by_id]
        if missing_samples:
            pert_service = ASTPerturbationService(
                self._repo,
                target_perturbation_ratio=self._cfg.target_perturbation_ratio,
            )
            new_pairs = [pert_service.build_pair_for_sample(s) for s in missing_samples]
            self._repo.save_perturbed_pairs(new_pairs)
            for p in new_pairs:
                pairs_by_id[p.sample_id] = p

        existing_ids: set[str] = set()
        if skip_existing:
            existing_records = self._repo.get_probe_scores(
                model_name=backend.model_name,
                benchmark_name=benchmark_name,
            )
            existing_ids = {rec.sample_id for rec in existing_records}

        buffer: list[ProbeScoreRecord] = []
        step_size = max(1, checkpoint_every)

        for sample in samples:
            if sample.sample_id in existing_ids:
                continue
            pair = pairs_by_id[sample.sample_id]
            record = self.score_single_sample(
                sample=sample,
                pair=pair,
                backend=backend,
                include_sampling_probes=include_sampling_probes,
                include_codec_probe=include_codec_probe,
            )
            buffer.append(record)
            if len(buffer) >= step_size:
                self._repo.save_probe_scores(buffer)
                buffer.clear()

        if buffer:
            self._repo.save_probe_scores(buffer)

        return self._repo.get_probe_scores(
            model_name=backend.model_name,
            benchmark_name=benchmark_name,
        )
