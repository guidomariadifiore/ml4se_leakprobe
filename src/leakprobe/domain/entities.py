"""
Pure domain entities representing SE benchmark items, AST twins, probe scores, and task runs.

None of these classes depend on file paths, database drivers, or LLM SDKs. They expose
deterministic dictionary serialization (`to_dict` / `from_dict`) used uniformly across
persistence implementations while keeping business logic 100% storage-agnostic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional


@dataclass
class BenchmarkSample:
    """
    A single Software Engineering benchmark instance audited for data leakage.

    Attributes:
        sample_id: Globally unique identifier (e.g., 'autodetect::test_apps_data_12').
        benchmark_name: Source benchmark identifier (e.g., 'AutoDetectLeak-Bench', 'QuixBugs').
        language: Programming language normalized in lowercase ('python', 'java', 'c', 'cpp').
        task_type: SE task category (e.g., 'code_generation', 'program_repair').
        prompt_text: Problem specification, docstring, or buggy program input.
        canonical_code: Ground-truth reference solution or patch code (may be empty if unavailable).
        ground_truth_leaked: Binary leakage ground truth (`True` if leaked/pre-cutoff contaminated,
            `False` if verified clean/post-cutoff control, `None` if unverified).
        cyclomatic_complexity: McCabe cyclomatic complexity Psi(x) of `canonical_code` (or prompt).
        entry_point: Optional callable function name for functional unit-test execution.
        test_code: Optional executable unit-test suite for functional Pass@1 evaluation.
        release_date: Optional ISO-8601 timestamp (used by temporal-cutoff benchmarks).
        metadata: Additional structured provenance fields (e.g., `real_dup`, `repo`).
    """

    sample_id: str
    benchmark_name: str
    language: str
    task_type: str
    prompt_text: str
    canonical_code: str
    ground_truth_leaked: Optional[bool] = None
    cyclomatic_complexity: float = 1.0
    entry_point: Optional[str] = None
    test_code: Optional[str] = None
    release_date: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.sample_id or not self.sample_id.strip():
            raise ValueError("BenchmarkSample.sample_id must be a non-empty string.")
        if not self.benchmark_name or not self.benchmark_name.strip():
            raise ValueError("BenchmarkSample.benchmark_name must be a non-empty string.")

    def probe_target_text(self) -> str:
        """Return the primary code/text sequence probed by likelihood-based detectors."""
        if self.canonical_code and self.canonical_code.strip():
            return self.canonical_code
        return self.prompt_text

    def to_dict(self) -> dict[str, Any]:
        """Serialize entity to a JSON-compatible dictionary."""
        return {
            "sample_id": self.sample_id,
            "benchmark_name": self.benchmark_name,
            "language": self.language,
            "task_type": self.task_type,
            "prompt_text": self.prompt_text,
            "canonical_code": self.canonical_code,
            "ground_truth_leaked": self.ground_truth_leaked,
            "cyclomatic_complexity": float(self.cyclomatic_complexity),
            "entry_point": self.entry_point,
            "test_code": self.test_code,
            "release_date": self.release_date,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BenchmarkSample":
        """Deserialize entity from a dictionary."""
        raw_leaked = data.get("ground_truth_leaked")
        leaked: Optional[bool]
        if raw_leaked is None or raw_leaked == "":
            leaked = None
        elif isinstance(raw_leaked, bool):
            leaked = raw_leaked
        else:
            leaked = str(raw_leaked).strip().lower() in {"1", "true", "yes"}

        return cls(
            sample_id=str(data["sample_id"]),
            benchmark_name=str(data["benchmark_name"]),
            language=str(data.get("language", "python")),
            task_type=str(data.get("task_type", "code_generation")),
            prompt_text=str(data.get("prompt_text", "")),
            canonical_code=str(data.get("canonical_code", "")),
            ground_truth_leaked=leaked,
            cyclomatic_complexity=float(data.get("cyclomatic_complexity", 1.0)),
            entry_point=data.get("entry_point") or None,
            test_code=data.get("test_code") or None,
            release_date=data.get("release_date") or None,
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class PerturbedSamplePair:
    """
    Complexity-preserving sub-token identifier perturbation twin for a BenchmarkSample.

    Constructed so McCabe cyclomatic complexity is invariant (`orig_complexity == pert_complexity`),
    canceling intrinsic algorithmic difficulty when computing `AST-Delta-MinK`.
    """

    sample_id: str
    benchmark_name: str
    language: str
    original_code: str
    perturbed_code: str
    original_prompt: str = ""
    perturbed_prompt: str = ""
    perturbation_ratio: float = 0.0
    orig_complexity: float = 1.0
    pert_complexity: float = 1.0
    num_identifiers_total: int = 0
    num_identifiers_renamed: int = 0
    identifier_mapping: dict[str, str] = field(default_factory=dict)
    syntax_valid: bool = True

    def __post_init__(self) -> None:
        if not self.sample_id or not self.sample_id.strip():
            raise ValueError("PerturbedSamplePair.sample_id must be a non-empty string.")

    @property
    def complexity_delta(self) -> float:
        """Difference in McCabe cyclomatic complexity Psi(x) - Psi(x_tilde) (target: 0.0)."""
        return float(self.orig_complexity - self.pert_complexity)

    def to_dict(self) -> dict[str, Any]:
        """Serialize perturbed pair to a JSON-compatible dictionary."""
        return {
            "sample_id": self.sample_id,
            "benchmark_name": self.benchmark_name,
            "language": self.language,
            "original_code": self.original_code,
            "perturbed_code": self.perturbed_code,
            "original_prompt": self.original_prompt,
            "perturbed_prompt": self.perturbed_prompt,
            "perturbation_ratio": float(self.perturbation_ratio),
            "orig_complexity": float(self.orig_complexity),
            "pert_complexity": float(self.pert_complexity),
            "num_identifiers_total": int(self.num_identifiers_total),
            "num_identifiers_renamed": int(self.num_identifiers_renamed),
            "identifier_mapping": dict(self.identifier_mapping),
            "syntax_valid": bool(self.syntax_valid),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PerturbedSamplePair":
        """Deserialize perturbed pair from a dictionary."""
        return cls(
            sample_id=str(data["sample_id"]),
            benchmark_name=str(data.get("benchmark_name", "")),
            language=str(data.get("language", "python")),
            original_code=str(data.get("original_code", "")),
            perturbed_code=str(data.get("perturbed_code", "")),
            original_prompt=str(data.get("original_prompt", "")),
            perturbed_prompt=str(data.get("perturbed_prompt", "")),
            perturbation_ratio=float(data.get("perturbation_ratio", 0.0)),
            orig_complexity=float(data.get("orig_complexity", 1.0)),
            pert_complexity=float(data.get("pert_complexity", 1.0)),
            num_identifiers_total=int(data.get("num_identifiers_total", 0)),
            num_identifiers_renamed=int(data.get("num_identifiers_renamed", 0)),
            identifier_mapping=dict(data.get("identifier_mapping") or {}),
            syntax_valid=bool(data.get("syntax_valid", True)),
        )


@dataclass
class ProbeScoreRecord:
    """
    Black-box leakage probe scores extracted by prompting `model_name` on `sample_id`.

    Orientation summary:
        - `perplexity`: Lower indicates stronger memorization (ranked ascending in LessLeak-Bench).
        - `zlib_ratio`, `min_k_20`, `min_k_plus_plus`, `ast_delta_min_k`, `ast_delta_min_k_pp`,
          `ast_likelihood_ratio`, `prefix_exact_sim`, `cdd_peakedness`, `codec_score`:
          Higher indicates stronger memorization / higher probability of training data leakage.
    """

    sample_id: str
    benchmark_name: str
    model_name: str
    perplexity: float
    zlib_ratio: float
    min_k_20: float
    min_k_plus_plus: float
    ast_delta_min_k: float
    ast_delta_min_k_pp: float = 0.0
    ast_likelihood_ratio: float = 0.0
    prefix_exact_sim: float = 0.0
    cdd_peakedness: Optional[float] = None
    codec_score: Optional[float] = None
    num_tokens: int = 0
    ground_truth_leaked: Optional[bool] = None
    cyclomatic_complexity: float = 1.0

    def __post_init__(self) -> None:
        if not self.sample_id or not self.sample_id.strip():
            raise ValueError("ProbeScoreRecord.sample_id must be a non-empty string.")
        if not self.model_name or not self.model_name.strip():
            raise ValueError("ProbeScoreRecord.model_name must be a non-empty string.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize probe record to a JSON-compatible dictionary."""
        return {
            "sample_id": self.sample_id,
            "benchmark_name": self.benchmark_name,
            "model_name": self.model_name,
            "perplexity": float(self.perplexity),
            "zlib_ratio": float(self.zlib_ratio),
            "min_k_20": float(self.min_k_20),
            "min_k_plus_plus": float(self.min_k_plus_plus),
            "ast_delta_min_k": float(self.ast_delta_min_k),
            "ast_delta_min_k_pp": float(self.ast_delta_min_k_pp),
            "ast_likelihood_ratio": float(self.ast_likelihood_ratio),
            "prefix_exact_sim": float(self.prefix_exact_sim),
            "cdd_peakedness": (
                float(self.cdd_peakedness) if self.cdd_peakedness is not None else None
            ),
            "codec_score": (
                float(self.codec_score) if self.codec_score is not None else None
            ),
            "num_tokens": int(self.num_tokens),
            "ground_truth_leaked": self.ground_truth_leaked,
            "cyclomatic_complexity": float(self.cyclomatic_complexity),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProbeScoreRecord":
        """Deserialize probe record from a dictionary."""
        raw_leaked = data.get("ground_truth_leaked")
        leaked: Optional[bool]
        if raw_leaked is None or raw_leaked == "":
            leaked = None
        elif isinstance(raw_leaked, bool):
            leaked = raw_leaked
        else:
            leaked = str(raw_leaked).strip().lower() in {"1", "true", "yes"}

        cdd_raw = data.get("cdd_peakedness")
        codec_raw = data.get("codec_score")

        return cls(
            sample_id=str(data["sample_id"]),
            benchmark_name=str(data.get("benchmark_name", "")),
            model_name=str(data["model_name"]),
            perplexity=float(data["perplexity"]),
            zlib_ratio=float(data["zlib_ratio"]),
            min_k_20=float(data["min_k_20"]),
            min_k_plus_plus=float(data["min_k_plus_plus"]),
            ast_delta_min_k=float(data["ast_delta_min_k"]),
            ast_delta_min_k_pp=float(data.get("ast_delta_min_k_pp", 0.0)),
            ast_likelihood_ratio=float(data.get("ast_likelihood_ratio", 0.0)),
            prefix_exact_sim=float(data.get("prefix_exact_sim", 0.0)),
            cdd_peakedness=(
                float(cdd_raw) if cdd_raw is not None and cdd_raw != "" else None
            ),
            codec_score=(
                float(codec_raw) if codec_raw is not None and codec_raw != "" else None
            ),
            num_tokens=int(data.get("num_tokens", 0)),
            ground_truth_leaked=leaked,
            cyclomatic_complexity=float(data.get("cyclomatic_complexity", 1.0)),
        )


@dataclass
class TaskExecutionResult:
    """
    Downstream SE task functional execution record (e.g., Pass@1 on QuixBugs / HumanEval / BigCodeBench).

    Comparing `variant='original'` against `variant='perturbed'` quantifies score inflation
    attributable to memorized identifier patterns vs. genuine algorithmic reasoning.
    """

    sample_id: str
    benchmark_name: str
    model_name: str
    variant: Literal["original", "perturbed"]
    passed: bool
    generated_code: str
    execution_time_ms: float = 0.0
    error_type: Optional[str] = None
    error_message: str = ""

    def __post_init__(self) -> None:
        if not self.sample_id or not self.sample_id.strip():
            raise ValueError("TaskExecutionResult.sample_id must be a non-empty string.")
        if not self.model_name or not self.model_name.strip():
            raise ValueError("TaskExecutionResult.model_name must be a non-empty string.")
        if self.variant not in ("original", "perturbed"):
            raise ValueError(
                f"TaskExecutionResult.variant must be 'original' or 'perturbed', got {self.variant!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize execution result to a JSON-compatible dictionary."""
        return {
            "sample_id": self.sample_id,
            "benchmark_name": self.benchmark_name,
            "model_name": self.model_name,
            "variant": self.variant,
            "passed": bool(self.passed),
            "generated_code": self.generated_code,
            "execution_time_ms": float(self.execution_time_ms),
            "error_type": self.error_type,
            "error_message": self.error_message,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskExecutionResult":
        """Deserialize execution result from a dictionary."""
        raw_passed = data.get("passed", False)
        if isinstance(raw_passed, bool):
            passed = raw_passed
        else:
            passed = str(raw_passed).strip().lower() in {"1", "true", "yes"}

        variant_str = str(data.get("variant", "original"))
        if variant_str not in ("original", "perturbed"):
            raise ValueError(f"Invalid variant in persisted record: {variant_str!r}")

        return cls(
            sample_id=str(data["sample_id"]),
            benchmark_name=str(data.get("benchmark_name", "")),
            model_name=str(data["model_name"]),
            variant=variant_str,  # type: ignore[arg-type]
            passed=passed,
            generated_code=str(data.get("generated_code", "")),
            execution_time_ms=float(data.get("execution_time_ms", 0.0)),
            error_type=data.get("error_type") or None,
            error_message=str(data.get("error_message", "")),
        )
