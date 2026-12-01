"""
Subprocess-Isolated Functional Evaluation Sandbox (`TaskExecutionService`).

Executes LLM-generated Python solutions and program-repair patches against benchmark
unit-test suites (`QuixBugs`, `HumanEval`, `BigCodeBench-Hard`, `AutoDetectLeak-Seed`)
inside a time-bounded Python subprocess (`python -B` in a fresh temporary directory).
Prevents infinite loops (such as unpatched `while n: n ^= n - 1` in QuixBugs `bitcount`)
from hanging Google Colab or automated test runners while preserving Colab packages.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Literal, Optional

from leakprobe.domain.entities import BenchmarkSample, PerturbedSamplePair, TaskExecutionResult
from leakprobe.models.llm_backends import LLMBackend, extract_code_from_generation
from leakprobe.persistence.repository import LeakageRepository


def assemble_executable_candidate(
    candidate_code: str,
    prompt_header: str = "",
    entry_point: Optional[str] = None,
) -> str:
    """
    Combine model output with required imports or function signature when body-only code is returned.
    """
    cleaned = extract_code_from_generation(candidate_code)
    if not cleaned:
        return prompt_header

    defines_entry = False
    if entry_point:
        defines_entry = f"def {entry_point}" in cleaned
    else:
        defines_entry = "def " in cleaned or "class " in cleaned

    if defines_entry:
        # Preserve top-level import lines from `prompt_header` if omitted by the model
        header_imports = [
            line
            for line in prompt_header.splitlines()
            if line.strip().startswith(("import ", "from "))
            and line.strip() not in cleaned
        ]
        if header_imports:
            return "\n".join(header_imports) + "\n\n" + cleaned
        return cleaned

    # Body-only completion: indent if needed and append to `prompt_header`
    lines = cleaned.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        indented = "\n".join(("    " + ln if ln.strip() else ln) for ln in lines)
    else:
        indented = cleaned
    return prompt_header.rstrip("\n") + "\n" + indented


def run_python_code_with_tests(
    candidate_code: str,
    test_code: str,
    prompt_header: str = "",
    entry_point: Optional[str] = None,
    timeout_sec: float = 4.0,
) -> tuple[bool, float, Optional[str], str]:
    """
    Execute `candidate_code + test_code` in an isolated child process with hard timeout.

    Returns:
        Tuple `(passed, elapsed_ms, error_type, error_message)`.
    """
    if not test_code or not test_code.strip():
        return False, 0.0, "MissingTests", "No executable test_code provided for sample."

    script_source = (
        assemble_executable_candidate(
            candidate_code=candidate_code,
            prompt_header=prompt_header,
            entry_point=entry_point,
        )
        + "\n\n# --- Benchmark Verification Suite ---\n"
        + test_code
        + "\n"
    )

    # Fast syntax pre-check to return clean SyntaxError diagnostics without spawning OS process
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            ast.parse(script_source)
    except SyntaxError as syn_err:
        return False, 0.0, "SyntaxError", f"Line {syn_err.lineno}: {syn_err.msg}"

    with tempfile.TemporaryDirectory(prefix="leakprobe_sbx_") as tmp_dir:
        script_path = Path(tmp_dir) / "eval_candidate.py"
        script_path.write_text(script_source, encoding="utf-8")

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, "-B", str(script_path)],
                cwd=tmp_dir,
                capture_output=True,
                text=True,
                timeout=max(0.2, timeout_sec),
                check=False,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        except subprocess.TimeoutExpired:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return False, elapsed_ms, "TimeoutError", f"Execution exceeded {timeout_sec:.1f}s."

    if proc.returncode == 0:
        return True, elapsed_ms, None, ""

    stderr_lines = [ln.strip() for ln in proc.stderr.splitlines() if ln.strip()]
    summary_line = stderr_lines[-1] if stderr_lines else f"Exit code {proc.returncode}"
    exc_match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception))\b", summary_line)
    if exc_match:
        err_type = exc_match.group(1)
    elif summary_line.startswith("FAILED (") or "AssertionError" in proc.stderr:
        err_type = "AssertionError"
    elif ":" in summary_line:
        err_type = summary_line.split(":", 1)[0]
    else:
        err_type = "RuntimeError"
    return False, elapsed_ms, err_type[:64], summary_line[:300]


class TaskExecutionService:
    """
    Evaluates downstream SE task `Pass@1` on Original vs. Complexity-Matched Perturbed prompts.

    Persists all `TaskExecutionResult` entities through `LeakageRepository`.
    """

    def __init__(
        self,
        repository: LeakageRepository,
        timeout_sec: float = 4.0,
        max_new_tokens: int = 320,
    ) -> None:
        self._repo = repository
        self._timeout_sec = timeout_sec
        self._max_new_tokens = max_new_tokens

    def evaluate_model_pass_at_1(
        self,
        backend: LLMBackend,
        benchmark_name: Optional[str] = None,
        variants: tuple[Literal["original", "perturbed"], ...] = ("original", "perturbed"),
    ) -> list[TaskExecutionResult]:
        """
        Prompt `backend` on executable Python benchmark tasks and record unit-test pass/fail.
        """
        samples = [
            s
            for s in self._repo.get_samples(benchmark_name=benchmark_name, language="python")
            if s.test_code and s.test_code.strip()
        ]
        if not samples:
            return []

        pairs = self._repo.get_perturbed_pairs(benchmark_name=benchmark_name)
        results: list[TaskExecutionResult] = []

        for sample in samples:
            pair: Optional[PerturbedSamplePair] = pairs.get(sample.sample_id)
            for variant in variants:
                if variant == "perturbed" and pair is not None and pair.perturbed_prompt:
                    active_prompt = pair.perturbed_prompt
                else:
                    active_prompt = sample.prompt_text

                generated = backend.generate_completions(
                    prompt=active_prompt,
                    max_new_tokens=self._max_new_tokens,
                    num_samples=1,
                    temperature=0.0,
                    chat_mode=True,
                )[0]

                passed, elapsed_ms, err_type, err_msg = run_python_code_with_tests(
                    candidate_code=generated,
                    test_code=sample.test_code or "",
                    prompt_header=active_prompt if sample.task_type == "code_generation" else "",
                    entry_point=sample.entry_point,
                    timeout_sec=self._timeout_sec,
                )
                results.append(
                    TaskExecutionResult(
                        sample_id=sample.sample_id,
                        benchmark_name=sample.benchmark_name,
                        model_name=backend.model_name,
                        variant=variant,
                        passed=passed,
                        generated_code=generated,
                        execution_time_ms=elapsed_ms,
                        error_type=err_type,
                        error_message=err_msg,
                    )
                )

        self._repo.save_execution_results(results)
        return results
