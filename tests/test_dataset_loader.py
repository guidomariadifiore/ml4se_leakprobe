"""
Tests for Benchmark Dataset Ingestion & Schema Normalization (`dataset_loader.py`).

Tests exact HuggingFace row schemas for `LessLeak-Bench` (`AutoDetectLeak-Bench`),
`QuixBugs`, `HumanEval`, `BigCodeBench-Hard`, `SWE-bench-Live`, and `LiveCodeBench-v6`
without requiring live network calls during unit testing.
"""

from __future__ import annotations

from leakprobe.persistence.memory_repository import InMemoryLeakageRepository
from leakprobe.services.dataset_loader import (
    DatasetIngestionService,
    deduplicate_lessleak_records,
    extract_added_code_from_unified_diff,
)


def test_lessleak_deduplication_prevents_false_clean_collision() -> None:
    """
    If sample `test_apps_data_1` matches two files in The Stack—one non-duplicate (leaked=0)
    and one verified duplicate (leaked=1)—it MUST be deduplicated as `leaked=True`.
    """
    raw_rows = [
        {
            "id": "test_apps_data_1",
            "pretrain_id": "pretrain_python_data_10",
            "content": "def solve(n):\n    return n + 1\n",
            "dataset_name": "apps",
            "language": "Python",
            "real_dup": "0",
            "leaked": "0",
        },
        {
            "id": "test_apps_data_1",
            "pretrain_id": "pretrain_python_data_99",
            "content": "def solve(n):\n    return n + 1\n",
            "dataset_name": "apps",
            "language": "Python",
            "real_dup": "3",
            "leaked": "1",
        },
        {
            "id": "test_mbpp_data_2",
            "pretrain_id": "pretrain_python_data_50",
            "content": "def clean_fn(a, b):\n    return a * b\n",
            "dataset_name": "mbpp",
            "language": "unknown",
            "real_dup": 1,
            "leaked": 0,
        },
    ]
    leaked, clean = deduplicate_lessleak_records(raw_rows, language_filter="python")
    assert len(leaked) == 1
    assert leaked[0]["id"] == "test_apps_data_1"
    assert leaked[0]["max_real_dup"] == 3
    assert len(clean) == 1
    assert clean[0]["id"] == "test_mbpp_data_2"
    assert clean[0]["language"] == "python"  # Inferred from pretrain_python_data_50!


def test_all_six_benchmark_ingestors_with_verified_hf_schemas() -> None:
    """Verify ingestion adapters for all 6 supported benchmarks."""
    repo = InMemoryLeakageRepository()
    loader = DatasetIngestionService(repo, random_seed=7)

    # 1. AutoDetectLeak-Bench balanced builder
    ad_samples = loader.ingest_autodetectleak_bench(
        max_balanced_samples=4,
        raw_rows_override=[
            {"id": f"leak_{i}", "pretrain_id": "p_python_1", "content": f"def f{i}(x):\n    return x\n", "dataset_name": "d", "language": "Python", "real_dup": 3, "leaked": 1}
            for i in range(3)
        ]
        + [
            {"id": f"clean_{i}", "pretrain_id": "p_python_2", "content": f"def g{i}(x):\n    return x\n", "dataset_name": "d", "language": "Python", "real_dup": 0, "leaked": 0}
            for i in range(3)
        ],
    )
    assert len(ad_samples) == 4
    assert sum(1 for s in ad_samples if s.ground_truth_leaked) == 2

    # 2. QuixBugs
    qb = loader.ingest_quixbugs_python(
        raw_rows_override=[
            {
                "name": "bitcount",
                "buggy_program": "def bitcount(n):\n    return 0\n",
                "docstring": '"""Count bits"""',
                "solution": "def bitcount(n):\n    return bin(n).count('1')\n",
                "tests": "assert bitcount(7) == 3\n",
            }
        ]
    )
    assert len(qb) == 1 and qb[0].ground_truth_leaked is True and qb[0].entry_point == "bitcount"

    # 3. HumanEval
    he = loader.ingest_humaneval(
        raw_rows_override=[
            {
                "task_id": "HumanEval/0",
                "prompt": "def add_two(x: int) -> int:\n",
                "canonical_solution": "    return x + 2\n",
                "test": "def check(candidate):\n    assert candidate(3) == 5\n",
                "entry_point": "add_two",
            }
        ]
    )
    assert len(he) == 1 and "def add_two" in he[0].canonical_code

    # 4. BigCodeBench-Hard
    bcb = loader.ingest_bigcodebench_hard(
        raw_rows_override=[
            {
                "task_id": "BigCodeBench/13",
                "complete_prompt": "import math\ndef task_func(x):\n",
                "code_prompt": "import math\ndef task_func(x):\n",
                "canonical_solution": "    return math.floor(x)\n",
                "test": "import unittest\nclass TestCases(unittest.TestCase):\n    def test_1(self):\n        self.assertEqual(task_func(2.7), 2)\n",
                "entry_point": "task_func",
                "libs": ["math"],
            }
        ]
    )
    assert len(bcb) == 1 and bcb[0].ground_truth_leaked is False

    # 5. SWE-bench-Live (temporal cutoff filter + diff extraction)
    patch_str = (
        "diff --git a/pkg/mod.py b/pkg/mod.py\n"
        "--- a/pkg/mod.py\n"
        "+++ b/pkg/mod.py\n"
        "@@ -10,2 +10,5 @@\n"
        "+def validate_payload(payload: dict) -> bool:\n"
        "+    if not payload:\n"
        "+        return False\n"
        "+    return 'id' in payload\n"
    )
    assert "def validate_payload" in extract_added_code_from_unified_diff(patch_str)
    sweb = loader.ingest_swebench_live_post_cutoff(
        min_created_at="2025-03-01",
        raw_rows_override=[
            {"instance_id": "old__repo-1", "created_at": "2024-05-01", "patch": patch_str, "problem_statement": "old"},
            {"instance_id": "new__repo-2", "created_at": "2025-05-15", "patch": patch_str, "problem_statement": "new bug"},
        ],
    )
    assert len(sweb) == 1
    assert sweb[0].sample_id == "swebench_live::new__repo-2"
    assert sweb[0].ground_truth_leaked is False

    # 6. LiveCodeBench-v6 (including multi-line NL prose commenting & starter stub safety)
    lcb = loader.ingest_livecodebench_v6(
        min_contest_date="2025-01-01",
        raw_rows_override=[
            {"question_id": "old_q", "question_title": "T0", "question_content": "C0", "contest_date": "2024-06-01", "starter_code": ""},
            {
                "question_id": "abc387_b",
                "question_title": "9x9 Sum",
                "question_content": "Line 1 of problem.\nThere is a grid of size 9 by 9.\nFind the sum of values.",
                "contest_date": "2025-01-04T00:00:00",
                "starter_code": "",
            },
            {
                "question_id": "lc_stub",
                "question_title": "Two Sum",
                "question_content": "Return indices.",
                "contest_date": "2025-02-01T00:00:00",
                "starter_code": "class Solution:\n    def twoSum(self, nums: list[int], target: int) -> list[int]:",
            },
        ],
    )
    assert len(lcb) == 2
    assert all(line.startswith("#") for line in lcb[0].prompt_text.splitlines())
    assert "pass" in lcb[1].canonical_code


def test_swebench_diff_extractor_skips_docs_and_dedents_multi_hunk_python() -> None:
    """Non-Python files (`.md`, `.rst`) must be ignored and multi-hunk `.py` diffs dedented."""
    mixed_patch = (
        "diff --git a/CHANGELOG.md b/CHANGELOG.md\n"
        "--- a/CHANGELOG.md\n"
        "+++ b/CHANGELOG.md\n"
        "@@ -1,2 +1,4 @@\n"
        "+Added new feature for grid values in release.\n"
        "+Updated documentation notes.\n"
        "diff --git a/src/service.py b/src/service.py\n"
        "--- a/src/service.py\n"
        "+++ b/src/service.py\n"
        "@@ -20,3 +20,6 @@\n"
        "+        if retries > 0:\n"
        "+            delay = retries * 2\n"
        "+            return delay\n"
        "@@ -50,2 +53,4 @@\n"
        "+def default_retries() -> int:\n"
        "+    return 3\n"
    )
    extracted = extract_added_code_from_unified_diff(mixed_patch, python_only=True)
    assert "CHANGELOG" not in extracted
    assert "grid values" not in extracted
    assert extracted.startswith("if retries > 0:")
    import ast

    ast.parse(extracted)
