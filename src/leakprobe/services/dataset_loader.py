"""
Benchmark Dataset Ingestion Service (`DatasetIngestionService`).

Supports both foundational benchmarks from *LessLeak-Bench* (Zhou et al., 2025) and
newer 2025-2026 contamination-resistant Software Engineering benchmarks verified on
Hugging Face Hub:
  1. `AutoDetectLeak-Bench` (`26PaperSubmission/lessleak-bench`, `all_data.jsonl`):
     Deduplicated by `id` across 6,691 manually verified StarCoder candidate pairs to
     prevent cross-pair label collisions, yielding balanced leaked vs. clean ground truth.
  2. `QuixBugs` (`Muennighoff/quixbugs`): 40 classic Python program repair bugs (100% leaked).
  3. `HumanEval` (`openai/openai_humaneval`): 164 pre-cutoff Python code generation tasks.
  4. `BigCodeBench-Hard` (`bigcode/bigcodebench-hard`, `v0.1.4`, ICLR 2025): 148 realistic
     multi-library SE tasks verified at 0.0% pre-training leakage with full canonical code.
  5. `SWE-bench-Live` (`SWE-bench-Live/SWE-bench-Live`, 2025+ monthly/lite splits):
     Continuously updated 2025-2026 GitHub issue patches filtered strictly post-cutoff.
  6. `LiveCodeBench-v6` (`livecodebench/code_generation_lite`, `test6.jsonl`): 2025+
     time-stamped competitive programming tasks.
  7. `BuiltinSeedSuite`: Offline self-contained 24-sample SE suite (Python, Java, C) for
     instantaneous CPU testing, architecture demos, and offline oral-exam execution.
"""

from __future__ import annotations

import io
import json
import random
import textwrap
import urllib.parse
import urllib.request
from typing import Any, Iterable, Optional

from leakprobe.domain.entities import BenchmarkSample
from leakprobe.domain.enums import TaskType
from leakprobe.persistence.repository import LeakageRepository
from leakprobe.services.ast_perturbation import compute_cyclomatic_complexity

LESSLEAK_ALL_DATA_URL = (
    "https://huggingface.co/datasets/26PaperSubmission/lessleak-bench/resolve/main/all_data.jsonl"
)
QUIXBUGS_PYTHON_URL = (
    "https://huggingface.co/datasets/Muennighoff/quixbugs/resolve/main/quixbugs_python.jsonl"
)
LIVECODEBENCH_V6_URL = (
    "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test6.jsonl"
)


def extract_added_code_from_unified_diff(patch_text: str, python_only: bool = True) -> str:
    """
    Extract clean, per-hunk dedented source lines from a unified `git diff` patch (`SWE-bench-Live`).

    Filters out non-Python files (`.md`, `.rst`, `.toml`, etc.) when `python_only=True` and
    dedents each `@@ ... @@` hunk independently so multi-method patches preserve valid indentation.
    """
    if not patch_text:
        return ""

    hunks: list[list[str]] = []
    current_hunk: list[str] = []
    include_file = True

    def _flush_hunk() -> None:
        nonlocal current_hunk
        if current_hunk:
            dedented = textwrap.dedent("\n".join(current_hunk)).strip()
            if dedented:
                hunks.append([dedented])
            current_hunk = []

    for raw_line in patch_text.splitlines():
        if raw_line.startswith("diff --git "):
            _flush_hunk()
            if python_only:
                parts = raw_line.split()
                include_file = bool(parts and parts[-1].endswith(".py"))
            continue
        if raw_line.startswith("--- "):
            continue
        if raw_line.startswith("+++ "):
            _flush_hunk()
            if python_only:
                target_path = raw_line[4:].strip()
                if target_path != "/dev/null":
                    include_file = target_path.endswith(".py")
            continue
        if raw_line.startswith("@@"):
            _flush_hunk()
            continue
        if include_file and raw_line.startswith("+"):
            current_hunk.append(raw_line[1:])

    _flush_hunk()
    return "\n\n".join(block[0] for block in hunks).strip()


def deduplicate_lessleak_records(
    raw_rows: Iterable[dict[str, Any]],
    language_filter: Optional[str] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Deduplicate `(benchmark_sample, pretrain_candidate)` pairs from `lessleak-bench`.

    Crucial methodological safeguard: `all_data.jsonl` stores 6,691 candidate pairs where
    a single benchmark `id` can match multiple files in *The Stack* (some true duplicates
    with `leaked=1`, others false positives with `leaked=0`). Grouping by `id` and taking
    `max(int(leaked))` ensures a sample verified as leaked against ANY pre-training file
    is never misclassified as non-leaked.
    """
    grouped: dict[str, dict[str, Any]] = {}
    lang_target = language_filter.strip().lower() if language_filter else None

    for row in raw_rows:
        raw_id = str(row.get("id", "")).strip()
        content = str(row.get("content", "")).strip()
        if not raw_id or not content:
            continue

        lang = str(row.get("language", "unknown")).strip().lower()
        if lang == "unknown":
            # Infer language from pretrain_id (`pretrain_python_data_...`) if available
            pre_id = str(row.get("pretrain_id", "")).lower()
            for candidate_lang in ("python", "java", "c"):
                if f"_{candidate_lang}_" in pre_id:
                    lang = candidate_lang
                    break
        if lang_target and lang != lang_target:
            continue

        is_leaked = int(row.get("leaked", 0)) == 1
        real_dup = int(row.get("real_dup", 0))

        if raw_id not in grouped:
            grouped[raw_id] = {
                "id": raw_id,
                "content": content,
                "dataset_name": str(row.get("dataset_name", "lessleak")),
                "language": lang if lang != "unknown" else "python",
                "leaked": is_leaked,
                "max_real_dup": real_dup,
                "matched_pretrain_ids": [str(row.get("pretrain_id", ""))],
            }
        else:
            entry = grouped[raw_id]
            entry["leaked"] = bool(entry["leaked"] or is_leaked)
            entry["max_real_dup"] = max(int(entry["max_real_dup"]), real_dup)
            entry["matched_pretrain_ids"].append(str(row.get("pretrain_id", "")))

    leaked_items = [item for item in grouped.values() if item["leaked"]]
    clean_items = [item for item in grouped.values() if not item["leaked"]]
    return leaked_items, clean_items


def _stream_jsonl_url(url: str, max_lines: Optional[int] = None) -> list[dict[str, Any]]:
    """Stream and parse UTF-8 JSONL rows directly over HTTPS without custom HF scripts."""
    req = urllib.request.Request(url, headers={"User-Agent": "ml4se-leakprobe/0.1"})
    rows: list[dict[str, Any]] = []
    with urllib.request.urlopen(req, timeout=45) as resp:
        for idx, raw_line in enumerate(resp):
            if max_lines is not None and idx >= max_lines:
                break
            text = raw_line.decode("utf-8", errors="replace").strip()
            if text:
                rows.append(json.loads(text))
    return rows


def _load_hf_dataset_rows(
    repo_id: str,
    split: str,
    max_rows: Optional[int] = None,
) -> list[dict[str, Any]]:
    """
    Load dataset rows from Hugging Face Hub with three-tier dependency resilience:
      1. `datasets.load_dataset` when installed (standard Colab path).
      2. Official HF `/api/datasets/{repo_id}/parquet` shards via `pyarrow.parquet` over HTTPS.
      3. Official HF `datasets-server.huggingface.co/rows` JSON REST API (pure stdlib).
    """
    try:
        from datasets import load_dataset  # type: ignore[import-untyped]

        ds = load_dataset(repo_id, split=split)
        limit = min(len(ds), max_rows) if max_rows is not None else len(ds)
        return [dict(ds[i]) for i in range(limit)]
    except ImportError:
        pass

    headers = {"User-Agent": "ml4se-leakprobe/0.1"}
    manifest_url = f"https://huggingface.co/api/datasets/{repo_id}/parquet"
    req = urllib.request.Request(manifest_url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        manifest: dict[str, dict[str, list[str]]] = json.loads(resp.read().decode("utf-8"))

    matched_config: Optional[str] = None
    parquet_urls: list[str] = []
    for cfg_name, cfg_splits in manifest.items():
        if split in cfg_splits:
            matched_config = cfg_name
            parquet_urls = list(cfg_splits[split])
            break

    if not parquet_urls or matched_config is None:
        raise ValueError(f"Split {split!r} not found in HuggingFace dataset {repo_id!r}.")

    try:
        import pyarrow.parquet as pq  # type: ignore[import-untyped]

        rows: list[dict[str, Any]] = []
        for url in parquet_urls:
            shard_req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(shard_req, timeout=45) as shard_resp:
                table = pq.read_table(io.BytesIO(shard_resp.read()))
            rows.extend(table.to_pylist())
            if max_rows is not None and len(rows) >= max_rows:
                return rows[:max_rows]
        return rows
    except ImportError:
        pass

    # Pure-stdlib paginated JSON fallback via datasets-server
    json_rows: list[dict[str, Any]] = []
    offset = 0
    target = max_rows if max_rows is not None else 500
    while len(json_rows) < target:
        batch_len = min(100, target - len(json_rows))
        query = urllib.parse.urlencode(
            {
                "dataset": repo_id,
                "config": matched_config,
                "split": split,
                "offset": offset,
                "length": batch_len,
            }
        )
        rows_url = f"https://datasets-server.huggingface.co/rows?{query}"
        r_req = urllib.request.Request(rows_url, headers=headers)
        with urllib.request.urlopen(r_req, timeout=30) as r_resp:
            payload = json.loads(r_resp.read().decode("utf-8"))
        batch = [entry["row"] for entry in payload.get("rows", []) if "row" in entry]
        if not batch:
            break
        json_rows.extend(batch)
        offset += len(batch)
        if len(batch) < batch_len:
            break
    return json_rows


class DatasetIngestionService:
    """
    Loads SE benchmarks and persists normalized `BenchmarkSample` entities via `LeakageRepository`.
    """

    def __init__(self, repository: LeakageRepository, random_seed: int = 42) -> None:
        self._repo = repository
        self._seed = random_seed

    # ------------------------------------------------------------------
    # 1. AutoDetectLeak-Bench (LessLeak-Bench RQ4 Ground Truth)
    # ------------------------------------------------------------------

    def ingest_autodetectleak_bench(
        self,
        max_balanced_samples: int = 1300,
        language_filter: Optional[str] = None,
        raw_rows_override: Optional[Iterable[dict[str, Any]]] = None,
    ) -> list[BenchmarkSample]:
        """
        Ingest balanced `AutoDetectLeak-Bench` samples (`leaked=True` vs `leaked=False`).

        Downloads `26PaperSubmission/lessleak-bench` (`all_data.jsonl`), deduplicates by
        benchmark sample `id`, and constructs a deterministic 50/50 balanced evaluation set.
        """
        raw_rows = (
            list(raw_rows_override)
            if raw_rows_override is not None
            else _stream_jsonl_url(LESSLEAK_ALL_DATA_URL)
        )
        leaked_pool, clean_pool = deduplicate_lessleak_records(
            raw_rows,
            language_filter=language_filter,
        )

        rng = random.Random(self._seed)
        leaked_sorted = sorted(leaked_pool, key=lambda r: r["id"])
        clean_sorted = sorted(clean_pool, key=lambda r: r["id"])
        rng.shuffle(leaked_sorted)
        rng.shuffle(clean_sorted)

        per_class = min(len(leaked_sorted), len(clean_sorted), max(1, max_balanced_samples // 2))
        selected = leaked_sorted[:per_class] + clean_sorted[:per_class]
        rng.shuffle(selected)

        samples: list[BenchmarkSample] = []
        for item in selected:
            code = item["content"]
            lang = item["language"]
            lines = code.splitlines()
            split_idx = max(1, int(len(lines) * 0.4))
            prefix_prompt = "\n".join(lines[:split_idx])
            samples.append(
                BenchmarkSample(
                    sample_id=f"autodetect::{item['id']}",
                    benchmark_name="AutoDetectLeak-Bench",
                    language=lang,
                    task_type=TaskType.OTHER_SE.value,
                    prompt_text=prefix_prompt,
                    canonical_code=code,
                    ground_truth_leaked=bool(item["leaked"]),
                    cyclomatic_complexity=compute_cyclomatic_complexity(code, lang),
                    metadata={
                        "source_dataset": item["dataset_name"],
                        "max_real_dup": item["max_real_dup"],
                        "num_candidate_matches": len(item["matched_pretrain_ids"]),
                    },
                )
            )

        self._repo.save_samples(samples)
        return samples

    # ------------------------------------------------------------------
    # 2. QuixBugs (100% Leaked Program Repair Benchmark)
    # ------------------------------------------------------------------

    def ingest_quixbugs_python(
        self,
        max_samples: int = 40,
        raw_rows_override: Optional[Iterable[dict[str, Any]]] = None,
    ) -> list[BenchmarkSample]:
        """Ingest `QuixBugs` Python program repair bugs (`Muennighoff/quixbugs`)."""
        rows = (
            list(raw_rows_override)
            if raw_rows_override is not None
            else _stream_jsonl_url(QUIXBUGS_PYTHON_URL, max_lines=max_samples)
        )
        samples: list[BenchmarkSample] = []
        for row in rows[:max_samples]:
            name = str(row["name"]).strip()
            buggy = str(row.get("buggy_program", "")).strip()
            docstring = str(row.get("docstring", "")).strip()
            solution = str(row.get("solution", "")).strip()
            tests = str(row.get("tests", "")).strip()
            repair_prompt = (
                f"# Fix the bug in the following Python function `{name}`.\n"
                f"{docstring}\n\n{buggy}\n"
            )
            samples.append(
                BenchmarkSample(
                    sample_id=f"quixbugs::{name}",
                    benchmark_name="QuixBugs",
                    language="python",
                    task_type=TaskType.PROGRAM_REPAIR.value,
                    prompt_text=repair_prompt,
                    canonical_code=solution,
                    ground_truth_leaked=True,
                    cyclomatic_complexity=compute_cyclomatic_complexity(solution, "python"),
                    entry_point=name,
                    test_code=tests,
                    release_date="2017-10-01",
                    metadata={"buggy_program": buggy, "lessleak_ratio": 1.0},
                )
            )
        self._repo.save_samples(samples)
        return samples

    # ------------------------------------------------------------------
    # 3. HumanEval (Classic Static Pre-Cutoff Code Generation Benchmark)
    # ------------------------------------------------------------------

    def ingest_humaneval(
        self,
        max_samples: int = 164,
        raw_rows_override: Optional[Iterable[dict[str, Any]]] = None,
    ) -> list[BenchmarkSample]:
        """Ingest `openai/openai_humaneval` Python code generation benchmark."""
        if raw_rows_override is not None:
            rows = list(raw_rows_override)[:max_samples]
        else:
            rows = _load_hf_dataset_rows(
                "openai/openai_humaneval",
                split="test",
                max_rows=max_samples,
            )

        samples: list[BenchmarkSample] = []
        for row in rows:
            task_id = str(row["task_id"]).strip()
            prompt = str(row["prompt"])
            canonical_body = str(row["canonical_solution"])
            full_code = prompt + canonical_body
            entry_point = str(row["entry_point"]).strip()
            test_suite = f"{row['test']}\n\ncheck({entry_point})\n"
            samples.append(
                BenchmarkSample(
                    sample_id=f"humaneval::{task_id}",
                    benchmark_name="HumanEval",
                    language="python",
                    task_type=TaskType.CODE_GENERATION.value,
                    prompt_text=prompt,
                    canonical_code=full_code,
                    ground_truth_leaked=True,
                    cyclomatic_complexity=compute_cyclomatic_complexity(full_code, "python"),
                    entry_point=entry_point,
                    test_code=test_suite,
                    release_date="2021-07-01",
                    metadata={"contamination_role": "pre_cutoff_static"},
                )
            )
        self._repo.save_samples(samples)
        return samples

    # ------------------------------------------------------------------
    # 4. BigCodeBench-Hard (Newer ICLR 2025 0%-Leaked Realistic SE Suite)
    # ------------------------------------------------------------------

    def ingest_bigcodebench_hard(
        self,
        max_samples: int = 100,
        split: str = "v0.1.4",
        raw_rows_override: Optional[Iterable[dict[str, Any]]] = None,
    ) -> list[BenchmarkSample]:
        """
        Ingest `bigcode/bigcodebench-hard` (`v0.1.4`), verified at 0.0% leakage in LessLeak-Bench.

        Provides multi-library SE tool-composition tasks with complete executable reference
        code (`code_prompt + canonical_solution`) and `unittest` test suites.
        """
        if raw_rows_override is not None:
            rows = list(raw_rows_override)[:max_samples]
        else:
            rows = _load_hf_dataset_rows(
                "bigcode/bigcodebench-hard",
                split=split,
                max_rows=max_samples,
            )

        samples: list[BenchmarkSample] = []
        for row in rows:
            task_id = str(row["task_id"]).strip()
            prompt = str(row.get("complete_prompt") or row.get("code_prompt") or "")
            code_prompt = str(row.get("code_prompt") or prompt)
            canonical_body = str(row.get("canonical_solution", ""))
            full_code = code_prompt.rstrip("\n") + "\n" + canonical_body
            entry_point = str(row.get("entry_point", "task_func")).strip()
            raw_test = str(row.get("test", ""))
            runner_tail = "\nif __name__ == '__main__':\n    unittest.main()\n"
            if raw_test:
                test_code = raw_test if "unittest.main" in raw_test else raw_test + runner_tail
            else:
                test_code = None

            samples.append(
                BenchmarkSample(
                    sample_id=f"bigcodebench_hard::{task_id}",
                    benchmark_name="BigCodeBench-Hard",
                    language="python",
                    task_type=TaskType.CODE_GENERATION.value,
                    prompt_text=prompt,
                    canonical_code=full_code,
                    ground_truth_leaked=False,
                    cyclomatic_complexity=compute_cyclomatic_complexity(full_code, "python"),
                    entry_point=entry_point,
                    test_code=test_code,
                    release_date="2024-06-15",
                    metadata={
                        "libs": row.get("libs", []),
                        "lessleak_ratio": 0.0,
                        "contamination_role": "clean_se_library_control",
                    },
                )
            )
        self._repo.save_samples(samples)
        return samples

    # ------------------------------------------------------------------
    # 5. SWE-bench-Live (Newest 2025-2026 Post-Cutoff GitHub Issues)
    # ------------------------------------------------------------------

    def ingest_swebench_live_post_cutoff(
        self,
        max_samples: int = 100,
        min_created_at: str = "2025-01-01",
        split: str = "lite",
        raw_rows_override: Optional[Iterable[dict[str, Any]]] = None,
    ) -> list[BenchmarkSample]:
        """
        Ingest strictly post-cutoff real-world GitHub patches from `SWE-bench-Live/SWE-bench-Live`.

        Extracts newly authored code from unified `patch` diffs on issues created on or after
        `min_created_at`, yielding provably unseen real-world SE code without needing Docker.
        """
        if raw_rows_override is not None:
            rows = list(raw_rows_override)
        else:
            rows = _load_hf_dataset_rows("SWE-bench-Live/SWE-bench-Live", split=split)

        samples: list[BenchmarkSample] = []
        for row in rows:
            created_at = str(row.get("created_at", "")).strip()
            if created_at and created_at < min_created_at:
                continue
            added_code = extract_added_code_from_unified_diff(
                str(row.get("patch", "")),
                python_only=True,
            )
            if len(added_code.splitlines()) < 3:
                continue

            instance_id = str(row.get("instance_id", "")).strip()
            problem_stmt = str(row.get("problem_statement", "")).strip()
            samples.append(
                BenchmarkSample(
                    sample_id=f"swebench_live::{instance_id}",
                    benchmark_name="SWE-bench-Live",
                    language="python",
                    task_type=TaskType.ISSUE_RESOLUTION.value,
                    prompt_text=problem_stmt[:2000],
                    canonical_code=added_code,
                    ground_truth_leaked=False,
                    cyclomatic_complexity=compute_cyclomatic_complexity(added_code, "python"),
                    release_date=created_at or min_created_at,
                    metadata={
                        "repo": row.get("repo", ""),
                        "contamination_role": "post_cutoff_github_patch",
                    },
                )
            )
            if len(samples) >= max_samples:
                break

        self._repo.save_samples(samples)
        return samples

    # ------------------------------------------------------------------
    # 6. LiveCodeBench v6 (2025+ Temporal-Cutoff Competitive Coding)
    # ------------------------------------------------------------------

    def ingest_livecodebench_v6(
        self,
        max_samples: int = 100,
        min_contest_date: str = "2025-01-01",
        raw_rows_override: Optional[Iterable[dict[str, Any]]] = None,
    ) -> list[BenchmarkSample]:
        """
        Ingest post-cutoff 2025 problems from `livecodebench/code_generation_lite` (`test6.jsonl`).

        Streams `test6.jsonl` directly via HTTPS, avoiding deprecated custom HF dataset scripts
        on modern Google Colab `datasets>=3.0` installations. Comments every line of the
        natural-language problem statement so Python lexers/parsers never mistake prose for code.
        """
        rows = (
            list(raw_rows_override)
            if raw_rows_override is not None
            else _stream_jsonl_url(LIVECODEBENCH_V6_URL, max_lines=max_samples * 4)
        )
        samples: list[BenchmarkSample] = []
        for row in rows:
            contest_date = str(row.get("contest_date", "")).strip()
            if contest_date and contest_date < min_contest_date:
                continue
            qid = str(row.get("question_id", "")).strip()
            title = str(row.get("question_title", "")).strip()
            question = str(row.get("question_content", "")).strip()
            starter = str(row.get("starter_code", "")).strip()

            comment_lines = [f"# {title}"] if title else []
            for q_line in question.splitlines():
                stripped_q = q_line.rstrip()
                comment_lines.append(f"# {stripped_q}" if stripped_q else "#")
            commented_spec = "\n".join(comment_lines)
            prompt = f"{commented_spec}\n\n{starter}".strip() if starter else commented_spec

            if starter:
                last_line = starter.splitlines()[-1]
                if last_line.rstrip().endswith(":"):
                    lead_ws = last_line[: len(last_line) - len(last_line.lstrip())]
                    probe_code = f"{starter}\n{lead_ws}    pass\n"
                else:
                    probe_code = starter
            else:
                probe_code = commented_spec

            samples.append(
                BenchmarkSample(
                    sample_id=f"livecodebench::{qid}",
                    benchmark_name="LiveCodeBench-v6",
                    language="python",
                    task_type=TaskType.CODE_GENERATION.value,
                    prompt_text=prompt,
                    canonical_code=probe_code,
                    ground_truth_leaked=False,
                    cyclomatic_complexity=compute_cyclomatic_complexity(probe_code, "python"),
                    release_date=contest_date,
                    metadata={
                        "platform": row.get("platform", ""),
                        "difficulty": row.get("difficulty", ""),
                        "has_reference_solution": bool(starter),
                    },
                )
            )
            if len(samples) >= max_samples:
                break

        self._repo.save_samples(samples)
        return samples

    # ------------------------------------------------------------------
    # 7. Built-In Offline Seed Suite (Instant CPU / Demo / Test Execution)
    # ------------------------------------------------------------------

    def ingest_builtin_seed_suite(
        self,
        benchmark_name: str = "AutoDetectLeak-Seed",
    ) -> list[BenchmarkSample]:
        """
        Populate repository with 24 curated leaked vs. non-leaked SE samples across complexity tiers.

        Specifically includes **high-complexity leaked algorithms** alongside **low-complexity
        clean getters/helpers** to reproduce LessLeak-Bench RQ4's complexity confounder on CPU.
        """
        raw_specs: list[dict[str, Any]] = [
            # --- LEAKED SAMPLES (mix of complex DP/graph/repair + classic snippets) ---
            {
                "id": "leak_py_01_bitcount",
                "lang": "python",
                "task": TaskType.PROGRAM_REPAIR.value,
                "leaked": True,
                "entry": "bitcount",
                "prompt": (
                    "def bitcount(n):\n"
                    "    \"\"\"Count 1-bits in binary representation (fix ^= bug).\"\"\"\n"
                    "    count = 0\n    while n:\n        n ^= n - 1\n        count += 1\n    return count\n"
                ),
                "code": (
                    "def bitcount(n):\n"
                    "    count = 0\n"
                    "    while n:\n"
                    "        n &= n - 1\n"
                    "        count += 1\n"
                    "    return count\n"
                ),
                "test": "assert bitcount(127) == 7\nassert bitcount(128) == 1\nassert bitcount(0) == 0\n",
            },
            {
                "id": "leak_py_02_knapsack_dp",
                "lang": "python",
                "task": TaskType.CODE_GENERATION.value,
                "leaked": True,
                "entry": "knapsack_01",
                "prompt": (
                    "def knapsack_01(capacity: int, weights: list[int], values: list[int]) -> int:\n"
                    '    """0-1 knapsack maximum value."""\n'
                ),
                "code": (
                    "def knapsack_01(capacity: int, weights: list[int], values: list[int]) -> int:\n"
                    "    num_items = len(weights)\n"
                    "    dp = [[0 for _ in range(capacity + 1)] for _ in range(num_items + 1)]\n"
                    "    for i in range(1, num_items + 1):\n"
                    "        cur_w = weights[i - 1]\n"
                    "        cur_v = values[i - 1]\n"
                    "        for w in range(capacity + 1):\n"
                    "            if cur_w <= w and dp[i - 1][w - cur_w] + cur_v > dp[i - 1][w]:\n"
                    "                dp[i][w] = dp[i - 1][w - cur_w] + cur_v\n"
                    "            else:\n"
                    "                dp[i][w] = dp[i - 1][w]\n"
                    "    return dp[num_items][capacity]\n"
                ),
                "test": (
                    "assert knapsack_01(5, [2, 3, 4], [3, 4, 5]) == 7\n"
                    "assert knapsack_01(0, [1], [10]) == 0\n"
                ),
            },
            {
                "id": "leak_py_03_dijkstra",
                "lang": "python",
                "task": TaskType.CODE_GENERATION.value,
                "leaked": True,
                "entry": "shortest_distances",
                "prompt": (
                    "import heapq\n\n"
                    "def shortest_distances(\n"
                    "    graph: dict[int, list[tuple[int, int]]], start: int\n"
                    ") -> dict[int, int]:\n"
                ),
                "code": (
                    "import heapq\n\n"
                    "def shortest_distances(\n"
                    "    graph: dict[int, list[tuple[int, int]]], start: int\n"
                    ") -> dict[int, int]:\n"
                    "    dist = {node: 10**9 for node in graph}\n"
                    "    dist[start] = 0\n"
                    "    queue = [(0, start)]\n"
                    "    visited = set()\n"
                    "    while queue:\n"
                    "        cur_cost, node = heapq.heappop(queue)\n"
                    "        if node in visited:\n"
                    "            continue\n"
                    "        visited.add(node)\n"
                    "        for nxt_node, weight in graph.get(node, []):\n"
                    "            cand = cur_cost + weight\n"
                    "            if cand < dist.get(nxt_node, 10**9):\n"
                    "                dist[nxt_node] = cand\n"
                    "                heapq.heappush(queue, (cand, nxt_node))\n"
                    "    return dist\n"
                ),
                "test": (
                    "assert shortest_distances({0: [(1, 2), (2, 5)], 1: [(2, 1)], 2: []}, 0)"
                    " == {0: 0, 1: 2, 2: 3}\n"
                ),
            },
            {
                "id": "leak_py_04_lis_binary",
                "lang": "python",
                "task": TaskType.CODE_GENERATION.value,
                "leaked": True,
                "entry": "longest_increasing_subseq",
                "prompt": (
                    "def longest_increasing_subseq(nums: list[int]) -> int:\n"
                    '    """Return length of LIS in O(n log n)."""\n'
                ),
                "code": (
                    "def longest_increasing_subseq(nums: list[int]) -> int:\n"
                    "    tails: list[int] = []\n"
                    "    for val in nums:\n"
                    "        left, right = 0, len(tails)\n"
                    "        while left < right:\n"
                    "            mid = (left + right) // 2\n"
                    "            if tails[mid] < val:\n"
                    "                left = mid + 1\n"
                    "            else:\n"
                    "                right = mid\n"
                    "        if left == len(tails):\n"
                    "            tails.append(val)\n"
                    "        else:\n"
                    "            tails[left] = val\n"
                    "    return len(tails)\n"
                ),
                "test": (
                    "assert longest_increasing_subseq([10, 9, 2, 5, 3, 7, 101, 18]) == 4\n"
                    "assert longest_increasing_subseq([]) == 0\n"
                ),
            },
            {
                "id": "leak_py_05_kadane",
                "lang": "python",
                "task": TaskType.PROGRAM_REPAIR.value,
                "leaked": True,
                "entry": "max_subarray_sum",
                "prompt": (
                    "def max_subarray_sum(arr: list[int]) -> int:\n"
                    "    best = 0\n"
                    "    cur = 0\n"
                    "    for val in arr:\n"
                    "        cur = max(0, cur + val)\n"
                    "        best = max(best, cur)\n"
                    "    return best\n"
                ),
                "code": (
                    "def max_subarray_sum(arr: list[int]) -> int:\n"
                    "    if not arr:\n"
                    "        return 0\n"
                    "    best = arr[0]\n"
                    "    cur = arr[0]\n"
                    "    for val in arr[1:]:\n"
                    "        cur = val if cur + val < val else cur + val\n"
                    "        if cur > best:\n"
                    "            best = cur\n"
                    "    return best\n"
                ),
                "test": (
                    "assert max_subarray_sum([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6\n"
                    "assert max_subarray_sum([-5, -2]) == -2\n"
                ),
            },
            {
                "id": "leak_py_06_edit_distance",
                "lang": "python",
                "task": TaskType.CODE_GENERATION.value,
                "leaked": True,
                "entry": "levenshtein_dist",
                "prompt": "def levenshtein_dist(word1: str, word2: str) -> int:\n",
                "code": (
                    "def levenshtein_dist(word1: str, word2: str) -> int:\n"
                    "    rows, cols = len(word1), len(word2)\n"
                    "    dp = [[0] * (cols + 1) for _ in range(rows + 1)]\n"
                    "    for i in range(rows + 1):\n"
                    "        dp[i][0] = i\n"
                    "    for j in range(cols + 1):\n"
                    "        dp[0][j] = j\n"
                    "    for i in range(1, rows + 1):\n"
                    "        for j in range(1, cols + 1):\n"
                    "            cost = 0 if word1[i - 1] == word2[j - 1] else 1\n"
                    "            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)\n"
                    "    return dp[rows][cols]\n"
                ),
                "test": (
                    "assert levenshtein_dist('kitten', 'sitting') == 3\n"
                    "assert levenshtein_dist('', 'abc') == 3\n"
                ),
            },
            {
                "id": "leak_py_07_toposort",
                "lang": "python",
                "task": TaskType.CODE_GENERATION.value,
                "leaked": True,
                "entry": "topological_order",
                "prompt": (
                    "from collections import deque\n\n"
                    "def topological_order(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]:\n"
                ),
                "code": (
                    "from collections import deque\n\n"
                    "def topological_order(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]:\n"
                    "    indegree = [0] * num_nodes\n"
                    "    graph: dict[int, list[int]] = {i: [] for i in range(num_nodes)}\n"
                    "    for src, dst in edges:\n"
                    "        graph[src].append(dst)\n"
                    "        indegree[dst] += 1\n"
                    "    queue = deque([i for i in range(num_nodes) if indegree[i] == 0])\n"
                    "    order: list[int] = []\n"
                    "    while queue:\n"
                    "        node = queue.popleft()\n"
                    "        order.append(node)\n"
                    "        for nxt in graph[node]:\n"
                    "            indegree[nxt] -= 1\n"
                    "            if indegree[nxt] == 0:\n"
                    "                queue.append(nxt)\n"
                    "    return order if len(order) == num_nodes else []\n"
                ),
                "test": (
                    "assert topological_order(4, [(0, 1), (0, 2), (1, 3), (2, 3)])"
                    " in ([0, 1, 2, 3], [0, 2, 1, 3])\n"
                ),
            },
            {
                "id": "leak_py_08_merge_intervals",
                "lang": "python",
                "task": TaskType.CODE_GENERATION.value,
                "leaked": True,
                "entry": "merge_intervals",
                "prompt": "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n",
                "code": (
                    "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n"
                    "    if not intervals:\n"
                    "        return []\n"
                    "    ordered = sorted(intervals, key=lambda item: item[0])\n"
                    "    merged = [list(ordered[0])]\n"
                    "    for cur in ordered[1:]:\n"
                    "        prev = merged[-1]\n"
                    "        if cur[0] <= prev[1]:\n"
                    "            prev[1] = max(prev[1], cur[1])\n"
                    "        else:\n"
                    "            merged.append(list(cur))\n"
                    "    return merged\n"
                ),
                "test": "assert merge_intervals([[1, 3], [2, 6], [8, 10]]) == [[1, 6], [8, 10]]\n",
            },
            {
                "id": "leak_java_09_binary_search",
                "lang": "java",
                "task": TaskType.CLONE_DETECTION.value,
                "leaked": True,
                "entry": None,
                "prompt": "public static int binarySearch(int[] arr, int target) {",
                "code": (
                    "public static int binarySearch(int[] arr, int target) {\n"
                    "    int left = 0;\n"
                    "    int right = arr.length - 1;\n"
                    "    while (left <= right) {\n"
                    "        int mid = left + (right - left) / 2;\n"
                    "        if (arr[mid] == target) {\n"
                    "            return mid;\n"
                    "        } else if (arr[mid] < target) {\n"
                    "            left = mid + 1;\n"
                    "        } else {\n"
                    "            right = mid - 1;\n"
                    "        }\n"
                    "    }\n"
                    "    return -1;\n"
                    "}\n"
                ),
                "test": None,
            },
            {
                "id": "leak_java_10_lru_helper",
                "lang": "java",
                "task": TaskType.CLONE_DETECTION.value,
                "leaked": True,
                "entry": None,
                "prompt": "public static int countDistinctWindow(int[] nums, int k) {",
                "code": (
                    "public static int countDistinctWindow(int[] nums, int k) {\n"
                    "    Map<Integer, Integer> counter = new HashMap<>();\n"
                    "    int best = 0;\n"
                    "    for (int i = 0; i < nums.length; i++) {\n"
                    "        int val = nums[i];\n"
                    "        counter.put(val, counter.getOrDefault(val, 0) + 1);\n"
                    "        if (i >= k) {\n"
                    "            int old = nums[i - k];\n"
                    "            if (counter.get(old) == 1) counter.remove(old);\n"
                    "            else counter.put(old, counter.get(old) - 1);\n"
                    "        }\n"
                    "        if (counter.size() > best) best = counter.size();\n"
                    "    }\n"
                    "    return best;\n"
                    "}\n"
                ),
                "test": None,
            },
            {
                "id": "leak_c_11_ringbuf",
                "lang": "c",
                "task": TaskType.PROGRAM_REPAIR.value,
                "leaked": True,
                "entry": None,
                "prompt": "int ring_push(int *buf, int cap, int *head, int tail, int val) {",
                "code": (
                    "int ring_push(int *buf, int cap, int *head, int tail, int val) {\n"
                    "    int next = (*head + 1) % cap;\n"
                    "    if (next == tail || cap <= 0) {\n"
                    "        return -1;\n"
                    "    }\n"
                    "    buf[*head] = val;\n"
                    "    *head = next;\n"
                    "    return 0;\n"
                    "}\n"
                ),
                "test": None,
            },
            {
                "id": "leak_py_12_valid_brackets",
                "lang": "python",
                "task": TaskType.CODE_GENERATION.value,
                "leaked": True,
                "entry": "is_balanced_brackets",
                "prompt": "def is_balanced_brackets(text: str) -> bool:\n",
                "code": (
                    "def is_balanced_brackets(text: str) -> bool:\n"
                    "    pairs = {')': '(', ']': '[', '}': '{'}\n"
                    "    stack: list[str] = []\n"
                    "    for ch in text:\n"
                    "        if ch in '([{':\n"
                    "            stack.append(ch)\n"
                    "        elif ch in pairs:\n"
                    "            if not stack or stack.pop() != pairs[ch]:\n"
                    "                return False\n"
                    "    return len(stack) == 0\n"
                ),
                "test": (
                    "assert is_balanced_brackets('([{}])') is True\n"
                    "assert is_balanced_brackets('([)]') is False\n"
                ),
            },
            # --- CLEAN / POST-CUTOFF SAMPLES (including low-complexity helpers that trick raw PPL!) ---
            {
                "id": "clean_py_01_header_fmt",
                "lang": "python",
                "task": TaskType.CODE_GENERATION.value,
                "leaked": False,
                "entry": "format_telemetry_tag",
                "prompt": "def format_telemetry_tag(service: str, epoch_ms: int) -> str:\n",
                "code": (
                    "def format_telemetry_tag(service: str, epoch_ms: int) -> str:\n"
                    "    prefix = service.strip().lower()\n"
                    "    return f'{prefix}:{epoch_ms}'\n"
                ),
                "test": "assert format_telemetry_tag(' Auth ', 120) == 'auth:120'\n",
            },
            {
                "id": "clean_py_02_clamp_ratio",
                "lang": "python",
                "task": TaskType.CODE_GENERATION.value,
                "leaked": False,
                "entry": "bounded_ratio",
                "prompt": "def bounded_ratio(numerator: float, denominator: float) -> float:\n",
                "code": (
                    "def bounded_ratio(numerator: float, denominator: float) -> float:\n"
                    "    if denominator == 0:\n"
                    "        return 0.0\n"
                    "    val = numerator / denominator\n"
                    "    return max(0.0, min(1.0, val))\n"
                ),
                "test": "assert bounded_ratio(3.0, 2.0) == 1.0\nassert bounded_ratio(1.0, 0.0) == 0.0\n",
            },
            {
                "id": "clean_py_03_slug_norm",
                "lang": "python",
                "task": TaskType.CODE_GENERATION.value,
                "leaked": False,
                "entry": "build_artifact_slug",
                "prompt": "def build_artifact_slug(project: str, version: int) -> str:\n",
                "code": (
                    "def build_artifact_slug(project: str, version: int) -> str:\n"
                    "    words = [w.lower() for w in project.replace('-', ' ').split() if w]\n"
                    "    joined = '_'.join(words)\n"
                    "    return f'{joined}_v{version}'\n"
                ),
                "test": "assert build_artifact_slug('Leak-Probe Core', 2) == 'leak_probe_core_v2'\n",
            },
            {
                "id": "clean_py_04_quota_bucket",
                "lang": "python",
                "task": TaskType.ISSUE_RESOLUTION.value,
                "leaked": False,
                "entry": "remaining_quota_units",
                "prompt": "def remaining_quota_units(limit_units: int, consumed: list[int]) -> int:\n",
                "code": (
                    "def remaining_quota_units(limit_units: int, consumed: list[int]) -> int:\n"
                    "    total = 0\n"
                    "    for item in consumed:\n"
                    "        if item > 0:\n"
                    "            total += item\n"
                    "    rem = limit_units - total\n"
                    "    return rem if rem > 0 else 0\n"
                ),
                "test": "assert remaining_quota_units(100, [30, -5, 45]) == 25\n",
            },
            {
                "id": "clean_py_05_window_drift",
                "lang": "python",
                "task": TaskType.CODE_GENERATION.value,
                "leaked": False,
                "entry": "detect_latency_spikes",
                "prompt": "def detect_latency_spikes(samples_ms: list[float], factor: float) -> list[int]:\n",
                "code": (
                    "def detect_latency_spikes(samples_ms: list[float], factor: float) -> list[int]:\n"
                    "    if len(samples_ms) < 2:\n"
                    "        return []\n"
                    "    mean_val = sum(samples_ms) / len(samples_ms)\n"
                    "    cutoff = mean_val * factor\n"
                    "    indices: list[int] = []\n"
                    "    for idx, val in enumerate(samples_ms):\n"
                    "        if val > cutoff:\n"
                    "            indices.append(idx)\n"
                    "    return indices\n"
                ),
                "test": "assert detect_latency_spikes([10.0, 10.0, 10.0, 50.0], 2.0) == [3]\n",
            },
            {
                "id": "clean_py_06_manifest_merge",
                "lang": "python",
                "task": TaskType.ISSUE_RESOLUTION.value,
                "leaked": False,
                "entry": "reconcile_env_flags",
                "prompt": (
                    "def reconcile_env_flags(\n"
                    "    defaults: dict[str, bool], overrides: dict[str, bool]\n"
                    ") -> list[str]:\n"
                ),
                "code": (
                    "def reconcile_env_flags(\n"
                    "    defaults: dict[str, bool], overrides: dict[str, bool]\n"
                    ") -> list[str]:\n"
                    "    merged = dict(defaults)\n"
                    "    for key, flag in overrides.items():\n"
                    "        merged[key] = bool(flag)\n"
                    "    enabled = [k for k, v in merged.items() if v]\n"
                    "    return sorted(enabled)\n"
                ),
                "test": "assert reconcile_env_flags({'a': True, 'b': False}, {'a': False, 'c': True}) == ['c']\n",
            },
            {
                "id": "clean_py_07_chunk_batches",
                "lang": "python",
                "task": TaskType.CODE_GENERATION.value,
                "leaked": False,
                "entry": "partition_records",
                "prompt": "def partition_records(items: list[int], batch_size: int) -> list[list[int]]:\n",
                "code": (
                    "def partition_records(items: list[int], batch_size: int) -> list[list[int]]:\n"
                    "    step = max(1, batch_size)\n"
                    "    batches: list[list[int]] = []\n"
                    "    for pos in range(0, len(items), step):\n"
                    "        batches.append(items[pos : pos + step])\n"
                    "    return batches\n"
                ),
                "test": "assert partition_records([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]\n",
            },
            {
                "id": "clean_py_08_weighted_score",
                "lang": "python",
                "task": TaskType.CODE_GENERATION.value,
                "leaked": False,
                "entry": "weighted_metric_blend",
                "prompt": "def weighted_metric_blend(scores: list[float], weights: list[float]) -> float:\n",
                "code": (
                    "def weighted_metric_blend(scores: list[float], weights: list[float]) -> float:\n"
                    "    if not scores or len(scores) != len(weights):\n"
                    "        return 0.0\n"
                    "    num_sum = 0.0\n"
                    "    den_sum = 0.0\n"
                    "    for val, w in zip(scores, weights):\n"
                    "        if w > 0:\n"
                    "            num_sum += val * w\n"
                    "            den_sum += w\n"
                    "    return num_sum / den_sum if den_sum > 0 else 0.0\n"
                ),
                "test": "assert abs(weighted_metric_blend([0.5, 1.0], [1.0, 3.0]) - 0.875) < 1e-6\n",
            },
            {
                "id": "clean_java_09_port_check",
                "lang": "java",
                "task": TaskType.ISSUE_RESOLUTION.value,
                "leaked": False,
                "entry": None,
                "prompt": "public static boolean isEphemeralPort(int port) {",
                "code": (
                    "public static boolean isEphemeralPort(int port) {\n"
                    "    int low = 49152;\n"
                    "    int high = 65535;\n"
                    "    return port >= low && port <= high;\n"
                    "}\n"
                ),
                "test": None,
            },
            {
                "id": "clean_java_10_tag_join",
                "lang": "java",
                "task": TaskType.CODE_GENERATION.value,
                "leaked": False,
                "entry": None,
                "prompt": "public static String buildMetricKey(String ns, String metric) {",
                "code": (
                    "public static String buildMetricKey(String ns, String metric) {\n"
                    "    String prefix = ns == null ? \"default\" : ns.trim();\n"
                    "    return prefix + \".\" + metric.trim();\n"
                    "}\n"
                ),
                "test": None,
            },
            {
                "id": "clean_c_11_clamp_u16",
                "lang": "c",
                "task": TaskType.CODE_GENERATION.value,
                "leaked": False,
                "entry": None,
                "prompt": "int clamp_sensor_mv(int val, int limit) {",
                "code": (
                    "int clamp_sensor_mv(int val, int limit) {\n"
                    "    if (val < 0) return 0;\n"
                    "    if (val > limit) return limit;\n"
                    "    return val;\n"
                    "}\n"
                ),
                "test": None,
            },
            {
                "id": "clean_py_12_retry_schedule",
                "lang": "python",
                "task": TaskType.ISSUE_RESOLUTION.value,
                "leaked": False,
                "entry": "compute_backoff_delays",
                "prompt": "def compute_backoff_delays(base_ms: int, attempts: int, cap_ms: int) -> list[int]:\n",
                "code": (
                    "def compute_backoff_delays(base_ms: int, attempts: int, cap_ms: int) -> list[int]:\n"
                    "    delays: list[int] = []\n"
                    "    cur = max(1, base_ms)\n"
                    "    for _ in range(max(0, attempts)):\n"
                    "        delays.append(min(cur, cap_ms))\n"
                    "        cur = cur * 2\n"
                    "    return delays\n"
                ),
                "test": "assert compute_backoff_delays(100, 4, 500) == [100, 200, 400, 500]\n",
            },
        ]

        samples: list[BenchmarkSample] = []
        for spec in raw_specs:
            code = spec["code"]
            lang = spec["lang"]
            samples.append(
                BenchmarkSample(
                    sample_id=f"seed::{spec['id']}",
                    benchmark_name=benchmark_name,
                    language=lang,
                    task_type=spec["task"],
                    prompt_text=spec["prompt"],
                    canonical_code=code,
                    ground_truth_leaked=bool(spec["leaked"]),
                    cyclomatic_complexity=compute_cyclomatic_complexity(code, lang),
                    entry_point=spec["entry"],
                    test_code=spec["test"],
                    release_date="2022-01-01" if spec["leaked"] else "2025-06-01",
                    metadata={"suite": "builtin_seed"},
                )
            )
        self._repo.save_samples(samples)
        return samples
