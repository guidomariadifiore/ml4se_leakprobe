"""
Tests for Complexity-Preserving Sub-Token Identifier Perturbation (`ast_perturbation.py`).

Verifies exact McCabe cyclomatic complexity invariance, Python syntax & runtime
semantics preservation, keyword-argument & attribute safety, and Java/C support.
"""

from __future__ import annotations

import ast

import pytest

from leakprobe.persistence.memory_repository import InMemoryLeakageRepository
from leakprobe.services.ast_perturbation import (
    ASTPerturbationService,
    compute_cyclomatic_complexity,
)
from leakprobe.services.dataset_loader import DatasetIngestionService
from leakprobe.services.execution_sandbox import run_python_code_with_tests


def test_complexity_invariance_and_functional_equivalence_across_seed_suite() -> None:
    """Every perturbed seed snippet must preserve exact McCabe complexity and pass its tests."""
    repo = InMemoryLeakageRepository()
    loader = DatasetIngestionService(repo)
    samples = loader.ingest_builtin_seed_suite()

    pert_service = ASTPerturbationService(repo, target_perturbation_ratio=0.35)
    pairs = pert_service.generate_and_persist_twins()

    assert len(pairs) == len(samples)
    for sample, pair in zip(samples, pairs):
        assert pair.orig_complexity == pair.pert_complexity
        assert pair.complexity_delta == 0.0
        assert pair.syntax_valid is True
        assert pair.perturbed_code != pair.original_code

        if sample.language == "python":
            # Must parse cleanly as valid Python
            ast.parse(pair.perturbed_code)
            # If sample has unit tests, perturbed canonical code MUST still pass 100%!
            if sample.test_code:
                passed, _, err_type, err_msg = run_python_code_with_tests(
                    candidate_code=pair.perturbed_code,
                    test_code=sample.test_code,
                    entry_point=sample.entry_point,
                )
                assert passed is True, (
                    f"Perturbed code broke semantics on {sample.sample_id}: "
                    f"{err_type}: {err_msg}\n{pair.perturbed_code}"
                )


def test_keyword_args_attributes_and_imports_are_never_corrupted() -> None:
    """
    Critical edge case: when a local variable shares a name with a keyword argument
    (`mode`) or method/attribute (`.count`), only the local variable references are renamed.
    """
    tricky_code = (
        "import math\n"
        "from collections import Counter\n\n"
        "def analyze_tokens(items: list[str], mode: str = 'fast') -> int:\n"
        "    count = items.count('a')\n"
        "    local_mode = mode.strip()\n"
        "    total = int(round(math.sqrt(count + len(local_mode)), ndigits=0))\n"
        "    freq = Counter(items)\n"
        "    if total > 0 and local_mode == 'fast':\n"
        "        return total + freq.get('a', 0)\n"
        "    return 0\n"
    )
    repo = InMemoryLeakageRepository()
    service = ASTPerturbationService(repo, target_perturbation_ratio=1.0)
    perturbed, mapping, _, syntax_ok = service.perturb_code_snippet(
        code=tricky_code,
        language="python",
        sample_id="tricky_1",
        entry_point="analyze_tokens",
    )

    assert syntax_ok is True
    assert "count" in mapping
    assert "local_mode" in mapping
    # Imports & entry_point & entry_point signature params must NOT be renamed
    assert "math" not in mapping
    assert "Counter" not in mapping
    assert "analyze_tokens" not in mapping
    assert "mode" not in mapping
    # Attribute `.count('a')` and keyword arg `ndigits=0` must stay intact!
    assert ".count('a')" in perturbed
    assert "ndigits=0" in perturbed

    # Verify runtime execution including keyword-arg invocation on entry_point
    test_suite = "assert analyze_tokens(['a', 'b', 'a'], mode='fast') > 0\n"
    passed, _, err, msg = run_python_code_with_tests(
        candidate_code=perturbed,
        test_code=test_suite,
        entry_point="analyze_tokens",
    )
    assert passed is True, f"{err}: {msg}\n{perturbed}"


def test_indented_body_and_modern_python_constructs() -> None:
    """Verify indented HumanEval-style bodies, match/case, and comments with keywords."""
    indented_body = (
        "    # comment mentioning if while for and or\n"
        "    res = [val * 2 for val in range(5) if val % 2 == 0]\n"
        "    return sum(res)\n"
    )
    psi_before = compute_cyclomatic_complexity(indented_body, "python")
    assert psi_before == 3.0  # 1 + comprehension + 1 `if` filter

    repo = InMemoryLeakageRepository()
    service = ASTPerturbationService(repo, target_perturbation_ratio=1.0)
    perturbed, mapping, _, _ = service.perturb_code_snippet(
        indented_body,
        language="python",
        sample_id="indent_test",
    )
    assert "res" in mapping or "val" in mapping
    assert compute_cyclomatic_complexity(perturbed, "python") == psi_before

    match_code = (
        "def classify_http(status_code: int) -> str:\n"
        "    label = 'unknown'\n"
        "    match status_code:\n"
        "        case 200:\n"
        "            label = 'ok'\n"
        "        case 404:\n"
        "            label = 'missing'\n"
        "        case _:\n"
        "            label = 'other'\n"
        "    return label\n"
    )
    assert compute_cyclomatic_complexity(match_code, "python") == 4.0


def test_empty_and_invalid_perturbation_inputs() -> None:
    """Verify boundary values and invalid ratio configuration."""
    repo = InMemoryLeakageRepository()
    with pytest.raises(ValueError):
        ASTPerturbationService(repo, target_perturbation_ratio=0.0)
    with pytest.raises(ValueError):
        ASTPerturbationService(repo, target_perturbation_ratio=1.5)

    service = ASTPerturbationService(repo, target_perturbation_ratio=0.25)
    pert, mapping, total, ok = service.perturb_code_snippet("   \n  ", language="python")
    assert pert == "   \n  "
    assert mapping == {}
    assert total == 0
    assert ok is True
    assert compute_cyclomatic_complexity("", "python") == 1.0


def test_helper_kwargs_debug_fstrings_and_prose_protection() -> None:
    """
    Regression tests for helper keyword arguments, PEP 701 debug f-strings (`f'{val=}'`),
    strict `allow_param_renaming=False` import/param protection, and prose safety.
    """
    repo = InMemoryLeakageRepository()
    service = ASTPerturbationService(repo, target_perturbation_ratio=1.0)

    # 1. Helper called with keyword argument must never desync signature vs. call site
    code_kw = (
        "def helper(val=1):\n"
        "    return val * 2\n\n"
        "def entry(nums):\n"
        "    val = helper(val=5)\n"
        "    out = val + len(nums)\n"
        "    return out\n"
    )
    pert_kw, map_kw, _, _ = service.perturb_code_snippet(
        code_kw, language="python", sample_id="reg_kw", entry_point="entry"
    )
    assert "out" in map_kw
    assert "val" not in map_kw
    passed_kw, _, err_kw, msg_kw = run_python_code_with_tests(
        pert_kw, "assert entry([1, 2]) == 12\n", entry_point="entry"
    )
    assert passed_kw is True, f"{err_kw}: {msg_kw}\n{pert_kw}"

    # 2. PEP 701 debug f-string `f'{val=}'` must preserve literal `val=` output
    code_fstr = (
        "def fmt(x):\n"
        "    val = x + 1\n"
        "    width = 4\n"
        "    s1 = f'{val:{width}d}'\n"
        "    s2 = f'{val=}'\n"
        "    return s1, s2\n"
    )
    pert_fstr, map_fstr, _, _ = service.perturb_code_snippet(
        code_fstr, language="python", sample_id="reg_fstr", entry_point="fmt"
    )
    assert "val" not in map_fstr
    assert "width" in map_fstr
    passed_f, _, err_f, msg_f = run_python_code_with_tests(
        pert_fstr,
        "assert fmt(2) == ('   3', 'val=3')\n",
        entry_point="fmt",
    )
    assert passed_f is True, f"{err_f}: {msg_f}\n{pert_fstr}"

    # 3. `allow_param_renaming=False` must never rename imported aliases or parameters
    code_param = "import math as a\n\ndef tiny(a, b):\n    return b + 1\n"
    pert_p, map_p, _, _ = service.perturb_code_snippet(
        code_param,
        language="python",
        sample_id="reg_param",
        entry_point=None,
        allow_param_renaming=False,
    )
    assert map_p == {}
    assert pert_p == code_param

    # 4. Plain natural-language prose marked as Python must never be lexically corrupted
    prose = "There is a grid of size 9 by 9.\nFind the number of values in the grid."
    pert_prose, map_prose, _, _ = service.perturb_code_snippet(
        prose, language="python", sample_id="reg_prose"
    )
    assert map_prose == {}
    assert pert_prose == prose


def test_code_generation_prompts_receive_perturbed_twins() -> None:
    """Every executable Python sample in the seed suite must get a distinct perturbed_prompt."""
    repo = InMemoryLeakageRepository()
    loader = DatasetIngestionService(repo)
    samples = loader.ingest_builtin_seed_suite()
    service = ASTPerturbationService(repo, target_perturbation_ratio=0.35)
    pairs = [service.build_pair_for_sample(s) for s in samples]

    py_exec = [(s, p) for s, p in zip(samples, pairs) if s.language == "python" and s.test_code]
    assert len(py_exec) == 18
    for sample, pair in py_exec:
        assert pair.perturbed_prompt != pair.original_prompt, (
            f"Prompt was not perturbed for {sample.sample_id}: {pair.original_prompt!r}"
        )
