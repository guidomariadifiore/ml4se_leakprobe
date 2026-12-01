"""
Mathematical & Behavioral Tests for Black-Box Probes and LLM Backends (`probes.py`, `llm_backends.py`).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from leakprobe.config import ProbeConfig
from leakprobe.models.llm_backends import (
    SimulatedLLMBackend,
    TokenDistributionAnalysis,
    extract_code_from_generation,
)
from leakprobe.persistence.memory_repository import InMemoryLeakageRepository
from leakprobe.services.dataset_loader import DatasetIngestionService
from leakprobe.services.probes import (
    BlackBoxProbeEngine,
    compute_ast_perturbation_contrast,
    compute_cdd_peakedness,
    compute_codec_score,
    compute_min_k_plus_plus,
    compute_min_k_prob,
    compute_perplexity,
    compute_zlib_normalized_score,
    normalized_levenshtein_similarity,
)


def test_probe_formulas_against_analytical_values() -> None:
    """Check PPL, Min-K%, Min-K%++, Zlib, Levenshtein, CDD, CoDeC, and AST-Delta-MinK."""
    lps = np.array([-0.1, -0.2, -0.3, -2.0, -3.0], dtype=np.float64)
    expected_ppl = math.exp(-float(np.mean(lps)))
    assert math.isclose(compute_perplexity(lps), expected_ppl, rel_tol=1e-9)

    # Bottom 20% of 5 tokens = 1 lowest token = -3.0
    assert math.isclose(compute_min_k_prob(lps, k_percent=20.0), -3.0, rel_tol=1e-9)
    # Bottom 40% of 5 tokens = 2 lowest tokens = mean(-3.0, -2.0) = -2.5
    assert math.isclose(compute_min_k_prob(lps, k_percent=40.0), -2.5, rel_tol=1e-9)

    mus = np.array([-1.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float64)
    sigmas = np.array([0.5, 0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    # Standardized z_5 = (-3.0 - (-1.0)) / 0.5 = -4.0
    assert math.isclose(compute_min_k_plus_plus(lps, mus, sigmas, k_percent=20.0), -4.0, rel_tol=1e-5)

    zlib_val = compute_zlib_normalized_score("def foo(x): return x + 1", lps)
    assert zlib_val < 0.0 and np.isfinite(zlib_val)

    assert normalized_levenshtein_similarity("return count", "return count") == 1.0
    assert normalized_levenshtein_similarity("", "") == 1.0
    assert normalized_levenshtein_similarity("abc", "") == 0.0
    assert 0.4 < normalized_levenshtein_similarity("kitten", "sitting") < 0.6

    # CDD peakedness: identical completions -> 1.0; completely different -> near 0.0
    assert math.isclose(compute_cdd_peakedness("return a", ["return a", "return a"]), 1.0)
    assert compute_cdd_peakedness("return a", ["xyz 123 !@#", "qqq www eee"]) < 0.2

    orig_dist = TokenDistributionAnalysis(["a", "b"], np.array([-0.2, -0.4]), np.array([-1.0, -1.0]), np.array([0.5, 0.5]))
    pert_dist = TokenDistributionAnalysis(["x", "y"], np.array([-1.2, -1.4]), np.array([-1.0, -1.0]), np.array([0.5, 0.5]))
    d_mink, d_mink_pp, lr = compute_ast_perturbation_contrast(orig_dist, pert_dist, k_percent=50.0)
    assert math.isclose(d_mink, (-0.4) - (-1.4))
    assert d_mink_pp > 0.0
    assert math.isclose(lr, (-0.3) - (-1.3))

    codec = compute_codec_score(orig_dist, pert_dist)
    assert math.isclose(codec, 1.0)


def test_probe_edge_cases_and_numerical_stability() -> None:
    """Verify empty inputs, extreme negative log-probs, zero std-dev, and invalid k%."""
    assert math.isinf(compute_perplexity(np.array([])))
    # Extreme NLL (-5000) must clamp safely without raising math.exp OverflowError
    assert np.isfinite(compute_perplexity(np.array([-5000.0, -5000.0])))

    # Zero std-dev must be stabilized by `eps` without NaN or ZeroDivisionError
    z_zero_std = compute_min_k_plus_plus(
        np.array([-1.0, -2.0]),
        np.array([-1.0, -1.0]),
        np.array([0.0, 0.0]),
        k_percent=50.0,
    )
    assert np.isfinite(z_zero_std)

    with pytest.raises(ValueError):
        compute_min_k_prob(np.array([-1.0]), k_percent=0.0)
    with pytest.raises(ValueError):
        compute_min_k_plus_plus(np.array([-1.0]), np.array([-1.0, -2.0]), np.array([1.0]), k_percent=20.0)


def test_reasoning_and_harmony_code_extraction() -> None:
    """Verify `gpt-oss-20b` Harmony channels and `<think>` blocks are stripped cleanly."""
    harmony_output = (
        "<|channel|>analysis<|message|>We need to fix ^= into &=.<|end|>"
        "<|channel|>final<|message|>```python\ndef bitcount(n):\n    return bin(n).count('1')\n```"
    )
    extracted = extract_code_from_generation(harmony_output)
    assert extracted == "def bitcount(n):\n    return bin(n).count('1')"

    think_output = "<think>Let's reason step by step...</think>\ndef f(x):\n    return x * 2\n"
    assert extract_code_from_generation(think_output) == "def f(x):\n    return x * 2"


def test_checkpoint_resumption_skips_already_scored_samples() -> None:
    """Verify `skip_existing=True` only runs forward passes on unscored samples."""
    repo = InMemoryLeakageRepository()
    loader = DatasetIngestionService(repo)
    all_samples = loader.ingest_builtin_seed_suite()

    # First ingest only 6 samples into a fresh repo
    partial_repo = InMemoryLeakageRepository()
    partial_repo.save_samples(all_samples[:6])

    sim = SimulatedLLMBackend("qwen", memorized_samples=all_samples)
    engine = BlackBoxProbeEngine(partial_repo, config=ProbeConfig(cdd_num_samples=2))

    first_batch = engine.run_probes_for_model(sim, checkpoint_every=2)
    assert len(first_batch) == 6

    # Mutate one persisted score slightly to prove `skip_existing=True` does NOT overwrite it
    sentinel = first_batch[0]
    sentinel.perplexity = 777.0
    partial_repo.save_probe_scores([sentinel])

    # Add 4 new samples and resume
    partial_repo.save_samples(all_samples[6:10])
    resumed_batch = engine.run_probes_for_model(sim, skip_existing=True, checkpoint_every=2)
    assert len(resumed_batch) == 10
    preserved = [r for r in resumed_batch if r.sample_id == sentinel.sample_id][0]
    assert preserved.perplexity == 777.0


def test_harmony_stripped_and_truncated_reasoning_extraction() -> None:
    """Verify `gpt-oss-20b` Harmony edge cases (leading `final`, truncated `analysis`)."""
    # When decoded with skip_special_tokens=True after prompt ending in <|start|>assistant
    assert (
        extract_code_from_generation("finaldef f(x):\n    return x + 1\n")
        == "def f(x):\n    return x + 1"
    )
    # Truncated inside analysis channel before reaching final channel
    truncated_harmony = (
        "<|channel|>analysis<|message|>Thinking through edge cases...\n"
    )
    assert extract_code_from_generation(truncated_harmony) == ""


def test_huggingface_backend_mock_token_alignment_and_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verify `HuggingFaceCausalLMBackend` on mocked tensors/tokenizers:
      1. Exact target-token count parity between unconditional and conditional `CoDeC` scoring
         even on no-BOS tokenizers (`Qwen` / `StarCoder`) and under `max_tokens` truncation.
      2. Filtering of unused `token_type_ids` before `model.generate(...)`.
      3. Omission of duplicate `quantization_config` when falling back to `-bnb-4bit` mirrors.
    """
    import sys
    import types

    from leakprobe.models.llm_backends import HuggingFaceCausalLMBackend

    class _FakeTensor:
        def __init__(self, arr: np.ndarray, device: str = "cpu") -> None:
            self.arr = np.asarray(arr)
            self.device = device

        @property
        def shape(self) -> tuple[int, ...]:
            return self.arr.shape

        def to(self, dev: str) -> "_FakeTensor":
            return _FakeTensor(self.arr, dev)

        def __getitem__(self, idx: object) -> object:
            res = self.arr[idx]  # type: ignore[index]
            return _FakeTensor(res, self.device) if isinstance(res, np.ndarray) else res

        def float(self) -> "_FakeTensor":
            return _FakeTensor(self.arr.astype(np.float32), self.device)

        def exp(self) -> "_FakeTensor":
            return _FakeTensor(np.exp(self.arr), self.device)

        def unsqueeze(self, dim: int) -> "_FakeTensor":
            return _FakeTensor(np.expand_dims(self.arr, axis=dim), self.device)

        def squeeze(self, dim: int) -> "_FakeTensor":
            return _FakeTensor(np.squeeze(self.arr, axis=dim), self.device)

        def gather(self, dim: int, index: "_FakeTensor") -> "_FakeTensor":
            return _FakeTensor(np.take_along_axis(self.arr, index.arr, axis=dim), self.device)

        def sum(self, dim: int = -1) -> "_FakeTensor":
            return _FakeTensor(np.sum(self.arr, axis=dim), self.device)

        def __sub__(self, other: object) -> "_FakeTensor":
            o = other.arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(self.arr - o, self.device)

        def __mul__(self, other: object) -> "_FakeTensor":
            o = other.arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(self.arr * o, self.device)

        def __gt__(self, other: float) -> "_FakeTensor":
            return _FakeTensor(self.arr > other, self.device)

        def pow(self, p: float) -> "_FakeTensor":
            return _FakeTensor(np.power(self.arr, p), self.device)

        def clamp_min(self, m: float) -> "_FakeTensor":
            return _FakeTensor(np.maximum(self.arr, m), self.device)

        def sqrt(self) -> "_FakeTensor":
            return _FakeTensor(np.sqrt(self.arr), self.device)

        def cpu(self) -> "_FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return np.asarray(self.arr)

        def tolist(self) -> object:
            return self.arr.tolist()

        def __iter__(self):  # type: ignore[no-untyped-def]
            for row in self.arr:
                yield _FakeTensor(row, self.device)

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None)  # type: ignore[attr-defined]
    fake_torch.float16 = "fp16"  # type: ignore[attr-defined]
    fake_torch.float32 = "fp32"  # type: ignore[attr-defined]
    fake_torch.long = np.int64  # type: ignore[attr-defined]
    fake_torch.tensor = lambda data, dtype=None, device="cpu": _FakeTensor(np.asarray(data, dtype=dtype or np.int64), device)  # type: ignore[attr-defined]
    fake_torch.zeros_like = lambda t: _FakeTensor(np.zeros_like(t.arr), t.device)  # type: ignore[attr-defined]
    fake_torch.where = lambda cond, a, b: _FakeTensor(np.where(cond.arr, a.arr, b.arr), a.device)  # type: ignore[attr-defined]

    def _log_softmax(t: _FakeTensor, dim: int = -1) -> _FakeTensor:
        shifted = t.arr - np.max(t.arr, axis=dim, keepdims=True)
        return _FakeTensor(shifted - np.log(np.sum(np.exp(shifted), axis=dim, keepdims=True)), t.device)

    fake_torch.log_softmax = _log_softmax  # type: ignore[attr-defined]

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: object) -> bool:
            return False

    fake_torch.no_grad = _NoGrad  # type: ignore[attr-defined]

    class _NoBosTokenizer:
        pad_token = None
        eos_token = "<eos>"
        pad_token_id = 1
        bos_token_id = None
        eos_token_id = 1
        chat_template = "mock"

        def __call__(
            self,
            text: str,
            return_tensors: object = None,
            add_special_tokens: bool = True,
            truncation: bool = True,
            max_length: int = 512,
        ) -> dict[str, object]:
            ids = [ord(w[0]) % 14 + 2 for w in text.split()][:max_length]
            if return_tensors == "pt":
                return {
                    "input_ids": _FakeTensor(np.array([ids])),
                    "attention_mask": _FakeTensor(np.ones((1, len(ids)), dtype=np.int64)),
                    "token_type_ids": _FakeTensor(np.zeros((1, len(ids)), dtype=np.int64)),
                }
            return {"input_ids": ids}

        def decode(self, ids: object, skip_special_tokens: bool = True) -> str:
            arr = ids.tolist() if isinstance(ids, _FakeTensor) else list(ids)  # type: ignore[arg-type]
            if not skip_special_tokens and arr == [18, 19]:
                return "<|channel|>final<|message|>```python\ndef f(x):\n    return x\n```<|return|>"
            return " ".join(f"t{i}" for i in arr)

        def apply_chat_template(self, messages: object, **kwargs: object) -> dict[str, _FakeTensor]:
            return {
                "input_ids": _FakeTensor(np.array([[2, 3]])),
                "attention_mask": _FakeTensor(np.array([[1, 1]])),
                "token_type_ids": _FakeTensor(np.array([[0, 0]])),
            }

    loaded_kwargs_record: dict[str, object] = {}

    class _StrictModel:
        device = "cpu"

        def eval(self) -> None:
            pass

        def __call__(self, input_ids: _FakeTensor, use_cache: bool = False) -> object:
            seq_len = input_ids.shape[-1]
            return types.SimpleNamespace(logits=_FakeTensor(np.zeros((1, seq_len, 20), dtype=np.float32)))

        def generate(self, **kwargs: object) -> _FakeTensor:
            if "token_type_ids" in kwargs:
                raise ValueError("Unexpected token_type_ids passed to generate()")
            inp = kwargs["input_ids"].arr  # type: ignore[attr-defined]
            return _FakeTensor(np.concatenate([inp, np.array([[18, 19]])], axis=-1))

    def _load_tok(candidate: str, **kwargs: object) -> _NoBosTokenizer:
        if candidate.startswith("meta-llama/"):
            raise OSError("Gated repo")
        return _NoBosTokenizer()

    def _load_mdl(candidate: str, **kwargs: object) -> _StrictModel:
        loaded_kwargs_record["candidate"] = candidate
        loaded_kwargs_record.update(kwargs)
        return _StrictModel()

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=_load_tok)  # type: ignore[attr-defined]
    fake_tf.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=_load_mdl)  # type: ignore[attr-defined]
    fake_tf.BitsAndBytesConfig = lambda **kw: kw  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    # 1. Verify Llama fallback to `unsloth/...-bnb-4bit` strips duplicate quantization_config
    llama_backend = HuggingFaceCausalLMBackend("llama")
    assert "4bit" in str(loaded_kwargs_record["candidate"])
    assert "quantization_config" not in loaded_kwargs_record

    # 2. Verify unconditional vs conditional target-token length parity
    target = "def foo ( x ) : return x + 1"  # 10 space-separated tokens
    uncond = llama_backend.analyze_token_probabilities(target, max_tokens=20)
    cond = llama_backend.analyze_conditional_suffix_probabilities("a b c d e f", target, max_tokens=20)
    assert len(uncond.tokens) == 10
    assert len(cond.tokens) == 10

    uncond_trunc = llama_backend.analyze_token_probabilities(target, max_tokens=8)
    cond_trunc = llama_backend.analyze_conditional_suffix_probabilities(
        "a b c d e f g h", target, max_tokens=8
    )
    assert len(uncond_trunc.tokens) == 8
    assert len(cond_trunc.tokens) == 8

    # 3. Verify `generate_completions` filters `token_type_ids` and parses Harmony `final` channel
    raw_out = llama_backend.generate_completions("def foo(x):", chat_mode=False)
    assert len(raw_out) == 1
    gpt_oss = HuggingFaceCausalLMBackend("gpt-oss-20b")
    chat_out = gpt_oss.generate_completions("Solve f", chat_mode=True)
    assert chat_out == ["def f(x):\n    return x"]
    gpt_oss.unload()
