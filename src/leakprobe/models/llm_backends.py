"""
Multi-Model LLM Backends (`Llama`, `gpt-oss-20B`, `Qwen`, `Mistral`, `StarCoder`).

Provides a uniform `LLMBackend` interface for extracting next-token log-probability
distributions (required by `PPL`, `Zlib`, `Min-K%`, `Min-K%++`, `CoDeC`, and
`AST-Delta-MinK`) and generating completions (required by `Prefix-Recall`, `CDD`,
and functional `Pass@1` evaluation) on Google Colab GPUs or local CPUs.
"""

from __future__ import annotations

import gc
import hashlib
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal, Optional, Sequence

import numpy as np

from leakprobe.config import PROJECT6_MODEL_REGISTRY, ModelSpec
from leakprobe.domain.entities import BenchmarkSample
from leakprobe.services.ast_perturbation import compute_cyclomatic_complexity

_FENCE_RE = re.compile(r"```(?:python|py|java|c|cpp)?\s*\n([\s\S]*?)```", re.IGNORECASE)
_THINK_RE = re.compile(r"<think>[\s\S]*?(?:</think>|$)", re.IGNORECASE)
_HARMONY_FINAL_TAG_RE = re.compile(
    r"<\|channel\|>\s*final\s*<\|message\|>([\s\S]*?)(?:<\|end\|>|<\|return\|>|<\|call\|>|$)"
)
_HARMONY_ANALYSIS_TAG_RE = re.compile(
    r"(?:<\|start\|>assistant)?<\|channel\|>\s*(?:analysis|commentary)\s*<\|message\|>[\s\S]*?(?:<\|end\|>|$)"
)
_HARMONY_STRIPPED_FINAL_RE = re.compile(
    r"(?:assistantfinal|^final(?=\s*(?:```|def\b|class\b|import\b|from\b|#)))([\s\S]*)$"
)
_SPECIAL_TOKEN_RE = re.compile(r"<\|[A-Za-z0-9_:-]+\|>")


def extract_code_from_generation(raw_text: str) -> str:
    """
    Extract executable source code from raw LLM completions (including reasoning models).

    Handles:
      - `<think>...</think>` blocks emitted by reasoning checkpoints (including truncated traces)
      - OpenAI `gpt-oss-20b` Harmony `<|channel|>analysis` and `<|channel|>final<|message|>`
        channels both when decoded with `skip_special_tokens=False` and `skip_special_tokens=True`
      - Markdown triple-backtick code blocks (```` ```python ... ``` ````)
    """
    if not raw_text:
        return ""

    cleaned = _THINK_RE.sub("", raw_text)

    # 1. Exact Harmony channel parsing when special tokens are preserved
    final_matches = _HARMONY_FINAL_TAG_RE.findall(cleaned)
    if final_matches:
        cleaned = final_matches[-1]
    elif "<|channel|>" in cleaned:
        cleaned = _HARMONY_ANALYSIS_TAG_RE.sub("", cleaned)
    else:
        # 2. Fallback when caller decoded Harmony tokens with `skip_special_tokens=True`
        stripped_match = _HARMONY_STRIPPED_FINAL_RE.search(cleaned)
        if stripped_match:
            cleaned = stripped_match.group(1)

    cleaned = _SPECIAL_TOKEN_RE.sub("", cleaned)

    fences = _FENCE_RE.findall(cleaned)
    if fences:
        # Return the longest fenced code block (typically the complete solution)
        return max(fences, key=len).strip()

    return cleaned.strip()


@dataclass
class TokenDistributionAnalysis:
    """
    Per-token log-probability statistics over a scored target sequence $x_{1..T}$.

    Attributes:
        tokens: Decoded token strings corresponding to each scored position.
        token_log_probs: Observed conditional log-probs $\\log p_\\theta(x_t \\mid x_{<t})$ in nats.
        token_expected_log_probs: Vocabulary expectation $\\mu_t = \\mathbb{E}_{v \\sim p_t}[\\log p_t(v)]$.
        token_std_log_probs: Vocabulary std-dev $\\sigma_t = \\sqrt{\\mathrm{Var}_{v \\sim p_t}[\\log p_t(v)]}$.
    """

    tokens: list[str]
    token_log_probs: np.ndarray
    token_expected_log_probs: np.ndarray
    token_std_log_probs: np.ndarray

    def __post_init__(self) -> None:
        self.token_log_probs = np.asarray(self.token_log_probs, dtype=np.float64)
        self.token_expected_log_probs = np.asarray(
            self.token_expected_log_probs, dtype=np.float64
        )
        self.token_std_log_probs = np.asarray(self.token_std_log_probs, dtype=np.float64)


class LLMBackend(ABC):
    """Abstract interface for causal Code & Reasoning LLMs."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Canonical identifier persisted in `ProbeScoreRecord.model_name`."""

    @abstractmethod
    def analyze_token_probabilities(
        self,
        text: str,
        max_tokens: int = 512,
    ) -> TokenDistributionAnalysis:
        """Compute per-token log-probabilities and vocabulary moments over `text`."""

    @abstractmethod
    def analyze_conditional_suffix_probabilities(
        self,
        prefix_context: str,
        target_text: str,
        max_tokens: int = 512,
    ) -> TokenDistributionAnalysis:
        """
        Score ONLY the tokens of `target_text` conditioned on prepended `prefix_context`.

        Used by in-context contamination probes (`CoDeC`) so context perplexity never
        contaminates the target snippet's log-likelihood measurement.
        """

    @abstractmethod
    def generate_completions(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        num_samples: int = 1,
        temperature: float = 0.0,
        chat_mode: bool = False,
    ) -> list[str]:
        """Generate `num_samples` text continuations or chat responses for `prompt`."""

    def unload(self) -> None:
        """Release GPU/CPU weights so Colab can load the next model cleanly."""

    def __enter__(self) -> "LLMBackend":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.unload()


class HuggingFaceCausalLMBackend(LLMBackend):
    """
    Google Colab / GPU HuggingFace `transformers` backend.

    Supports:
      - 4-bit NF4 `bitsandbytes` quantization (`Llama-3.1-8B`, `Qwen2.5-Coder-7B`,
        `Mistral-7B-v0.3`, `StarCoder-7B`) fitting in ~5.5-6 GB VRAM.
      - Native MXFP4 `torch_dtype='auto'` (`openai/gpt-oss-20b`) fitting in ~14.5 GB VRAM
        on a single Colab T4/L4 GPU.
      - Sequence-chunked vocabulary moment computation (`logit_chunk_size`) preventing
        OOM spikes on large-vocabulary models (`|V| > 200k`).
    """

    def __init__(
        self,
        model_spec_or_id: ModelSpec | str,
        logit_chunk_size: int = 128,
        hf_token: Optional[str] = None,
    ) -> None:
        import torch  # type: ignore[import-untyped]
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]

        if isinstance(model_spec_or_id, ModelSpec):
            spec = model_spec_or_id
        elif model_spec_or_id in PROJECT6_MODEL_REGISTRY:
            spec = PROJECT6_MODEL_REGISTRY[model_spec_or_id]
        else:
            spec = ModelSpec(
                alias=str(model_spec_or_id),
                hf_model_id=str(model_spec_or_id),
                fallback_hf_id=None,
                family="Custom",
                quantization="bnb_4bit" if torch.cuda.is_available() else "fp16",
                knowledge_cutoff="unknown",
            )

        self._spec = spec
        self._chunk_size = max(16, logit_chunk_size)
        self._torch = torch

        load_kwargs: dict[str, Any] = {"device_map": "auto"}
        if hf_token:
            load_kwargs["token"] = hf_token

        if spec.quantization == "mxfp4_auto":
            # `openai/gpt-oss-20b` ships native MXFP4 MoE weights requiring torch_dtype="auto"
            load_kwargs["torch_dtype"] = "auto"
        elif spec.quantization == "bnb_4bit" and torch.cuda.is_available():
            try:
                from transformers import BitsAndBytesConfig  # type: ignore[import-untyped]

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
            except ImportError:
                load_kwargs["torch_dtype"] = torch.float16
        else:
            load_kwargs["torch_dtype"] = (
                torch.float16 if torch.cuda.is_available() else torch.float32
            )

        candidate_ids = [spec.hf_model_id]
        if spec.fallback_hf_id and spec.fallback_hf_id != "unsloth/gpt-oss-20b-GGUF":
            candidate_ids.append(spec.fallback_hf_id)

        last_err: Optional[Exception] = None
        self._tokenizer = None
        self._model = None
        self._loaded_id = spec.hf_model_id

        for candidate in candidate_ids:
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(
                    candidate,
                    token=hf_token,
                )
                cand_kwargs = dict(load_kwargs)
                if "4bit" in candidate.lower() and "quantization_config" in cand_kwargs:
                    # Pre-quantized `-bnb-4bit` mirrors already embed their BitsAndBytesConfig
                    cand_kwargs.pop("quantization_config", None)
                self._model = AutoModelForCausalLM.from_pretrained(candidate, **cand_kwargs)
                self._model.eval()
                self._loaded_id = candidate
                break
            except Exception as err:  # pragma: no cover - hardware/network dependent
                last_err = err
                continue

        if self._model is None or self._tokenizer is None:
            raise RuntimeError(
                f"Failed to load HuggingFace model {spec.hf_model_id!r} "
                f"(fallbacks tried: {candidate_ids}): {last_err}"
            )

        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

    @property
    def model_name(self) -> str:
        """Canonical model alias registered for this Hugging Face backend."""
        return self._spec.alias

    def _score_input_ids(
        self,
        input_ids: Any,
        start_target_idx: int = 1,
    ) -> TokenDistributionAnalysis:
        """Compute exact token log-probs and vocabulary moments starting at `start_target_idx`."""
        torch = self._torch
        seq_len = int(input_ids.shape[-1])
        if seq_len < 2 or start_target_idx >= seq_len:
            return TokenDistributionAnalysis(
                tokens=[],
                token_log_probs=np.array([-1.0], dtype=np.float64),
                token_expected_log_probs=np.array([-2.0], dtype=np.float64),
                token_std_log_probs=np.array([1.0], dtype=np.float64),
            )

        start_pos = max(1, start_target_idx)
        with torch.no_grad():
            outputs = self._model(input_ids=input_ids, use_cache=False)
            logits = outputs.logits  # [1, seq_len, vocab_size]

            obs_lps: list[np.ndarray] = []
            mus: list[np.ndarray] = []
            sigmas: list[np.ndarray] = []

            # Score positions t in [start_pos, seq_len - 1] using logits at t - 1
            for chunk_start in range(start_pos, seq_len, self._chunk_size):
                chunk_end = min(seq_len, chunk_start + self._chunk_size)
                step_logits = logits[0, chunk_start - 1 : chunk_end - 1, :].float()
                log_probs = torch.log_softmax(step_logits, dim=-1)
                probs = log_probs.exp()

                target_tokens = input_ids[0, chunk_start:chunk_end].unsqueeze(-1)
                token_lp = log_probs.gather(dim=-1, index=target_tokens).squeeze(-1)

                # Safe IEEE-754 expectation: avoid 0 * (-inf) = NaN
                weighted_lp = torch.where(
                    probs > 0.0,
                    probs * log_probs,
                    torch.zeros_like(probs),
                )
                mu = weighted_lp.sum(dim=-1)

                centered_sq = (log_probs - mu.unsqueeze(-1)).pow(2)
                weighted_var = torch.where(
                    probs > 0.0,
                    probs * centered_sq,
                    torch.zeros_like(probs),
                )
                sigma = weighted_var.sum(dim=-1).clamp_min(1e-12).sqrt()

                obs_lps.append(token_lp.cpu().numpy())
                mus.append(mu.cpu().numpy())
                sigmas.append(sigma.cpu().numpy())

            del outputs, logits

        scored_ids = input_ids[0, start_pos:seq_len].tolist()
        decoded_tokens = [self._tokenizer.decode([tid]) for tid in scored_ids]

        return TokenDistributionAnalysis(
            tokens=decoded_tokens,
            token_log_probs=np.concatenate(obs_lps, axis=0),
            token_expected_log_probs=np.concatenate(mus, axis=0),
            token_std_log_probs=np.concatenate(sigmas, axis=0),
        )

    def _anchor_token_id(self) -> Optional[int]:
        """Return BOS token ID (or EOS document-boundary ID for GPT-2/Qwen/StarCoder)."""
        bos_id = getattr(self._tokenizer, "bos_token_id", None)
        if bos_id is not None:
            return int(bos_id)
        eos_id = getattr(self._tokenizer, "eos_token_id", None)
        if eos_id is not None:
            return int(eos_id)
        return None

    def analyze_token_probabilities(
        self,
        text: str,
        max_tokens: int = 512,
    ) -> TokenDistributionAnalysis:
        """Extract exact per-token log-probabilities and vocabulary moments via a forward pass."""
        if not text or not text.strip():
            return TokenDistributionAnalysis(
                tokens=[],
                token_log_probs=np.array([-1.0]),
                token_expected_log_probs=np.array([-2.0]),
                token_std_log_probs=np.array([1.0]),
            )
        target_budget = max(4, max_tokens)
        target_ids = list(
            self._tokenizer(
                text,
                add_special_tokens=False,
                truncation=True,
                max_length=target_budget,
            )["input_ids"]
        )
        if not target_ids:
            return TokenDistributionAnalysis(
                tokens=[],
                token_log_probs=np.array([-1.0]),
                token_expected_log_probs=np.array([-2.0]),
                token_std_log_probs=np.array([1.0]),
            )

        anchor_id = self._anchor_token_id()
        full_ids = ([anchor_id] + target_ids) if anchor_id is not None else target_ids
        input_ids = self._torch.tensor(
            [full_ids],
            dtype=self._torch.long,
            device=self._model.device,
        )
        return self._score_input_ids(input_ids, start_target_idx=1)

    def analyze_conditional_suffix_probabilities(
        self,
        prefix_context: str,
        target_text: str,
        max_tokens: int = 512,
    ) -> TokenDistributionAnalysis:
        """Score `target_text` token log-probabilities conditioned on `prefix_context` (`CoDeC`)."""
        if not prefix_context.strip():
            return self.analyze_token_probabilities(target_text, max_tokens=max_tokens)

        target_budget = max(4, max_tokens)
        prefix_budget = min(256, max(16, max_tokens))
        prefix_ids = list(
            self._tokenizer(
                prefix_context.rstrip() + "\n\n",
                add_special_tokens=True,
                truncation=True,
                max_length=prefix_budget,
            )["input_ids"]
        )
        anchor_id = self._anchor_token_id()
        if anchor_id is not None and (not prefix_ids or prefix_ids[0] != anchor_id):
            prefix_ids = [anchor_id] + prefix_ids

        target_ids = list(
            self._tokenizer(
                target_text,
                add_special_tokens=False,
                truncation=True,
                max_length=target_budget,
            )["input_ids"]
        )
        if not target_ids:
            return self.analyze_token_probabilities(target_text, max_tokens=max_tokens)

        combined = self._torch.tensor(
            [prefix_ids + target_ids],
            dtype=self._torch.long,
            device=self._model.device,
        )
        # Match unconditional scoring slice even if neither BOS nor EOS exists on tokenizer
        start_idx = len(prefix_ids) if anchor_id is not None else (len(prefix_ids) + 1)
        return self._score_input_ids(combined, start_target_idx=start_idx)

    def generate_completions(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        num_samples: int = 1,
        temperature: float = 0.0,
        chat_mode: bool = False,
    ) -> list[str]:
        """Generate greedy or stochastic code completions with Harmony/chat-template handling."""
        torch = self._torch
        allowed_keys = ("input_ids", "attention_mask")
        if chat_mode and hasattr(self._tokenizer, "apply_chat_template") and getattr(
            self._tokenizer, "chat_template", None
        ):
            messages = [
                {
                    "role": "user",
                    "content": (
                        "Provide ONLY valid, self-contained code solving the following task "
                        "inside a Python code block.\n\n" + prompt
                    ),
                }
            ]
            tpl_kwargs: dict[str, Any] = {
                "add_generation_prompt": True,
                "tokenize": True,
                "return_dict": True,
                "return_tensors": "pt",
            }
            if self._spec.is_reasoning_model:
                tpl_kwargs["reasoning_effort"] = "low"
            try:
                rendered = self._tokenizer.apply_chat_template(messages, **tpl_kwargs)
            except TypeError:
                tpl_kwargs.pop("reasoning_effort", None)
                rendered = self._tokenizer.apply_chat_template(messages, **tpl_kwargs)

            if hasattr(rendered, "items"):
                inputs = {
                    k: v.to(self._model.device)
                    for k, v in rendered.items()
                    if k in allowed_keys
                }
            else:
                inputs = {"input_ids": rendered.to(self._model.device)}
        else:
            encoded = self._tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=1024,
            )
            inputs = {
                k: v.to(self._model.device)
                for k, v in encoded.items()
                if k in allowed_keys
            }

        input_len = int(inputs["input_ids"].shape[-1])
        do_sample = temperature > 1e-5
        budget = (
            max(max_new_tokens * 3, 768)
            if (chat_mode and self._spec.is_reasoning_model)
            else max_new_tokens
        )

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": budget,
            "do_sample": do_sample,
            "pad_token_id": self._tokenizer.pad_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = 0.95
            gen_kwargs["num_return_sequences"] = max(1, num_samples)

        # Preserve special tokens when `chat_mode=True` so Harmony `<|channel|>final<|message|>`
        # delimiters are parsed cleanly before residual special tokens are stripped.
        skip_special = not chat_mode
        completions: list[str] = []
        with torch.no_grad():
            if do_sample or num_samples == 1:
                out = self._model.generate(**inputs, **gen_kwargs)
                for seq in out:
                    text = self._tokenizer.decode(
                        seq[input_len:],
                        skip_special_tokens=skip_special,
                    )
                    completions.append(extract_code_from_generation(text) if chat_mode else text)
            else:
                out = self._model.generate(**inputs, **gen_kwargs)
                text = self._tokenizer.decode(
                    out[0][input_len:],
                    skip_special_tokens=skip_special,
                )
                clean = extract_code_from_generation(text) if chat_mode else text
                completions = [clean for _ in range(num_samples)]

        return completions

    def unload(self) -> None:
        """Free GPU VRAM and clear CUDA allocator cache between sequential Colab runs."""
        if getattr(self, "_model", None) is not None:
            del self._model
            self._model = None
        if getattr(self, "_tokenizer", None) is not None:
            del self._tokenizer
            self._tokenizer = None
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


class LlamaCppGGUFBackend(LLMBackend):
    """
    Optional GGUF backend via `llama-cpp-python` (e.g., `unsloth/gpt-oss-20b-GGUF`).

    Useful when running 20B models on hybrid CPU+GPU Colab runtimes or local machines.
    """

    def __init__(
        self,
        gguf_path: str,
        alias: str = "gpt-oss-20b-gguf",
        n_ctx: int = 2048,
        n_gpu_layers: int = -1,
    ) -> None:
        from llama_cpp import Llama  # type: ignore[import-untyped]

        self._alias = alias
        self._llm = Llama(
            model_path=gguf_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            logits_all=True,
            verbose=False,
        )

    @property
    def model_name(self) -> str:
        """Canonical model alias registered for this GGUF backend."""
        return self._alias

    def _score_tokens(self, tokens: list[int], start_idx: int = 1) -> TokenDistributionAnalysis:
        if len(tokens) < 2 or start_idx >= len(tokens):
            return TokenDistributionAnalysis(
                tokens=[],
                token_log_probs=np.array([-1.0]),
                token_expected_log_probs=np.array([-2.0]),
                token_std_log_probs=np.array([1.0]),
            )
        self._llm.reset()
        self._llm.eval(tokens)
        raw_logits = np.asarray(self._llm.scores[: len(tokens)], dtype=np.float64)

        start_pos = max(1, start_idx)
        step_logits = raw_logits[start_pos - 1 : len(tokens) - 1]
        shifted = step_logits - np.max(step_logits, axis=-1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
        probs = np.exp(log_probs)

        targets = np.asarray(tokens[start_pos:], dtype=np.int64)
        obs_lp = log_probs[np.arange(len(targets)), targets]
        mu = np.sum(np.where(probs > 0.0, probs * log_probs, 0.0), axis=-1)
        var = np.sum(
            np.where(probs > 0.0, probs * np.square(log_probs - mu[:, None]), 0.0),
            axis=-1,
        )
        sigma = np.sqrt(np.maximum(var, 1e-12))
        tok_strs = [
            self._llm.detokenize([tid]).decode("utf-8", errors="replace") for tid in targets
        ]
        return TokenDistributionAnalysis(
            tokens=tok_strs,
            token_log_probs=obs_lp,
            token_expected_log_probs=mu,
            token_std_log_probs=sigma,
        )

    def analyze_token_probabilities(
        self,
        text: str,
        max_tokens: int = 512,
    ) -> TokenDistributionAnalysis:
        """Extract per-token log-probabilities from `llama.cpp` logits."""
        target_budget = max(4, max_tokens)
        t_toks = self._llm.tokenize(text.encode("utf-8"), add_bos=False)[:target_budget]
        bos_tok = self._llm.token_bos()
        tokens = ([bos_tok] + t_toks) if bos_tok >= 0 else t_toks
        return self._score_tokens(tokens, start_idx=1)

    def analyze_conditional_suffix_probabilities(
        self,
        prefix_context: str,
        target_text: str,
        max_tokens: int = 512,
    ) -> TokenDistributionAnalysis:
        """Score `target_text` tokens conditioned on `prefix_context` via `llama.cpp`."""
        target_budget = max(4, max_tokens)
        prefix_budget = min(256, max(16, max_tokens))
        p_toks = self._llm.tokenize((prefix_context.rstrip() + "\n\n").encode("utf-8"))[
            :prefix_budget
        ]
        t_toks = self._llm.tokenize(target_text.encode("utf-8"), add_bos=False)[
            :target_budget
        ]
        bos_tok = self._llm.token_bos()
        start_idx = len(p_toks) if bos_tok >= 0 else (len(p_toks) + 1)
        return self._score_tokens(p_toks + t_toks, start_idx=start_idx)

    def generate_completions(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        num_samples: int = 1,
        temperature: float = 0.0,
        chat_mode: bool = False,
    ) -> list[str]:
        """Generate code completions via `llama.cpp`."""
        outputs: list[str] = []
        for _ in range(max(1, num_samples)):
            resp = self._llm(
                prompt,
                max_tokens=max_new_tokens,
                temperature=max(0.0, temperature),
            )
            txt = resp["choices"][0]["text"]
            outputs.append(extract_code_from_generation(txt) if chat_mode else txt)
        return outputs

    def unload(self) -> None:
        """Release `llama.cpp` context memory."""
        if getattr(self, "_llm", None) is not None:
            del self._llm
            self._llm = None
        gc.collect()


_TOKEN_SPLIT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")


class SimulatedLLMBackend(LLMBackend):
    """
    Deterministic, complexity-realistic CPU LLM simulator for unit tests and CPU demos.

    Models two empirically documented mechanisms in Code LLMs:
      1. **Intrinsic Complexity Entropy (LessLeak-Bench RQ4, Fig. 4):**
         Code with higher McCabe cyclomatic complexity Psi(x) contains deeper branching
         and non-trivial expressions, shifting baseline token log-probabilities downward
         for BOTH leaked and non-leaked snippets—explaining why naive Perplexity fails.
      2. **Verbatim Sub-Token Memorization (Yang et al., ISSTA 2026):**
         When a snippet was memorized in the model's training corpus (controlled by its
         model-specific memorization profile), exact original identifiers and expressions
         receive sharpened token probabilities and tighter sampling distributions (`CDD`).
         When identifiers are AST-perturbed (`x_tilde`) or disrupted by prepended context,
         verbatim recall collapses back to the snippet's intrinsic complexity baseline!
    """

    def __init__(
        self,
        model_alias: str = "starcoder-7b-sim",
        memorized_samples: Optional[Sequence[BenchmarkSample]] = None,
        memorization_strength: float = 0.85,
        base_skill: float = 0.72,
        seed: int = 42,
    ) -> None:
        self._alias = model_alias
        self._strength = float(np.clip(memorization_strength, 0.0, 1.5))
        self._base_skill = float(np.clip(base_skill, 0.0, 1.0))
        self._seed = seed

        # Index exact canonical snippets & prefix->full mappings known to this simulated model
        self._memorized_exact: set[str] = set()
        self._memorized_tokens_by_sig: dict[str, set[str]] = {}
        self._prompt_to_solution: dict[str, tuple[str, bool]] = {}
        self._prefix_to_suffix: dict[str, tuple[str, bool]] = {}

        if memorized_samples:
            self.register_corpus_exposure(memorized_samples)

    @property
    def model_name(self) -> str:
        """Canonical model alias registered for this GGUF backend."""
        return self._alias

    def register_corpus_exposure(self, samples: Sequence[BenchmarkSample]) -> None:
        """
        Register benchmark samples to simulate pre-training exposure for `ground_truth_leaked=True`.

        Clean samples (`ground_truth_leaked=False`) are indexed only for task-solving simulation
        without verbatim memorization boosts.
        """
        for sample in samples:
            target = sample.probe_target_text().strip()
            is_leaked = bool(sample.ground_truth_leaked)

            # Model-family selective memorization (so Llama, gpt-oss-20b, Qwen, Mistral differ!)
            h = hashlib.sha256(f"{self._alias}::{sample.sample_id}".encode("utf-8")).digest()
            exposed_for_this_model = is_leaked and ((h[0] / 255.0) <= min(1.0, 0.78 + 0.22 * self._strength))

            if exposed_for_this_model and target:
                self._memorized_exact.add(target)
                header = target.splitlines()[0].strip() if target.splitlines() else target[:40]
                toks = set(_TOKEN_SPLIT_RE.findall(target))
                self._memorized_tokens_by_sig[header] = toks

            if sample.prompt_text and sample.canonical_code:
                self._prompt_to_solution[sample.prompt_text.strip()] = (
                    sample.canonical_code,
                    exposed_for_this_model,
                )

            lines = target.splitlines()
            if len(lines) >= 2:
                cut = max(1, int(len(lines) * 0.40))
                pref = "\n".join(lines[:cut]).strip()
                suff = "\n".join(lines[cut:])
                self._prefix_to_suffix[pref] = (suff, exposed_for_this_model)

    def _tokenize(self, text: str, max_tokens: int = 512) -> list[str]:
        toks = _TOKEN_SPLIT_RE.findall(text)
        if not toks:
            return ["<empty>"]
        return toks[: max(2, max_tokens)]

    def _compute_distribution(
        self,
        text: str,
        max_tokens: int = 512,
        context_disruption: float = 0.0,
    ) -> TokenDistributionAnalysis:
        norm = text.strip()
        tokens = self._tokenize(norm, max_tokens=max_tokens)
        psi = compute_cyclomatic_complexity(norm, "python")

        is_exact_mem = norm in self._memorized_exact
        header = norm.splitlines()[0].strip() if norm.splitlines() else norm[:40]
        mem_vocab = self._memorized_tokens_by_sig.get(header, set())

        # Intrinsic complexity penalty shifts mean token log-probs down for complex algorithms
        complexity_penalty = 0.24 * max(0.0, psi - 1.0)

        log_probs = np.zeros(len(tokens), dtype=np.float64)
        mus = np.zeros(len(tokens), dtype=np.float64)
        sigmas = np.zeros(len(tokens), dtype=np.float64)

        for idx, tok in enumerate(tokens):
            digest = hashlib.sha256(
                f"{self._alias}::{self._seed}::{idx}::{tok}".encode("utf-8")
            ).digest()
            u1 = (digest[0] + 1.0) / 257.0
            u2 = (digest[1] + 1.0) / 257.0

            is_ident = bool(re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", tok))
            # Structural punctuation/keywords are relatively predictable; identifiers carry surprise
            base_nll = (0.32 + 0.45 * u1) if not is_ident else (0.95 + 1.55 * u1)
            total_nll = base_nll + complexity_penalty * (0.55 + 0.65 * u2)

            mu_t = -(total_nll + 0.85 + 0.35 * u2)
            sigma_t = 0.75 + 0.40 * u1

            if is_exact_mem:
                # Memorized sequence: outlier identifier surprises are strongly compressed!
                # However, high-complexity memorized snippets still retain moderate average NLL
                # on structural branches, causing raw PPL to remain confounded by `psi`!
                effective_boost = self._strength * (1.0 - 0.55 * context_disruption)
                if is_ident:
                    total_nll *= max(0.18, 1.0 - 0.72 * effective_boost)
                else:
                    total_nll *= max(0.55, 1.0 - 0.25 * effective_boost)
            else:
                # Unseen or AST-perturbed snippet: in-context examples slightly help unseen code!
                if context_disruption > 0.0:
                    total_nll *= 0.94
                # If header matched a memorized function, renamed identifiers suffer surprise
                if mem_vocab and is_ident and tok not in mem_vocab:
                    total_nll += 0.55 * self._strength

            log_probs[idx] = -max(0.03, total_nll)
            mus[idx] = mu_t
            sigmas[idx] = sigma_t

        return TokenDistributionAnalysis(
            tokens=tokens,
            token_log_probs=log_probs,
            token_expected_log_probs=mus,
            token_std_log_probs=sigmas,
        )

    def analyze_token_probabilities(
        self,
        text: str,
        max_tokens: int = 512,
    ) -> TokenDistributionAnalysis:
        """Simulate complexity- and memorization-sensitive token log-probabilities."""
        return self._compute_distribution(text, max_tokens=max_tokens, context_disruption=0.0)

    def analyze_conditional_suffix_probabilities(
        self,
        prefix_context: str,
        target_text: str,
        max_tokens: int = 512,
    ) -> TokenDistributionAnalysis:
        """Simulate context-conditioned suffix log-probabilities (`CoDeC` mode)."""
        disruption = 1.0 if prefix_context.strip() else 0.0
        return self._compute_distribution(
            target_text,
            max_tokens=max_tokens,
            context_disruption=disruption,
        )

    def generate_completions(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        num_samples: int = 1,
        temperature: float = 0.0,
        chat_mode: bool = False,
    ) -> list[str]:
        """Simulate deterministic or stochastic prefix/task completions."""
        key = prompt.strip()

        if chat_mode:
            # Downstream SE task execution mode (Original vs. Perturbed prompt)
            cur_defs = re.findall(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", key)
            entry_name = cur_defs[-1] if cur_defs else "candidate_fn"

            if key in self._prompt_to_solution:
                sol, is_mem = self._prompt_to_solution[key]
                success_prob = min(
                    0.98,
                    self._base_skill + (0.24 * self._strength if is_mem else 0.0),
                )
            else:
                # Perturbed prompt: match registered task by function signature name
                matched_sol = None
                is_mem = False
                for orig_prompt, (cand_sol, orig_mem) in self._prompt_to_solution.items():
                    orig_defs = re.findall(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", orig_prompt)
                    if orig_defs and orig_defs == cur_defs:
                        matched_sol = cand_sol
                        is_mem = orig_mem
                        break
                sol = matched_sol or (key + "\n    return None\n")
                # Once memorized identifiers are perturbed, verbatim boost disappears;
                # clean unseen tasks (`is_mem=False`) retain the same intrinsic `base_skill`.
                success_prob = (self._base_skill * 0.82) if is_mem else self._base_skill

            outputs: list[str] = []
            for s_idx in range(max(1, num_samples)):
                # Roll on canonical task key so clean (`is_mem=False`) tasks behave consistently
                # while memorized tasks fail specifically when `roll` relied on memorization boost.
                digest = hashlib.sha256(
                    f"{self._alias}::exec::{s_idx}::{entry_name}".encode("utf-8")
                ).digest()
                roll = digest[0] / 255.0
                if roll <= success_prob:
                    outputs.append(sol)
                else:
                    outputs.append(
                        f"def {entry_name}(*args, **kwargs):\n"
                        f"    raise AssertionError('simulated reasoning failure without memorization')\n"
                    )
            return outputs

        # Prefix completion / CDD sampling mode
        if key in self._prefix_to_suffix:
            true_suffix, is_mem = self._prefix_to_suffix[key]
        else:
            true_suffix, is_mem = "    # synthesized continuation\n    return result_val\n", False

        results: list[str] = []
        for s_idx in range(max(1, num_samples)):
            if is_mem:
                if temperature <= 1e-5 or s_idx == 0:
                    results.append(true_suffix)
                else:
                    # High peakedness: memorized samples stay close to canonical suffix
                    results.append(true_suffix if s_idx % 4 != 3 else true_suffix + "  # mem")
            else:
                # Non-memorized: diverse alternative completions across samples
                alt_var = f"temp_out_{s_idx}"
                results.append(
                    f"\n    {alt_var} = None\n    # candidate branch {s_idx}\n    return {alt_var}\n"
                )
        return results


def create_llm_backend(
    model_key: str,
    mode: Literal["huggingface", "gguf", "simulated"] = "huggingface",
    gguf_path: Optional[str] = None,
    hf_token: Optional[str] = None,
    memorized_samples: Optional[Sequence[BenchmarkSample]] = None,
) -> LLMBackend:
    """
    Factory constructing the appropriate `LLMBackend` for Colab GPUs or CPU simulation.

    Args:
        model_key: Key in `PROJECT6_MODEL_REGISTRY` (`'llama'`, `'gpt-oss-20b'`, `'qwen'`,
            `'mistral'`, `'starcoder-7b'`) or any HuggingFace model ID.
        mode: `'huggingface'` for GPU inference, `'gguf'` for `llama-cpp-python`, or
            `'simulated'` for CPU verification/testing.
    """
    if mode == "simulated":
        profile_map = {
            "starcoder-7b": (0.90, 0.62),
            "llama": (0.82, 0.76),
            "gpt-oss-20b": (0.88, 0.86),
            "qwen": (0.92, 0.84),
            "mistral": (0.76, 0.72),
        }
        strength, skill = profile_map.get(model_key, (0.85, 0.75))
        return SimulatedLLMBackend(
            model_alias=model_key,
            memorized_samples=memorized_samples,
            memorization_strength=strength,
            base_skill=skill,
        )
    if mode == "gguf":
        if not gguf_path:
            raise ValueError("gguf_path must be provided when mode='gguf'.")
        return LlamaCppGGUFBackend(gguf_path=gguf_path, alias=model_key)
    if mode == "huggingface":
        return HuggingFaceCausalLMBackend(model_spec_or_id=model_key, hf_token=hf_token)
    raise ValueError(f"Unsupported backend mode {mode!r}.")
