"""
Centralized configuration, mandatory Project 6 model registry, and Google Colab utilities.

Defines immutable configuration objects so switching between in-memory persistence
and file-system persistence requires changing a single `storage_mode` parameter
without altering any business logic or domain representations (DT1052 Section 2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

StorageModeLiteral = Literal["memory", "file"]


@dataclass(frozen=True)
class ModelSpec:
    """Specification for an LLM evaluated in Stage A (calibration) or Stage B (audit)."""

    alias: str
    hf_model_id: str
    fallback_hf_id: Optional[str]
    family: str
    quantization: Literal["bnb_4bit", "mxfp4_auto", "fp16", "gguf"]
    knowledge_cutoff: str
    is_reasoning_model: bool = False
    approx_vram_gb: float = 6.0
    notes: str = ""


# Mandatory Project 6 Generative AI models (ML4SE_Projects_2026.pdf, p. 3)
# plus StarCoder white-box calibration baseline from LessLeak-Bench (Zhou et al., 2025).
PROJECT6_MODEL_REGISTRY: dict[str, ModelSpec] = {
    "starcoder-7b": ModelSpec(
        alias="starcoder-7b",
        hf_model_id="bigcode/starcoderbase-7b",
        fallback_hf_id="bigcode/starcoder2-7b",
        family="StarCoder",
        quantization="bnb_4bit",
        knowledge_cutoff="2023-03",
        is_reasoning_model=False,
        approx_vram_gb=5.5,
        notes="White-box ground-truth calibration baseline trained on The Stack (LessLeak-Bench).",
    ),
    "llama": ModelSpec(
        alias="llama",
        hf_model_id="meta-llama/Llama-3.1-8B-Instruct",
        fallback_hf_id="unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
        family="Llama",
        quantization="bnb_4bit",
        knowledge_cutoff="2023-12",
        is_reasoning_model=False,
        approx_vram_gb=6.0,
        notes="Mandatory Project 6 Llama family model (with ungated 4-bit Colab mirror fallback).",
    ),
    "gpt-oss-20b": ModelSpec(
        alias="gpt-oss-20b",
        hf_model_id="openai/gpt-oss-20b",
        fallback_hf_id="unsloth/gpt-oss-20b-GGUF",
        family="gpt-oss-20B",
        quantization="mxfp4_auto",
        knowledge_cutoff="2024-06",
        is_reasoning_model=True,
        approx_vram_gb=14.5,
        notes="Mandatory Project 6 OpenAI 21B MoE (3.6B active) MXFP4 reasoning model (~14.5 GB VRAM).",
    ),
    "qwen": ModelSpec(
        alias="qwen",
        hf_model_id="Qwen/Qwen2.5-Coder-7B-Instruct",
        fallback_hf_id="Qwen/Qwen2.5-Coder-3B-Instruct",
        family="Qwen",
        quantization="bnb_4bit",
        knowledge_cutoff="2024-09",
        is_reasoning_model=False,
        approx_vram_gb=5.8,
        notes="Mandatory Project 6 Qwen Coder model.",
    ),
    "mistral": ModelSpec(
        alias="mistral",
        hf_model_id="mistralai/Mistral-7B-Instruct-v0.3",
        fallback_hf_id="unsloth/mistral-7b-instruct-v0.3-bnb-4bit",
        family="Mistral",
        quantization="bnb_4bit",
        knowledge_cutoff="2024-04",
        is_reasoning_model=False,
        approx_vram_gb=5.6,
        notes="Mandatory Project 6 Mistral family model.",
    ),
}


@dataclass(frozen=True)
class ProbeConfig:
    """Hyperparameters governing black-box leakage probes and AST perturbations."""

    min_k_percent: float = 20.0
    prefix_fraction: float = 0.40
    cdd_num_samples: int = 5
    cdd_temperature: float = 0.8
    cdd_edit_threshold: float = 0.20
    target_perturbation_ratio: float = 0.25
    max_seq_tokens: int = 512
    logit_chunk_size: int = 128
    execution_timeout_sec: float = 4.0
    random_seed: int = 42


@dataclass(frozen=True)
class AppConfig:
    """
    Top-level application configuration.

    Switching persistence layers from RAM to the file system requires ONLY changing
    `storage_mode="memory"` to `storage_mode="file"` (and optionally setting `storage_dir`).
    All business-logic services remain 100% unchanged.
    """

    storage_mode: StorageModeLiteral = "memory"
    storage_dir: Path = field(default_factory=lambda: Path("./data_store"))
    output_dir: Path = field(default_factory=lambda: Path("./outputs"))
    probe_config: ProbeConfig = field(default_factory=ProbeConfig)

    @classmethod
    def for_colab(
        cls,
        use_google_drive: bool = False,
        drive_project_subdir: str = "ML4SE_Project6_LeakProbe",
        storage_mode: StorageModeLiteral = "file",
    ) -> "AppConfig":
        """Build a Colab-optimized configuration with optional Google Drive persistence."""
        if use_google_drive:
            base = Path("/content/drive/MyDrive") / drive_project_subdir
        elif Path("/content").exists():
            base = Path("/content") / drive_project_subdir
        else:
            base = Path("./colab_workspace")

        return cls(
            storage_mode=storage_mode,
            storage_dir=base / "data_store",
            output_dir=base / "outputs",
        )
