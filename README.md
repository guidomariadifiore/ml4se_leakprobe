# LeakProbe (`ml4se-leakprobe`): Complexity-Calibrated Black-Box Data Leakage Detection Across Code LLMs

**Course:** Machine Learning for Software Engineering (DT1052) — Academic Year 2026–2027  
**Institution:** University of L'Aquila (Dr. Phuong Nguyen)  
**Assigned Topic:** **Project 6 — Data leakage in LLMs for software engineering tasks**  
**Technical Report / Paper:** [`LeakProbe report.pdf`](report/LeakProbe%20report.pdf) *(LaTeX source in [`report/main.tex`](report/main.tex))*  
**Project Presentations:** [`LeakProbe_Summary_Presentation.pptx`](LeakProbe_Summary_Presentation.pptx) *(26-slide extended defense deck with lecturer notes)* | [`LeakProbe_Project_Presentation.pptx`](LeakProbe_Project_Presentation.pptx) *(21-slide compact deck)*  
**Working Group:**

- **Guido Maria Di Fiore** — Domain Model, Dual Persistence Architecture (`memory` & `file`), Benchmark Ingestion, Notebook `01`
- **Lorenzo Di Giandomenico** — Multi-Model LLM Backends (`Llama`, `gpt-oss-20B`, `Qwen`, `Mistral`, `StarCoder`), Black-Box Leakage Probes, Notebook `02`
- **Matteo Patella** — Complexity-Preserving AST Sub-Token Perturbation Engine, Subprocess `Pass@1` Sandbox, Statistical Evaluation & Visualizations, Notebooks `03`–`04`

---

## 1. Scientific Motivation & Problem Statement

When prompted on Software Engineering (SE) tasks, open-weight and commercial LLMs can reveal confidential information about their undisclosed training corpora through anomalous token-probability confidence and verbatim completion recall. However, in our reference paper ***LessLeak-Bench: A First Investigation of Data Leakage in LLMs Across 83 Software Engineering Benchmarks*** (Zhou et al., 2025, RQ4), standard black-box **Perplexity (`PPL`)** ranking achieved only **40%–50% detection accuracy** (random guessing = 50%) on `AutoDetectLeak-Bench`.

**Why Vanilla Perplexity Fails:** Intrinsic algorithmic complexity ($\Psi(x)$) confounds raw likelihood—a memorized 50-line dynamic-programming or graph solution exhibits higher perplexity than an unseen 4-line getter method.

**Our Solution (`AST-Delta-MinK`):** Synthesizing *LessLeak-Bench* (Zhou et al., 2025), *Stability of Complexity* (Chen et al., 2025), and *Sub-Token Identifier Perturbation* (Yang et al., ISSTA 2026), `LeakProbe` generates a complexity-preserving twin $\tilde{x}$ for every code snippet $x$ by deterministically renaming ~25% of user-defined variable sub-tokens while strictly preserving **AST control-flow structure and McCabe Cyclomatic Complexity** ($\Psi(x) \equiv \Psi(\tilde{x})$). Subtracting outlier token log-probabilities between $x$ and $\tilde{x}$:

$$\text{AST-Delta-MinK}(x) = \text{Min-K\%}(x) - \text{Min-K\%}(\tilde{x})$$

cancels out intrinsic algorithmic complexity: for unseen code $\Delta \approx 0$, whereas for memorized training benchmarks $\Delta > 0$ spikes significantly.

---

## 2. Benchmark Suite (Including Newer 2025–2026 Contamination-Resistant Benchmarks)

In addition to the foundational benchmarks from *LessLeak-Bench*, we audited newer 2025–2026 SE benchmarks and integrated the strongest ungated, Colab-compatible datasets directly into `DatasetIngestionService`:

| Stage                                 | Benchmark                             | HuggingFace Source                                    | Role & Advantage                                                                                                                                                                                                                                     |
|:------------------------------------- |:------------------------------------- |:----------------------------------------------------- |:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Stage A (Calibration)**             | **`AutoDetectLeak-Bench`**            | `26PaperSubmission/lessleak-bench` (`all_data.jsonl`) | Deduplicated across 6,691 manually verified *StarCoder* pairs (`leaked=1` vs `0`) for exact ROC / Top-$k$ calibration.                                                                                                                               |
| **Stage B (Exposed Static)**          | **`QuixBugs`**                        | `Muennighoff/quixbugs`                                | 40 Python Program Repair bugs (**100.0% leaked** in *LessLeak-Bench* Table 2) with executable unit tests.                                                                                                                                            |
| **Stage B (Exposed Static)**          | **`HumanEval`**                       | `openai/openai_humaneval`                             | 164 classic pre-2022 Python code generation tasks widely leaked in instruction/post-training sets.                                                                                                                                                   |
| **Stage B (Newer Clean SE Control)**  | **`BigCodeBench-Hard`** *(ICLR 2025)* | `bigcode/bigcodebench-hard` (`v0.1.4`)                | **Upgraded Clean SE Control:** 148 realistic multi-library SE tool-use tasks verified at **0.0% leakage** in *LessLeak-Bench*, complete with canonical reference code & `unittest` suites (unlike `LiveCodeBench`, which omits canonical solutions). |
| **Stage B (Newest Temporal Control)** | **`SWE-bench-Live`** *(2025–2026)*    | `SWE-bench-Live/SWE-bench-Live` (`lite` / `2025+`)    | **Upgraded Post-Cutoff Control:** Continuously updated real-world GitHub issue patches filtered strictly post-cutoff (`created_at >= 2025-01-01`), enabling Docker-free log-prob probing on provably unseen real-world repository code!              |
| **Stage B (Temporal Coding)**         | **`LiveCodeBench-v6`** *(2025)*       | `livecodebench/code_generation_lite` (`test6.jsonl`)  | Time-stamped 2025 competitive programming problems for prompt-level and `CDD` output-peakedness probing.                                                                                                                                             |

---

## 3. Software Architecture & Strict DT1052 Section 2 Compliance

Per Section 2 (*Common requirements*) of `ML4SE_Projects_2026.pdf`, data is managed both **in memory** and **through files in the file system** behind a uniform abstract repository contract (`LeakageRepository`) so switching persistence modes requires changing **one configuration parameter** (`storage_mode="memory"` vs. `storage_mode="file"`) with **zero changes to domain representations or business logic**:

```text
Project/ml4se-leakprobe/
├── LeakProbe_Summary_Presentation.pptx # 26-slide extended defense presentation with lecturer notes
├── LeakProbe_Project_Presentation.pptx # 21-slide team project showcase presentation
├── pyproject.toml
├── requirements.txt
├── requirements-colab.txt
├── src/leakprobe/
│   ├── config.py                     # AppConfig, ProbeConfig & Project 6 Model Registry
│   ├── domain/
│   │   ├── entities.py               # Pure dataclasses: BenchmarkSample, PerturbedSamplePair, ProbeScoreRecord, TaskExecutionResult
│   │   └── enums.py                  # StorageBackendType, TaskType, ContaminationStatus
│   ├── persistence/
│   │   ├── repository.py             # Abstract LeakageRepository(ABC) interface
│   │   ├── memory_repository.py      # InMemoryLeakageRepository (deep-copied O(1) RAM dicts)
│   │   ├── file_repository.py        # FileSystemLeakageRepository (atomic UTF-8 .jsonl + summary .csv)
│   │   └── factory.py                # create_repository(mode="memory" | "file")
│   ├── models/
│   │   └── llm_backends.py           # HuggingFaceCausalLMBackend (4-bit NF4 & MXFP4), LlamaCppGGUFBackend, SimulatedLLMBackend
│   ├── services/
│   │   ├── dataset_loader.py         # Ingestion for AutoDetectLeak-Bench, QuixBugs, HumanEval, BigCodeBench-Hard, SWE-bench-Live, LiveCodeBench-v6
│   │   ├── ast_perturbation.py       # Complexity-preserving AST/token identifier perturbation + McCabe Psi(x) verifier
│   │   ├── probes.py                 # PPL, Zlib, Min-K%, Min-K%++, Prefix-Recall, CDD, CoDeC, AST-Delta-MinK
│   │   ├── execution_sandbox.py      # Subprocess-isolated Pass@1 test runner with timeout protection
│   │   └── evaluator.py              # Tie-exact AUROC, Top-k accuracy, Mann-Whitney U, Cliff's delta, Spearman complexity correlation
│   ├── visualization/
│   │   └── plots.py                  # 300-DPI ROC, Top-k, Complexity Confounder, and Multi-LLM charts
│   └── pipeline.py                   # LeakProbeOrchestrator wiring all services strictly via LeakageRepository
├── notebooks/
│   ├── 01_architecture_and_persistence_demo.ipynb
│   ├── 02_starcoder_whitebox_calibration.ipynb
│   ├── 03_multi_llm_colab_leakage_audit.ipynb
│   └── 04_statistical_analysis_and_visualizations.ipynb
├── report/
│   ├── LeakProbe report.pdf           # Compiled IEEEtran technical report / paper
│   ├── main.tex                       # LaTeX source
│   ├── references.bib                 # Verified BibTeX bibliography
│   └── figures/                       # Embedded 300-DPI figures (fig1–fig5)
└── tests/                             # Full CPU-runnable pytest suite verifying Section 2 parity & edge cases
```

### One-Line Persistence Switching Example

```python
from leakprobe.persistence import create_repository
from leakprobe.pipeline import LeakProbeOrchestrator

# Switch between "memory" (RAM) and "file" (JSONL + CSV on local disk or Colab Google Drive):
repo = create_repository(mode="memory")
# repo = create_repository(mode="file", storage_dir="./data_store")

orchestrator = LeakProbeOrchestrator(repository=repo)
```

---

## 4. Mandatory Project 6 Generative AI Models & Google Colab Execution

All four Generative AI model families required by Project 6 (`ML4SE_Projects_2026.pdf`, p. 3) are registered in `leakprobe.config.PROJECT6_MODEL_REGISTRY` and configured to fit sequentially on a single Google Colab GPU (16 GB T4 or 24 GB L4):

1. **`llama`**: `meta-llama/Llama-3.1-8B-Instruct` (4-bit NF4 `bitsandbytes`, ~6.0 GB VRAM; automatic fallback to ungated `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`)
2. **`gpt-oss-20b`**: `openai/gpt-oss-20b` (21B MoE / 3.6B active parameters with native **MXFP4** weights via `torch_dtype="auto"`, ~14.5 GB VRAM; also supports GGUF via `LlamaCppGGUFBackend`)
3. **`qwen`**: `Qwen/Qwen2.5-Coder-7B-Instruct` (4-bit NF4, ~5.8 GB VRAM)
4. **`mistral`**: `mistralai/Mistral-7B-Instruct-v0.3` (4-bit NF4, ~5.6 GB VRAM)
5. **`starcoder-7b`** *(Stage A White-Box Calibration Baseline)*: `bigcode/starcoderbase-7b` (4-bit NF4, ~5.5 GB VRAM)

### Quickstart (Local & Google Colab)

```bash
# Local installation & unit test suite (no GPU required)
pip install -e ".[dev]"
pytest -v

# Google Colab GPU installation (inside notebook cell)
pip install -r requirements-colab.txt
pip install -e .
```
