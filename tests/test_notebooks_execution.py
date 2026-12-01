"""
End-to-End Execution Test of All 4 Jupyter / Google Colab Notebooks (`notebooks/*.ipynb`).

Validates every `.ipynb` schema via `nbformat.validate` and executes all code cells in an
isolated working directory to prove there are zero syntax, import, or runtime errors.
"""

from __future__ import annotations

import os
from pathlib import Path

import nbformat
import pytest

NOTEBOOKS_DIR = Path(__file__).resolve().parent.parent / "notebooks"


@pytest.mark.parametrize(
    "notebook_filename",
    [
        "01_architecture_and_persistence_demo.ipynb",
        "02_starcoder_whitebox_calibration.ipynb",
        "03_multi_llm_colab_leakage_audit.ipynb",
        "04_statistical_analysis_and_visualizations.ipynb",
    ],
)
def test_notebook_validates_and_executes_cleanly(notebook_filename: str, tmp_path: Path) -> None:
    """Validate nbformat v4 schema and execute all code cells sequentially."""
    nb_path = NOTEBOOKS_DIR / notebook_filename
    assert nb_path.exists(), f"Missing notebook: {nb_path}"

    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)

    # Execute in tmp_path while keeping repo root accessible for bootstrap sys.path lookup
    prev_cwd = Path.cwd()
    namespace: dict[str, object] = {"__name__": "__main__"}
    try:
        os.chdir(tmp_path)
        for cell_idx, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            source = cell.source
            # Avoid network dependence during automated unit test runs on Notebook 02 & 03
            if "FETCH_LIVE_HF_DATA = True" in source:
                source = source.replace("FETCH_LIVE_HF_DATA = True", "FETCH_LIVE_HF_DATA = False")
            exec(compile(source, f"{notebook_filename}#cell_{cell_idx}", "exec"), namespace)
    finally:
        os.chdir(prev_cwd)


def test_notebooks_02_03_04_share_persisted_store_end_to_end(tmp_path: Path) -> None:
    """
    Verify that running Notebook 02 (Stage A) -> Notebook 03 (Stage B) -> Notebook 04
    sequentially in the same workspace discovers and analyzes the real persisted store.
    """
    prev_cwd = Path.cwd()
    try:
        os.chdir(tmp_path)
        for nb_name in (
            "02_starcoder_whitebox_calibration.ipynb",
            "03_multi_llm_colab_leakage_audit.ipynb",
            "04_statistical_analysis_and_visualizations.ipynb",
        ):
            nb = nbformat.read(NOTEBOOKS_DIR / nb_name, as_version=4)
            ns: dict[str, object] = {"__name__": "__main__"}
            for idx, cell in enumerate(nb.cells):
                if cell.cell_type != "code":
                    continue
                src = cell.source.replace("FETCH_LIVE_HF_DATA = True", "FETCH_LIVE_HF_DATA = False")
                exec(compile(src, f"{nb_name}#cell_{idx}", "exec"), ns)
            if nb_name == "04_statistical_analysis_and_visualizations.ipynb":
                assert ns["STAGE_B_EXPOSED"] == "StageB_Exposed"
                assert ns["STAGE_B_CLEAN"] == "StageB_Clean"
                assert len(ns["exposures"]) == 4  # type: ignore[arg-type]
                assert len(ns["pass_drops"]) == 4  # type: ignore[arg-type]
                assert any(p.absolute_drop > 0.0 for p in ns["pass_drops"])  # type: ignore[attr-defined,union-attr]
    finally:
        os.chdir(prev_cwd)
