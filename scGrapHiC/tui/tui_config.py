# ── Path and step config for scGrapHiC TUI ───────────────────────────────
from __future__ import annotations

import glob as _glob
from pathlib import Path

# ── Path constants ──────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
SRC_DIR    = BASE_DIR / "src"
FINETUNE   = BASE_DIR / "finetune_mice.py"
INFERENCE  = BASE_DIR / "inference_LiMCA.py"
PSEUDOBULK = BASE_DIR / "create_pseudobulk_LiMCA.py"
PARSE_RNA  = BASE_DIR / "parse_scrnaseq_LiMCA.py"
PARSE_HIC  = BASE_DIR / "parse_schic_LiMCA.py"
DOWNLOAD   = SRC_DIR  / "download_datasets.py"

SAVED_PATHS_FILE = BASE_DIR / ".scgraphic_saved_paths.json"

# ── Step definitions ───────────────────────────────────────────────────────
STEPS = [
    ("setup",      "  0 · Setup"),
    ("welcome",    "  scGrapHiC"),
    ("rna",        "  1 · Parse RNA-seq"),
    ("hic",        "  2 · Parse scHi-C"),
    ("pseudobulk", "  3 · Pseudobulk"),
    ("inference",  "  4 · Inference"),
    ("finetune",   "  5 · Fine-tune"),
    ("analysis",   "  6 · Analysis"),
]

STEP_SUBTITLES = {
    "setup":      "Environment check, dependency validation, and data download",
    "welcome":    "Overview & run configuration",
    "rna":        "Preprocess scRNA-seq UMI matrices into genomic tracks",
    "hic":        "Preprocess sparse scHi-C contact pairs into binned matrices",
    "pseudobulk": "Assemble train / val / test .npz datasets",
    "inference":  "Run the pretrained model — no training required",
    "finetune":   "Adapt the mouse checkpoint to your own cell types",
    "analysis":   "Post-hoc visualisations and quality checks",
}

# ── RNA input formats ─────────────────────────────────────────────────────
SELF_CONTAINED_FORMATS = {"h5ad", "10x_h5", "10x_mtx", "loom"}


def _detect_rna_format(path_str: str) -> str:
    """Auto-detect scRNA-seq input format from a file path or directory."""
    if not path_str:
        return "unknown"
    p = Path(path_str)
    if p.is_dir():
        if _glob.glob(str(p / "matrix.mtx*")):
            return "10x_mtx"
        return "unknown_dir"
    name = p.name.lower()
    if name.endswith(".h5ad"):
        return "h5ad"
    if name.endswith(".h5"):
        return "10x_h5"
    if name.endswith(".loom"):
        return "loom"
    if name.endswith((".csv.gz", ".csv")):
        return "csv"
    if name.endswith((".tsv.gz", ".tsv")):
        return "tsv"
    return "unknown"
