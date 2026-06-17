# Generated panel widgets for the scGrapHiC TUI. Regenerate: _gen_tui_split.py
# fmt: off
from __future__ import annotations

from textual.containers import Horizontal
from textual.widgets import (
    Button, Input, Label, Select, Static, Switch,
)

WELCOME_TEXT = """\
[bold cyan]scGrapHiC[/bold cyan] predicts cell-type-specific pseudo-bulk scHi-C \
contact maps from pseudo-bulk scRNA-seq data and a bulk Hi-C structural prior \
via graph-based deconvolution.

[bold]Pipeline overview:[/bold]

  [cyan]1.[/cyan]  [bold]Parse RNA-seq[/bold]   \u2014 convert UMI cell-by-gene matrices to
                     per-chromosome 50 kb-binned signal tracks (.npy)

  [cyan]2.[/cyan]  [bold]Parse scHi-C[/bold]    \u2014 convert sparse contact pairs to
                     binned contact matrices (.npy)
                     [dim](only needed if you have ground-truth scHi-C data)[/dim]

  [cyan]3.[/cyan]  [bold]Pseudobulk[/bold]      \u2014 aggregate cells by cluster, apply
                     library-size normalisation, build train / val / test .npz

  [cyan]4.[/cyan]  [bold]Inference[/bold]        \u2014 run the pretrained mouse checkpoint
                     (scgraphic.ckpt) and evaluate with GenomeDISCO / SCC / SSIM

  [cyan]5.[/cyan]  [bold]Fine-tune[/bold]        \u2014 adapt the pretrained weights to your
                     own cell types with a lower learning rate and early stopping

  [cyan]6.[/cyan]  [bold]Analysis[/bold]         \u2014 post-hoc visualisations: UMAP, contact
                     maps, metrics summary

[dim]Select a step from the sidebar on the left to get started.[/dim]
"""


# ── Step 0: Setup ─────────────────────────────────────────────────────────
def build_setup(app):
    yield Static("[bold]Step 0 — Environment Setup[/bold]", markup=True)
    yield Static(
        "Verify that your environment is ready to run the scGrapHiC "
        "pipeline. Click [bold]Check Environment[/bold] to validate your "
        "Python packages, GPU availability, and key file paths.\n",
        markup=True,
    )

    yield Static("", classes="section-divider")
    yield Static(
        "[bold cyan]System Information[/bold cyan]", markup=True,
    )
    yield Static(
        "[dim]Click the button below to scan your conda environment "
        "and report installed packages, GPU status, and missing "
        "dependencies.[/dim]\n",
        markup=True,
    )
    yield Horizontal(
        Button(
            "🔍 Check Environment", id="run-env-check",
            variant="primary", classes="run-btn",
        ),
    )

    yield Static("", classes="section-divider")
    yield Static(
        "[bold cyan]Download Datasets[/bold cyan]", markup=True,
    )
    yield Static(
        "Download the reference datasets required by the pipeline "
        "(GTF annotation, bulk Hi-C priors, scRNA-seq / scHi-C from "
        "GEO). Files are only downloaded if they do not already exist "
        "locally.\n\n"
        "[dim]Note: large files (several GB) may take a while. The "
        "download runs in the background and progress is shown in the "
        "log panel below.[/dim]\n",
        markup=True,
    )
    yield Label("Data root directory", classes="field-label")
    yield Static(
        "[dim]Base directory where raw / preprocessed / processed data "
        "will be stored.  Defaults to the SCGRAPHIC_DATA_DIR environment "
        "variable if set.[/dim]",
        markup=True,
    )
    yield Input(
        placeholder="/path/to/scgraphic_data",
        id="setup-data-dir", classes="field-input",
    )
    yield Horizontal(
        Button(
            "⬇ Download Datasets", id="run-download",
            variant="primary", classes="run-btn",
        ),
    )


# ── Welcome ───────────────────────────────────────────────────────────────
def build_welcome(app):
    yield Static(WELCOME_TEXT, id="welcome-body", markup=True)
    yield Static("", classes="section-divider")
    yield Static("[bold]Run Configuration[/bold]", markup=True)
    yield Label(
        "Do you have scHi-C ground-truth data?", classes="field-label"
    )
    yield Static(
        "[dim]Choose [bold]blind prediction[/bold] if you only have "
        "scRNA-seq data. The model will predict Hi-C contact maps "
        "purely from gene expression.\n"
        "Choose [bold]ground truth[/bold] if you also have matching "
        "scHi-C data for training, validation, and evaluation.[/dim]\n",
        markup=True,
    )
    yield Select(
        options=[
            ("Blind prediction \u2014 scRNA-seq only", "blind"),
            ("Ground truth available \u2014 scRNA-seq + scHi-C", "groundtruth"),
        ],
        id="run-mode",
        value=app._run_mode,
    )
    yield Static("", classes="section-divider")
    yield Static(
        "[bold]Batch Execution[/bold]", markup=True,
    )
    yield Static(
        "[dim]Run all applicable pipeline steps sequentially. Steps "
        "that are disabled in the current mode (e.g. scHi-C in blind "
        "mode) will be skipped automatically.[/dim]\n",
        markup=True,
    )
    yield Horizontal(
        Button(
            "▶ Run All Steps", id="run-all",
            variant="primary", classes="run-btn",
        ),
    )

# ── Step 1: Parse RNA-seq ─────────────────────────────────────────────────
def build_rna(app):
    yield Static("[bold]Step 1 \u2014 Parse scRNA-seq[/bold]", markup=True)
    yield Static(
        "Convert scRNA-seq expression data to per-chromosome 50 kb "
        "signal tracks (.npy) used as node features by the model.\n\n"
        "[bold]Supported input formats:[/bold]\n"
        "  [cyan]\u2022[/cyan]  .h5ad (AnnData) \u2014 recommended; "
        "self-contained matrix + metadata\n"
        "  [cyan]\u2022[/cyan]  .h5 (10x Genomics Cell Ranger filtered/"
        "raw feature matrix)\n"
        "  [cyan]\u2022[/cyan]  10x MEX directory (matrix.mtx.gz + "
        "barcodes.tsv.gz + features.tsv.gz)\n"
        "  [cyan]\u2022[/cyan]  .loom (Linnarsson Lab)\n"
        "  [cyan]\u2022[/cyan]  .csv / .tsv / .csv.gz / .tsv.gz "
        "(dense cell-by-gene matrix)\n",
        markup=True,
    )

    yield Label(
        "Expression data (file or 10x MEX directory)",
        classes="field-label",
    )
    yield Static(
        "[dim]Provide a single file (.h5ad, .h5, .loom, .csv, .tsv) "
        "or a Cell Ranger output directory containing matrix.mtx.gz + "
        "barcodes.tsv.gz + features.tsv.gz[/dim]",
        markup=True,
    )
    yield Input(
        placeholder="/path/to/data.h5ad  or  /path/to/10x_mtx_dir/",
        id="rna-matrix", classes="field-input",
    )

    yield Label("GTF3 annotation file (.gff3.gz)", classes="field-label")
    yield Input(
        placeholder="/path/to/gencode.vM23.annotation.gff3.gz",
        id="rna-gtf", classes="field-input",
    )

    yield Label(
        "Cell cluster metadata (.csv with cell_type column)",
        classes="field-label",
    )
    yield Static(
        "[dim]Optional for .h5ad / .loom if the object already contains "
        "a cell_type (or similar) column in .obs[/dim]",
        markup=True,
    )
    yield Input(
        placeholder="/path/to/metadata.csv",
        id="rna-meta", classes="field-input",
    )

    yield Label("Barcode file (.txt, one barcode per line)", classes="field-label")
    yield Static(
        "[dim]Optional for .h5ad, 10x .h5, 10x MEX, .loom \u2014 "
        "barcodes are extracted from the data object automatically[/dim]",
        markup=True,
    )
    yield Input(
        placeholder="/path/to/barcodes.txt",
        id="rna-barcodes", classes="field-input",
    )

    yield Static(
        "\n[dim italic]R users: convert Seurat objects to .h5ad with "
        "SeuratDisk::Convert() or sceasy before importing.[/dim italic]",
        markup=True,
    )
    yield Label("Output directory", classes="field-label")
    yield Input(
        placeholder="/path/to/output/RNAseq",
        id="rna-out", classes="field-input",
    )
    yield Label("Chromosome sizes file (chrom.sizes)", classes="field-label")
    yield Static(
        "[dim]Space-separated file: chrom_name  size (one per line). "
        "Required for binning RNA-seq tracks.[/dim]",
        markup=True,
    )
    yield Input(
        placeholder="/path/to/chrom.sizes",
        id="rna-chrom-sizes", classes="field-input",
    )
    yield Label("Resolution (bp)", classes="field-label")
    yield Input(value="50000", id="rna-res", classes="field-input")
    yield Label("Minimum cells per cluster (0 = include all)", classes="field-label")
    yield Input(value="0", id="rna-min-cells", classes="field-input")
    yield Horizontal(
        Button(
            "\u2714 Validate", id="val-rna",
            variant="default", classes="validate-btn",
        ),
        Button(
            "\U0001f50d Preview", id="preview-rna",
            variant="default", classes="validate-btn",
        ),
        Button(
            "\u25b6 Run", id="run-rna",
            variant="primary", classes="run-btn",
        ),
    )

# ── Step 2: Parse scHi-C ──────────────────────────────────────────────────
def build_hic(app):
    if app._run_mode == "blind":
        yield Static(
            "[bold yellow]This step is not needed in blind mode.[/bold yellow]"
            "\n\n"
            "You selected blind prediction (scRNA-seq only), so scHi-C "
            "parsing is not required. The model will generate contact-map "
            "predictions from RNA-seq data alone.\n\n"
            "[dim]To enable this step, change the run mode on the "
            "Welcome page.[/dim]",
            markup=True,
        )
        return

    yield Static("[bold]Step 2 \u2014 Parse scHi-C[/bold]", markup=True)
    yield Static(
        "Convert sparse scHi-C contact pairs to binned contact matrices "
        "(.npy) at 50 kb resolution per chromosome.\n",
        markup=True,
    )
    yield Label(
        "Pairs file directory (contains .pairs / .txt files)",
        classes="field-label",
    )
    yield Input(
        placeholder="/path/to/scHiC_pairs/",
        id="hic-pairs-dir", classes="field-input",
    )
    yield Label(
        "Barcode / cluster metadata (.csv with cell_type column)",
        classes="field-label",
    )
    yield Input(
        placeholder="/path/to/metadata.csv",
        id="hic-meta", classes="field-input",
    )
    yield Label("Output directory", classes="field-label")
    yield Input(
        placeholder="/path/to/output/scHiC",
        id="hic-out", classes="field-input",
    )
    yield Label("Chromosome sizes file (chrom.sizes)", classes="field-label")
    yield Input(
        placeholder="/path/to/chrom.sizes",
        id="hic-chrom-sizes", classes="field-input",
    )
    yield Label("Resolution (bp)", classes="field-label")
    yield Input(value="50000", id="hic-res", classes="field-input")
    yield Label("Genome (mm10 / hg38)", classes="field-label")
    yield Input(value="mm10", id="hic-genome", classes="field-input")
    yield Horizontal(
        Button(
            "\u2714 Validate", id="val-hic",
            variant="default", classes="validate-btn",
        ),
        Button(
            "\U0001f50d Preview", id="preview-hic",
            variant="default", classes="validate-btn",
        ),
        Button(
            "\u25b6 Run", id="run-hic",
            variant="primary", classes="run-btn",
        ),
    )

# ── Step 3: Pseudobulk ────────────────────────────────────────────────────
def build_pseudobulk(app):
    yield Static(
        "[bold]Step 3 \u2014 Create Pseudobulk Datasets[/bold]", markup=True
    )
    if app._run_mode == "blind":
        yield Static(
            "Aggregate preprocessed RNA-seq tracks by cell type, apply "
            "normalisations, compute Laplacian positional encodings, and "
            "write train / val / test .npz files.\n\n"
            "[bold yellow]Blind mode:[/bold yellow] scHi-C folder is not "
            "required. If you have a pre-built .npz test file from a "
            "collaborator, you may skip this step and go directly to "
            "Inference.\n",
            markup=True,
        )
    else:
        yield Static(
            "Aggregate preprocessed RNA-seq and scHi-C tracks by cell "
            "type, apply normalisations, compute Laplacian positional "
            "encodings, and write train / val / test .npz files.\n",
            markup=True,
        )

    yield Label("Pseudobulk RNA-seq folder (output from Step 1)", classes="field-label")
    yield Input(
        placeholder="/path/to/preprocessed/RNAseq",
        id="pb-rna-dir", classes="field-input",
    )

    if app._run_mode == "groundtruth":
        yield Label(
            "Pseudobulk scHi-C folder (output from Step 2)",
            classes="field-label",
        )
        yield Input(
            placeholder="/path/to/preprocessed/scHiC",
            id="pb-hic-dir", classes="field-input",
        )

    yield Label("Output .npz directory", classes="field-label")
    yield Input(
        placeholder="/path/to/output/npz",
        id="pb-out", classes="field-input",
    )
    yield Label("Dataset split", classes="field-label")
    yield Select(
        options=[
            ("train", "train"),
            ("valid", "valid"),
            ("test",  "test"),
            ("debug", "debug"),
        ],
        id="pb-split", value="train",
    )
    yield Label("Normalization algorithm", classes="field-label")
    yield Select(
        options=[
            ("library_size_normalization", "library_size_normalization"),
            ("log2_norm",   "log2_norm"),
            ("log10_norm",  "log10_norm"),
            ("zscore_norm", "zscore_norm"),
            ("sqrt_norm",   "sqrt_norm"),
        ],
        id="pb-norm", value="library_size_normalization",
    )
    yield Label("Resolution (bp)", classes="field-label")
    yield Input(value="50000", id="pb-res", classes="field-input")
    yield Label("Positional encoding dimension", classes="field-label")
    yield Input(value="16", id="pb-pe-dim", classes="field-input")

    yield Static(
        "\n[bold]Auxiliary data paths[/bold]  "
        "[dim](bulk Hi-C prior, motifs, labels)[/dim]",
        markup=True,
    )
    yield Label(
        "Bulk Hi-C directory (contains chr*_*.npz files)",
        classes="field-label",
    )
    yield Input(
        placeholder="/path/to/preprocessed/bulk/4DNFII3JV8I1",
        id="pb-bulk-dir", classes="field-input",
    )
    yield Label(
        "Motifs directory (contains ctcf/ and cpg/ sub-dirs)",
        classes="field-label",
    )
    yield Input(
        placeholder="/path/to/preprocessed/motifs",
        id="pb-motifs-dir", classes="field-input",
    )
    yield Label("Dataset labels JSON", classes="field-label")
    yield Input(
        placeholder="/path/to/dataset_labels.json",
        id="pb-labels-json", classes="field-input",
    )

    yield Horizontal(
        Button(
            "\u2714 Validate", id="val-pb",
            variant="default", classes="validate-btn",
        ),
        Button(
            "\u25b6 Run", id="run-pb",
            variant="primary", classes="run-btn",
        ),
    )

# ── Step 4: Inference ─────────────────────────────────────────────────────
def build_inference(app):
    yield Static("[bold]Step 4 \u2014 Inference[/bold]", markup=True)
    yield Static(
        "Load the pretrained mouse checkpoint and evaluate it on a "
        "finished test .npz \u2014 no training required. Outputs "
        "GenomeDISCO, SCC, SSIM, MSE and TAD-similarity scores.\n",
        markup=True,
    )
    yield Label("Model checkpoint (.ckpt)", classes="field-label")
    yield Input(
        placeholder="/path/to/scgraphic.ckpt",
        id="inf-ckpt", classes="field-input",
    )
    yield Label("Test .npz file", classes="field-label")
    yield Input(
        placeholder="/path/to/scgraphic_test.npz",
        id="inf-npz", classes="field-input",
    )
    yield Label(
        "Experiment name (used for results sub-folder)",
        classes="field-label",
    )
    yield Input(value="scgraphic", id="inf-exp", classes="field-input")
    yield Label("Results output directory", classes="field-label")
    yield Input(
        placeholder="/path/to/results",
        id="inf-results", classes="field-input",
    )
    yield Label("Device", classes="field-label")
    yield Select(
        options=[("cpu", "cpu"), ("gpu", "gpu")],
        id="inf-device", value="cpu",
    )
    yield Horizontal(
        Button(
            "\u2714 Validate", id="val-inf",
            variant="default", classes="validate-btn",
        ),
        Button(
            "\u25b6 Run", id="run-inf",
            variant="primary", classes="run-btn",
        ),
    )

# ── Step 5: Fine-tune ─────────────────────────────────────────────────────
def build_finetune(app):
    if app._run_mode == "blind":
        yield Static(
            "[bold yellow]Fine-tuning is not available in blind "
            "mode.[/bold yellow]\n\n"
            "Fine-tuning requires scHi-C ground-truth contact maps as "
            "training targets. Without them the model has no loss signal "
            "to optimise against.\n\n"
            "[dim]To enable this step, change the run mode to "
            "\"ground truth\" on the Welcome page.[/dim]",
            markup=True,
        )
        return

    yield Static("[bold]Step 5 \u2014 Fine-tune[/bold]", markup=True)
    yield Static(
        "Adapt the pretrained weights to your own cell types.\n"
        "Pass a pre-built .npz (Mode A) or per-chromosome numpy "
        "folders (Mode B).\n",
        markup=True,
    )

    yield Horizontal(
        Static(
            "Epoch  [bold cyan]\u2014[/bold cyan]",
            id="mt-epoch", classes="metric-card", markup=True,
        ),
        Static(
            "Val SCC  [bold cyan]\u2014[/bold cyan]",
            id="mt-scc", classes="metric-card", markup=True,
        ),
        Static(
            "Val GD   [bold cyan]\u2014[/bold cyan]",
            id="mt-gd", classes="metric-card", markup=True,
        ),
        Static(
            "Val SSIM [bold cyan]\u2014[/bold cyan]",
            id="mt-ssim", classes="metric-card", markup=True,
        ),
        Static(
            "Val Loss [bold cyan]\u2014[/bold cyan]",
            id="mt-loss", classes="metric-card", markup=True,
        ),
        id="metric-bar",
    )

    yield Label("Input mode", classes="field-label")
    yield Select(
        options=[
            ("Mode A \u2014 pre-built .npz files", "npz"),
            ("Mode B \u2014 per-chromosome numpy folders", "folders"),
        ],
        id="ft-mode", value="npz",
    )

    yield Label("Training .npz file", classes="field-label")
    yield Input(placeholder="/path/to/train.npz", id="ft-train-npz")
    yield Label("Validation .npz file", classes="field-label")
    yield Input(placeholder="/path/to/val.npz", id="ft-val-npz")
    yield Label("Test .npz file (optional)", classes="field-label")
    yield Input(placeholder="/path/to/test.npz", id="ft-test-npz")

    yield Label("scRNA-seq folder (Mode B only)", classes="field-label")
    yield Input(placeholder="/path/to/rnaseq_dir", id="ft-rna-dir")
    yield Label("scHi-C folder (Mode B only)", classes="field-label")
    yield Input(placeholder="/path/to/schic_dir", id="ft-hic-dir")

    yield Label("Pretrained checkpoint (.ckpt)", classes="field-label")
    yield Input(placeholder="/path/to/scgraphic.ckpt", id="ft-ckpt")
    yield Label("Output directory", classes="field-label")
    yield Input(
        placeholder="/path/to/finetune_output",
        id="ft-out",
    )
    yield Label("Experiment name", classes="field-label")
    yield Input(value="finetune_mice", id="ft-exp")
    yield Label("Epochs", classes="field-label")
    yield Input(value="100", id="ft-epochs")
    yield Label("Learning rate", classes="field-label")
    yield Input(value="1e-5", id="ft-lr")
    yield Label("Batch size", classes="field-label")
    yield Input(value="32", id="ft-batch")
    yield Label("Early stopping patience (0 = off)", classes="field-label")
    yield Input(value="30", id="ft-patience")
    yield Label("Freeze encoder (train decoder only)", classes="field-label")
    yield Switch(id="ft-freeze", value=False)
    yield Label("Resume from checkpoint (optional)", classes="field-label")
    yield Input(placeholder="/path/to/last.ckpt", id="ft-resume")

    yield Static("", classes="section-divider")
    yield Horizontal(
        Button(
            "\u2714 Validate", id="val-paths",
            variant="default", classes="validate-btn",
        ),
        Button(
            "\u25b6 Run", id="run-ft",
            variant="primary", classes="run-btn",
        ),
        Button(
            "\u25a0  Stop", id="stop-ft",
            variant="error", classes="run-btn", disabled=True,
        ),
    )

# ── Step 6: Analysis ──────────────────────────────────────────────────────
def build_analysis(app):
    yield Static("[bold]Post-hoc Analysis[/bold]", markup=True)
    yield Static(
        "Generate visualisations from your preprocessed data and model "
        "results. Outputs are saved as image files in the directory you "
        "specify.\n",
        markup=True,
    )

    # ── Metrics Summary ──
    yield Static("", classes="section-divider")
    yield Static(
        "[bold cyan]Metrics Summary[/bold cyan]", markup=True,
    )
    yield Static(
        "Parse inference results and generate a summary table of "
        "SCC, GenomeDISCO, SSIM, MSE, and TAD-similarity scores per "
        "cell type and chromosome. Saves a CSV file and displays the "
        "results in the log panel.\n",
        markup=True,
    )
    yield Label(
        "Results directory (from Inference step)",
        classes="field-label",
    )
    yield Input(
        placeholder="/path/to/inference_results/experiment_name",
        id="ana-metrics-dir", classes="field-input",
    )
    yield Horizontal(
        Button(
            "\u25b6 Summarise Metrics", id="run-metrics",
            variant="primary", classes="run-btn",
        ),
    )

    # ── UMAP ──
    yield Static("", classes="section-divider")
    yield Static("[bold cyan]UMAP Generation[/bold cyan]", markup=True)
    yield Static(
        "Project cells into a 2-D UMAP embedding coloured by cell type. "
        "Requires the cell-by-gene matrix and cluster metadata from "
        "Step 1.\n",
        markup=True,
    )
    yield Label(
        "Expression data (.h5ad / .h5 / .loom / .csv / .tsv / 10x MEX dir)",
        classes="field-label",
    )
    yield Input(
        placeholder="/path/to/data.h5ad  or  /path/to/10x_mtx_dir/",
        id="ana-matrix", classes="field-input",
    )
    yield Label(
        "Cell metadata (.csv with cell_type column)",
        classes="field-label",
    )
    yield Static(
        "[dim]Optional for .h5ad / .loom if the object contains "
        "cell_type in .obs[/dim]",
        markup=True,
    )
    yield Input(
        placeholder="/path/to/metadata.csv",
        id="ana-meta", classes="field-input",
    )
    yield Label("Output directory for plots", classes="field-label")
    yield Input(
        placeholder="/path/to/analysis_output",
        id="ana-out", classes="field-input",
    )

    yield Static("", classes="section-divider")
    yield Static(
        "[bold]UMAP Parameters[/bold]", markup=True,
    )
    yield Label("n_neighbors (default 15)", classes="field-label")
    yield Input(value="15", id="ana-umap-neighbors", classes="field-input")
    yield Label("min_dist (default 0.5)", classes="field-label")
    yield Input(value="0.5", id="ana-umap-min-dist", classes="field-input")
    yield Label("n_components (default 2)", classes="field-label")
    yield Input(value="2", id="ana-umap-components", classes="field-input")

    yield Horizontal(
        Button(
            "\u25b6 UMAP", id="run-umap",
            variant="primary", classes="run-btn",
        ),
    )

    # ── Contact-map visualisation ──
    yield Static("", classes="section-divider")
    yield Static(
        "[bold cyan]Contact Map Visualisation[/bold cyan]", markup=True
    )
    yield Static(
        "Visualise predicted and/or ground-truth contact maps from "
        "inference results. The tool will traverse the results directory "
        "structure (stage/tissue/cell_type/...) and generate side-by-side "
        "predicted vs. target heatmaps.\n",
        markup=True,
    )
    yield Label("Results directory (from Inference step)", classes="field-label")
    yield Input(
        placeholder="/path/to/inference_results",
        id="ana-results", classes="field-input",
    )
    yield Label("Chromosome (e.g. chr1, or 'all' for every chromosome)", classes="field-label")
    yield Input(value="chr1", id="ana-chrom", classes="field-input")
    yield Label("Max plots per cell type (0 = all)", classes="field-label")
    yield Input(value="5", id="ana-max-plots", classes="field-input")
    yield Horizontal(
        Button(
            "\u25b6 Visualise", id="run-viz",
            variant="primary", classes="run-btn",
        ),
    )
