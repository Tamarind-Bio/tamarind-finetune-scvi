"""scVI-tools integration and mapping: the training and inference logic of Tamarind's built-in scVI tools.

VENDORED from tamarind-utils run_scripts/run_scvi.py @ 902329d6fde8543587ff656785029af3b68cfbf8 (Tamarind's own code).
Same algorithm, defaults, data preparation and seed as the built-in `scvi` (mode integrate) and `scvi-inference`
(mode inference with the customer's own model) tools. No pretrained weights exist for this tool: every model trains
from scratch on the uploaded cells.

The model follows the inputs, so there is no model picker:

    totalVI   the matrix has antibody-capture (CITE-seq protein) features
    scANVI    a cell type column is given (scVI first, then scANVI on the labels)
    scVI      otherwise; removes the differences between batches when a batch column is given

What changed relative to the built-in script (each is listed again in the README):
  * integrate() and map_query() take the job dict and the output folder as arguments (the built-in read
    sc_input/job.json and /home/ubuntu) and integrate() takes `hooks`, an object that supplies Lightning callbacks
    and decides where the saved model goes. With the default hooks it behaves as the built-in does (model in
    <out>/model).
  * every model.train() in integrate() passes check_val_every_n_epoch=1, so the validation ELBO exists in
    fixed-epoch runs too (scvi-tools only evaluates validation when early stopping is on).
  * map_query() serves a model trained here from a weights directory (reference=None path only); the four public
    reference models of the built-in scvi-reference-mapping tool are not part of this repo.
  * integrate() and map_query() load the count matrix through load_input(), which passes MAX_LOGICAL_BYTES (5 GiB of expanded
    input, sized to the 24Gi pod) to singlecell_io.load_job_input; the built-in passes no cap and keeps the shared 60 GiB one.
    Before that load it also reads what variable-length HDF5 values and a zip's members really expand to (check_vlen_payloads,
    check_zip_expansion), which the shared header checks cannot see, and the loader's dense antibody-capture table is refused
    when cells x protein features x 12 bytes passes the same cap (capped_protein_counts replaces singlecell_io.protein_counts).
  * history.json, the main()/CLI wrapper and the exit-2 input-error marker are not carried over.
"""
import json
import math
import os
import re
import time

import numpy as np
import pandas as pd

import singlecell_io as scio
from singlecell_io import InputError

MODEL_DIRNAME = "model"
# The comparator when no second group is named: every other cell that has a group value. Not a
# value a column can hold (it starts with a NUL), so it never collides with a real group.
OTHER_GROUP = "\x00all other cells"
REFERENCE_INFO = "tamarind_reference.json"
REFERENCE_LATENT = "reference_latent.npy"
REFERENCE_LABELS = "reference_labels.csv"
DE_FILENAME = "differential_expression.csv"

# Column names the model is registered with, so a query can be set up without knowing what the
# customer called their columns in the reference upload.
BATCH_KEY = "_tamarind_batch"
LABEL_KEY = "_tamarind_label"
GROUP_KEY = "_tamarind_group"
UNLABELED = "_tamarind_unlabeled"
REFERENCE_BATCH = "reference"
QUERY_BATCH = "query"
QUERY_BATCH_PREFIX = "query: "

MIN_CELLS = 50
MIN_GENE_OVERLAP = 0.5
MIN_GROUP_CELLS = 10
LABEL_NEIGHBORS = 15
MAPPING_AUTO_EPOCHS = 100
# Denoised expression is dense (cells x genes used); above this many values it is skipped.
DENOISED_MAX_VALUES = 300_000_000
SEED = 0

# scArches-ready architecture (scvi-tools' reference-mapping tutorials): layer norm instead of
# batch norm and batch-aware encoders let a query's batches be added later without retraining.
ARCHES_KWARGS = {"use_layer_norm": "both", "use_batch_norm": "none", "encode_covariates": True,
                 "dropout_rate": 0.2, "n_layers": 2}
TOTALVI_ARCHES_KWARGS = {"use_layer_norm": "both", "use_batch_norm": "none"}



def _log(message):
    print(f"[scvi] {message}", flush=True)

def _set_gene_names(adata, gene_column):
    """Name genes by the chosen IDs (version suffixes stripped), summing genes that share an ID."""
    import anndata
    import scipy.sparse as sp

    from_column = bool(gene_column and gene_column in adata.var.columns)
    raw = adata.var[gene_column] if from_column else pd.Series(adata.var_names, index=adata.var_names)
    text = raw.astype(str).str.strip()
    # An MTX feature table with an empty ID reads back as the string "nan".
    missing = (raw.isna() | (text == "") | text.str.lower().isin(["nan", "none"])).values
    where = f"the gene name column '{gene_column}'" if from_column else "the file's gene names"
    if missing.all():
        raise InputError(f"Every gene is unnamed in {where}.")
    if missing.any():
        # Summing every unnamed gene into one "nan" gene would mix unrelated features.
        _log(f"dropping {int(missing.sum())} genes with no name in {where}")
        adata = adata[:, ~missing].copy()
    ids = pd.Index(scio.input_gene_ids(adata, gene_column).map(scio.strip_version).astype(str))
    if ids.is_unique:
        adata.var_names = ids
        return adata
    genes = pd.Index(pd.unique(ids))
    indicator = sp.csr_matrix((np.ones(len(ids), dtype=np.float32), (np.arange(len(ids)), genes.get_indexer(ids))),
                              shape=(len(ids), len(genes)))
    _log(f"summing {len(ids) - len(genes)} genes that share an ID with another")
    merged = anndata.AnnData(X=sp.csr_matrix(sp.csr_matrix(adata.X) @ indicator, dtype=np.float32),
                             obs=adata.obs, var=pd.DataFrame(index=genes), obsm=dict(adata.obsm), uns=dict(adata.uns))
    return merged


def _labels(values, column):
    """Label strings with missing or blank values marked unlabeled (scANVI trains semi-supervised)."""
    text = values.astype("string").str.strip()
    if (text == UNLABELED).any():
        raise InputError(f"The cell type column '{column}' uses the name '{UNLABELED}', which is reserved. Rename that cell type.")
    text = text.mask(text.isna() | (text == ""), UNLABELED)
    return text.astype(str).values


def _check_cell_types(adata, column, after_drop=False):
    known = set(adata.obs[LABEL_KEY]) - {UNLABELED}
    if len(known) < 2:
        why = " among the cells with counts in the genes used" if after_drop else ""
        raise InputError(f"The cell type column '{column}' needs at least 2 cell types{why}; it has {len(known)}.")


def _batches(values, column):
    text = values.astype("string").str.strip()
    missing = int((text.isna() | (text == "")).sum())
    if missing:
        raise InputError(f"{missing} cells have no value in the batch column '{column}'. Fill them in or remove those cells.")
    return text.astype(str).values


def _select_genes(adata, n_genes, batch_key):
    """Keep the n most variable genes (seurat_v3 on raw counts, per batch when there are several)."""
    adata = adata[:, np.asarray(adata.X.sum(axis=0)).ravel() > 0].copy()
    if adata.n_vars <= n_genes:
        return adata
    import scanpy as sc

    n_batches = adata.obs[batch_key].nunique()
    for key in ([batch_key, None] if n_batches > 1 else [None]):
        try:
            sc.pp.highly_variable_genes(adata, n_top_genes=n_genes, flavor="seurat_v3", batch_key=key)
            return adata[:, adata.var["highly_variable"].values].copy()
        except Exception as exc:  # loess fails on tiny or degenerate batches
            _log(f"variable-gene selection {'per batch ' if key else ''}failed ({scio._short(exc)})")
    detected = np.asarray((adata.X > 0).sum(axis=0)).ravel()
    return adata[:, np.sort(np.argsort(-detected)[:n_genes])].copy()


def _drop_empty_cells(original, working):
    keep = np.asarray(working.X.sum(axis=1)).ravel() > 0
    dropped = int((~keep).sum())
    if dropped:
        _log(f"dropping {dropped} cells with no counts in the genes used")
        working, original = working[keep].copy(), original[keep].copy()
    if working.n_obs < MIN_CELLS:
        raise InputError(f"Only {working.n_obs} cells have counts in the genes used; scVI-tools needs at least {MIN_CELLS}.")
    return original, working, dropped


def _epochs(settings):
    epochs = settings.get("max_epochs")
    return int(epochs) if epochs else None


def _train_kwargs(settings):
    # "Auto" lets scvi-tools pick the epoch count from the cell count and stop once the
    # validation loss stops improving; a set count trains exactly that many passes.
    epochs = _epochs(settings)
    return {"max_epochs": epochs, "early_stopping": epochs is None}


def _soft_max(probabilities):
    probs = probabilities.values if isinstance(probabilities, pd.DataFrame) else np.asarray(probabilities)
    return probs.max(axis=1)


def _predict(model, adata):
    labels = model.predict(adata)
    probs = model.predict(adata, soft=True)
    return np.asarray(labels).astype(str), _soft_max(probs)


def _reference_labels(ref_dir):
    """The class names saved with a totalVI reference, as the strings that were written: a type called "NA" or "null" is a
    class, not a missing value, and none may reach the vote as NaN (it would sort badly or come out as the label "nan")."""
    return pd.read_csv(os.path.join(ref_dir, REFERENCE_LABELS), dtype=str, keep_default_na=False)["label"].values


def _knn_labels(ref_latent, ref_labels, query_latent, k=LABEL_NEIGHBORS):
    """Majority label of each query cell's k nearest reference cells, with the agreeing fraction as its score."""
    from sklearn.neighbors import NearestNeighbors

    k = min(k, len(ref_labels))
    index = NearestNeighbors(n_neighbors=k).fit(ref_latent)
    _, idx = index.kneighbors(query_latent)
    neighbor_labels = np.asarray(ref_labels)[idx]
    labels, scores = [], []
    for row in neighbor_labels:
        values, counts = np.unique(row, return_counts=True)
        best = counts.argmax()
        labels.append(values[best])
        scores.append(counts[best] / len(row))
    return np.asarray(labels, dtype=object).astype(str), np.asarray(scores, dtype=np.float32)


def _device():
    import torch

    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def _history_metrics(model):
    out = {}
    for key in ("elbo_train", "elbo_validation", "reconstruction_loss_validation"):
        frame = getattr(model, "history", {}).get(key)
        if frame is not None and len(frame):
            value = float(frame.iloc[-1, 0])
            if np.isfinite(value):
                out[key] = round(value, 4)
    return out


def _groups(values, column, group1, group2):
    """The cells' group labels for differential expression, checked against the two named groups."""
    text = values.astype("string").str.strip()
    present = text.dropna()
    for name in [group1] + ([group2] if group2 else []):
        if name not in set(present):
            shown = ", ".join(map(str, present.value_counts().index[:10]))
            raise InputError(f"'{name}' is not a value of the column '{column}'. Values include: {shown}.")
    groups = text.fillna("").astype(str)
    if not group2:
        # "All other cells" means the other cells WITH a value: a cell whose group is missing or
        # blank stays "" and is in neither group, never counted among the comparator.
        groups = groups.where((groups == group1) | (groups == ""), OTHER_GROUP)
    return groups.values


def _check_groups(adata, column, group1, group2):
    counts = pd.Series(adata.obs[GROUP_KEY]).value_counts()
    first = int(counts.get(group1, 0))
    second = int(counts.get(group2 or OTHER_GROUP, 0))
    for name, n in ((group1, first), (group2 or "all other cells", second)):
        if n < MIN_GROUP_CELLS:
            raise InputError(f"The group '{name}' in '{column}' has {n} cells with counts in the genes used; "
                             f"comparing groups needs at least {MIN_GROUP_CELLS}.")


def _differential_expression(model, adata, compare, batched, out_dir):
    """Batch-aware comparison of two groups (group2 empty: every other cell), written to DE_FILENAME."""
    de = model.differential_expression(adata, groupby=GROUP_KEY, group1=compare["group1"],
                                       group2=compare.get("group2") or OTHER_GROUP, batch_correction=batched,
                                       mode="change")
    if isinstance(de, pd.DataFrame) and "group1" in de.columns:
        de = de.drop(columns=[c for c in ("comparison", "group1", "group2") if c in de.columns])
    de = de.sort_values(["is_de_fdr_0.05", "bayes_factor"] if "is_de_fdr_0.05" in de.columns else ["bayes_factor"],
                        ascending=False)
    de.index.name = "gene"
    de.reset_index().to_csv(os.path.join(out_dir, DE_FILENAME), index=False)
    significant = int(de["is_de_fdr_0.05"].sum()) if "is_de_fdr_0.05" in de.columns else None
    _log(f"differential expression: {len(de)} genes compared, {significant} significant at FDR 0.05")
    return {"de_genes": int(len(de)), "de_significant": significant, "de_group1": compare["group1"],
            "de_group2": compare.get("group2") or "all other cells", "de_column": compare["column"]}


def _denoised(model, adata):
    """The model's denoised, library-size-normalized expression of the genes it used, or None if too big."""
    if adata.n_obs * adata.n_vars > DENOISED_MAX_VALUES:
        _log(f"skipping denoised expression: {adata.n_obs} x {adata.n_vars} values is above the limit")
        return None
    values = model.get_normalized_expression(adata, library_size=1e4, return_numpy=True)
    if isinstance(values, tuple):  # totalVI returns (genes, proteins)
        values = values[0]
    return np.asarray(values, dtype=np.float32)


# ---------------------------------------------------------------------------------------------
# Inputs: the built-in tool validates these in get_inputs.py (_scvi_settings) and singlecell_inputs.py
# before the runner starts; a custom tool has no such stage, so the same checks run here.
# ---------------------------------------------------------------------------------------------

SCVI_DEFAULT_EPOCHS = 200        # get_inputs.SCVI_DEFAULT_EPOCHS: the "Training passes" default when auto is off
SCVI_MAPPING_EPOCHS = 100        # get_inputs.SCVI_MAPPING_EPOCHS == MAPPING_AUTO_EPOCHS
SCVI_MAX_EPOCHS = 1000
MAX_INPUT_BYTES = 5 * 1024**3    # singlecell_inputs.SINGLECELL_MAX_INPUT_BYTES
# What the file may expand to when loaded: an HDF5 file's uncompressed dataset bytes, or 24 bytes per declared MTX entry. NOT in
# the built-in (review round 2), which leaves singlecell_io's shared 60 GiB guards in force on a 24Gi pod. Measured on scVI
# (tracemalloc over a whole integrate(), CPU, 1 epoch, synthetic counts with ~2,000 nonzeros a cell): the peak of numpy/scipy
# buffers is 4.0 x the expanded size (4.09 at 185 MB, 4.02 at 553 MB), before the ~0.5 GB of Python and torch and the GPU's host
# memory. So 5 GiB is about 20 GiB at the peak; 6 GiB already fills the pod.
MAX_LOGICAL_BYTES = 5 * 1024**3
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


def whole_number(value, default, low, high, label):
    """singlecell_inputs.whole_number_setting."""
    if value in (None, ""):
        value = default
    if isinstance(value, bool):
        raise InputError(f"{label} must be a whole number from {low} to {high}.")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise InputError(f"{label} must be a whole number from {low} to {high}, got {value!r}.")
    if not math.isfinite(number) or number != int(number) or not low <= number <= high:
        raise InputError(f"{label} must be a whole number from {low} to {high}, got {value!r}.")
    return int(number)


def checkbox(value, default, label):
    """get_inputs._scvi_checkbox: a boolean, or "true"/"false" as environment variables and API callers send it."""
    if value in (None, ""):
        return default
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        value = value.strip().lower() == "true"
    if not isinstance(value, bool):
        raise InputError(f"{label} must be true or false, got {value!r}.")
    return value


def column_name(value, label, required=False):
    """singlecell_inputs.column_name_setting: a short plain string, or None when blank and optional."""
    if value is None or (isinstance(value, str) and not value.strip()):
        if required:
            raise InputError(f"Enter the {label}.")
        return None
    if not isinstance(value, str):
        raise InputError(f"The {label} must be a column name, got {value!r}.")
    value = value.strip()
    if len(value) > 128 or _CONTROL_CHARS.search(value):
        raise InputError(f"The {label} must be a plain column name of at most 128 characters.")
    return value


def integrate_settings(values):
    """get_inputs._scvi_settings(finetune=True): the keys integrate() reads from job["settings"].

    `values` holds the hyperparameters (autoEpochs, epochs, latentDims, variableGenes) and the output options
    (denoisedExpression, compareGroups, conditionColumn, group1, group2) by their form names.
    """
    auto = checkbox(values.get("autoEpochs"), True, "Choose training length automatically")
    out = {"max_epochs": None if auto else whole_number(
        values.get("epochs"), SCVI_DEFAULT_EPOCHS, 1, SCVI_MAX_EPOCHS, "Training passes")}
    out["latent_dims"] = whole_number(values.get("latentDims"), 10, 2, 100, "Embedding size")
    out["variable_genes"] = whole_number(values.get("variableGenes"), 3000, 500, 20000, "Number of genes")
    out["denoised"] = checkbox(values.get("denoisedExpression"), False, "Add denoised expression")
    if checkbox(values.get("compareGroups"), False, "Compare two groups"):
        column = column_name(values.get("conditionColumn"), "group column", required=True)
        group1 = column_name(values.get("group1"), "first group", required=True)
        group2 = column_name(values.get("group2"), "second group")
        if group1 == group2:
            raise InputError("The two groups to compare must be different.")
        out["compare"] = {"column": column, "group1": group1, "group2": group2}
    return out


def mapping_settings(values):
    """get_inputs._scvi_settings(finetune=False): mapping has no automatic length, only Training passes (default 100)."""
    return {"max_epochs": whole_number(values.get("epochs"), SCVI_MAPPING_EPOCHS, 1, SCVI_MAX_EPOCHS, "Training passes")}


def check_vlen_payloads(path, limit):
    """Refuse an HDF5 file whose variable-length datasets (strings: cell ids, metadata) expand past `limit` in total with the
    other datasets. singlecell_io charges each such element a flat 64 bytes, which undercounts long values, and the payload
    sits uncompressed in the file's heap (a 20 MB payload gave a 20 MB file with gzip on), so it is read here, in slices
    with early exit: each element costs 64 bytes plus its length. Compound types holding strings are not looked into."""
    import h5py
    import numpy as np

    spare = limit - scio.check_hdf5_logical_size(path, limit=limit)  # flat charges; raises the shared message past the cap
    found = []
    try:
        with h5py.File(path, "r") as fh:
            fh.visititems(lambda _, obj: found.append(obj) if isinstance(obj, h5py.Dataset) and obj.dtype.kind == "O" else None)
            for ds in found:
                rows = 1 if ds.shape == () else ds.shape[0]
                for start in range(0, rows, 4096):
                    chunk = ds[()] if ds.shape == () else ds[start:start + 4096]
                    for item in np.ravel(chunk):
                        spare -= item.nbytes if isinstance(item, np.ndarray) else len(item) if isinstance(item, (bytes, str)) else 0
                    if spare < 0:
                        raise InputError(
                            f"The file's text and other variable-length values (cell ids, metadata) expand past this tool's "
                            f"{limit / 1024**3:.0f} GB limit when loaded. Shorten or drop long text columns and upload it again.")
    except OSError as exc:
        raise InputError(f"Could not read {os.path.basename(path)} as an HDF5 file: {scio._short(exc)}")


def check_zip_expansion(path, limit):
    """Refuse a zipped MTX folder whose three members together expand past `limit`, counted while decompressing (no file is
    written): the text bytes of all three, plus 64 bytes for each barcode and feature row (the loader parses those into Python
    strings, as the HDF5 path charges variable-length elements; matrix.mtx becomes arrays and has no per-row charge).
    singlecell_io charges only matrix.mtx's declared entries before loading and lets the members expand to 60 GiB while
    extracting; a small matrix beside a huge compressed barcodes or features file got through. A damaged zip is left for the
    loader to report."""
    import gzip
    import zipfile

    try:
        with zipfile.ZipFile(path) as zf:
            names = [i.filename for i in zf.infolist() if not i.is_dir()]
            members = [scio._zip_member(names, "matrix.mtx"), scio._zip_member(names, "barcodes.tsv"),
                       scio._zip_member(names, "features.tsv") or scio._zip_member(names, "genes.tsv")]  # the loader's choice
            spare = limit
            for position, member in enumerate(members):
                if member is None:
                    continue
                per_row = scio._VLEN_ITEM_BYTES if position else 0  # position 0 is matrix.mtx
                with zf.open(member) as raw:
                    source = gzip.GzipFile(fileobj=raw) if member.endswith(".gz") else raw
                    while chunk := source.read(16 * 1024**2):
                        spare -= len(chunk) + per_row * chunk.count(b"\n")
                        if spare < 0:
                            raise InputError(f"The zip's files expand to more than this tool's {limit / 1024**3:.0f} GB limit "
                                             "when unpacked. Subset the cells or upload an .h5ad file instead.")
    except (OSError, EOFError, zipfile.BadZipFile):
        return


def load_input(job, keep_protein):
    """singlecell_io.load_job_input with this tool's pod-sized cap. Every load goes through here (integrate and map_query); the
    pin calls load_job_input with no cap of its own. The headers are checked first (cheap), then what the file really expands
    to: variable-length HDF5 payloads, or the zip's members while decompressing; then the load."""
    limit = MAX_LOGICAL_BYTES
    scio.check_input_limits(job, max_bytes=limit)
    fmt = job.get("input_format") or scio.detect_format(job["input_path"])
    if fmt in ("h5ad", "10x_h5"):
        check_vlen_payloads(job["input_path"], limit)
    elif fmt == "mtx_zip":
        check_zip_expansion(job["input_path"], limit)
    return scio.load_job_input(job, keep_protein=keep_protein, max_bytes=limit)


# singlecell_io.protein_counts turns the antibody-capture columns into a dense float32 table (cells x proteins), which the stored
# bytes do not predict: a sparse column block with many protein features costs the same as a full one. Measured (tracemalloc,
# 4,000 to 20,000 cells x 200 to 2,000 proteins): the conversion peaks at 8 bytes a cell-protein pair for 4-byte counts and 12 for
# 8-byte counts, on top of the stored columns, which the cap above already counts (a realistic dense CITE-seq block peaked at 2.1
# to 2.4 x its stored bytes). The cap is checked on the pairs, from the loaded matrix, before the table is built.
PROTEIN_BYTES_PER_PAIR = 12
_shared_protein_counts = scio.protein_counts


def capped_protein_counts(adata, feature_type=scio.PROTEIN_FEATURE_TYPE):
    """singlecell_io.protein_counts, refused first when the dense table it builds would pass this tool's cap. The loader calls
    protein_counts through its module global, so scvi_run replaces that name with this function (see below): every call, in
    load_job_input's two branches, goes through the one rule."""
    mask = scio.protein_counts_mask(adata, feature_type)
    if mask is not None:
        pairs = int(adata.n_obs) * int(mask.sum())
        if pairs * PROTEIN_BYTES_PER_PAIR > MAX_LOGICAL_BYTES:
            raise InputError(
                f"The file has {adata.n_obs:,} cells x {int(mask.sum()):,} antibody-capture (protein) features, which takes about "
                f"{pairs * PROTEIN_BYTES_PER_PAIR / 1024**3:.0f} GB as a dense table, over this tool's "
                f"{MAX_LOGICAL_BYTES / 1024**3:.0f} GB limit. Keep only the protein features you need and upload it again.")
    return _shared_protein_counts(adata, feature_type)


scio.protein_counts = capped_protein_counts


def build_job(counts_path, values, settings, columns=("geneColumn", "countsLayer", "labelColumn", "batchColumn")):
    """The dict the built-in runner reads from sc_input/job.json (singlecell_inputs.stage_singlecell_input).

    counts_path: the staged count matrix (.h5ad, .h5 or .zip). values: the column-name inputs by form name.
    settings: integrate_settings() or mapping_settings().
    """
    if not counts_path:
        raise InputError("Upload a count matrix: an .h5ad file, a 10x .h5 matrix, or a zipped 10x MTX folder.")
    ext = os.path.splitext(str(counts_path))[1].lower()
    if ext not in scio.EXTENSION_FORMATS:
        raise InputError(f"Unsupported file type {ext or '(none)'} for the count matrix. Upload an .h5ad file, "
                         "a 10x .h5 matrix, or a zipped 10x MTX folder (.zip).")
    if not os.path.exists(counts_path):
        raise InputError("The count-matrix file could not be found; upload it again.")
    size = os.path.getsize(counts_path)
    if size == 0:
        raise InputError("The count-matrix file is empty.")
    if size > MAX_INPUT_BYTES:
        raise InputError("The count-matrix file is larger than 5 GB.")
    labels = {"geneColumn": ("gene_column", "gene column"), "countsLayer": ("counts_layer", "counts layer"),
              "labelColumn": ("label_column", "label column"), "batchColumn": ("batch_column", "batch column")}
    job = {"input_format": scio.EXTENSION_FORMATS[ext], "input_name": os.path.basename(str(counts_path)),
           "input_path": str(counts_path), "input_bytes": size, "settings": settings}
    for key in columns:
        name, label = labels[key]
        job[name] = column_name(values.get(key), label)
    for name in ("gene_column", "counts_layer", "label_column", "batch_column"):
        job.setdefault(name, None)
    if job["batch_column"] and job["batch_column"] == job["label_column"]:
        raise InputError("The batch column and the cell type column must be different columns.")
    return job



class DefaultHooks:
    """What the built-in tool does: no callbacks, the model saved in <out>/model."""

    def __init__(self, out_dir):
        self.out_dir = out_dir

    def train_callbacks(self, phase):
        return []

    def trained(self, phase, model, working):
        pass

    def register_model(self, write_bundle, metrics):
        write_bundle(os.path.join(self.out_dir, MODEL_DIRNAME))


def integrate(job, out_dir, tool="scvi", hooks=None):
    """Train scVI, scANVI or totalVI on the job's cells and write the results into out_dir.

    hooks.train_callbacks(phase) -> Lightning callbacks for that model.train() (phase: "scVI", "totalVI", "scANVI");
    hooks.trained(phase, model, working) runs after each model.train();
    hooks.register_model(write_bundle, metrics) must call write_bundle(directory) to save the model (model.pt,
    tamarind_reference.json and, for labelled totalVI, the reference latent space and labels) into the directory
    that becomes the registered artifact. metrics = the last-epoch ELBO numbers the built-in model card lists.
    """
    import scvi

    hooks = hooks or DefaultHooks(out_dir)
    scvi.settings.seed = SEED
    settings = job.get("settings") or {}
    started = time.time()

    original, working = load_input(job, keep_protein=True)
    counts_source = working.uns.get("tamarind_counts_source", "X")
    working = _set_gene_names(working, job.get("gene_column"))
    proteins = working.obsm.get(scio.PROTEIN_OBSM_KEY)
    batch_column, label_column = job.get("batch_column"), job.get("label_column")
    compare = settings.get("compare")

    # Read every source column before writing the internal keys, which could share a name with one.
    batches = _batches(working.obs[batch_column], batch_column) if batch_column else REFERENCE_BATCH
    if label_column:
        scio.check_obs_column(working, label_column, "label", min_classes=2)
        labels = _labels(working.obs[label_column], label_column)
    if compare:
        scio.check_obs_column(working, compare["column"], "group")
        groups = _groups(working.obs[compare["column"]], compare["column"], compare["group1"], compare.get("group2"))
    working.obs[BATCH_KEY] = batches
    if label_column:
        working.obs[LABEL_KEY] = labels
        _check_cell_types(working, label_column)
    if compare:
        working.obs[GROUP_KEY] = groups

    model_type = "totalVI" if proteins is not None else ("scANVI" if label_column else "scVI")
    working = _select_genes(working, int(settings.get("variable_genes", 3000)), BATCH_KEY)
    original, working, dropped = _drop_empty_cells(original, working)
    if label_column:  # dropping cells can remove a whole cell type
        _check_cell_types(working, label_column, after_drop=dropped > 0)
    if compare:
        _check_groups(working, compare["column"], compare["group1"], compare.get("group2"))
    latent = int(settings.get("latent_dims", 10))
    n_batches = working.obs[BATCH_KEY].nunique()
    _log(f"training {model_type} on {working.n_obs} cells x {working.n_vars} genes"
         + (f" + {proteins.shape[1]} proteins" if proteins is not None else "")
         + f", {n_batches} batch(es), {latent} latent dims, device {_device()}")

    def extra_train_kwargs(phase):
        # check_val_every_n_epoch=1: scvi-tools evaluates the held-out cells only with early stopping on, so a
        # fixed-epoch run would have no validation ELBO. Evaluating does not update any weight.
        return {"check_val_every_n_epoch": 1, "callbacks": hooks.train_callbacks(phase)}

    labels = scores = None
    if model_type == "totalVI":
        scvi.model.TOTALVI.setup_anndata(working, protein_expression_obsm_key=scio.PROTEIN_OBSM_KEY, batch_key=BATCH_KEY)
        model = scvi.model.TOTALVI(working, n_latent=latent, **TOTALVI_ARCHES_KWARGS)
        epochs = _epochs(settings)
        model.train(max_epochs=epochs, early_stopping=epochs is None, **extra_train_kwargs("totalVI"))
        hooks.trained("totalVI", model, working)
    else:
        scvi.model.SCVI.setup_anndata(working, batch_key=BATCH_KEY, labels_key=LABEL_KEY if label_column else None)
        model = scvi.model.SCVI(working, n_latent=latent, gene_likelihood="nb", **ARCHES_KWARGS)
        model.train(**_train_kwargs(settings), **extra_train_kwargs("scVI"))
        hooks.trained("scVI", model, working)
        if model_type == "scANVI":
            vae_metrics = _history_metrics(model)
            model = scvi.model.SCANVI.from_scvi_model(model, unlabeled_category=UNLABELED)
            model.train(max_epochs=20, n_samples_per_label=100, **extra_train_kwargs("scANVI"))
            hooks.trained("scANVI", model, working)
            labels, scores = _predict(model, working)
    trained = time.time()
    embedding = model.get_latent_representation()

    extra = {}
    if compare:
        os.makedirs(out_dir, exist_ok=True)
        extra.update(_differential_expression(model, working, compare, n_batches > 1, out_dir))
    if settings.get("denoised"):
        values = _denoised(model, working)
        extra["denoised"] = values is not None
        if values is not None:
            original.obsm["X_scvi_denoised"] = values
            original.uns["scvi_denoised_genes"] = np.asarray(working.var_names.astype(str))

    info = {
        "tool": tool,
        "model_type": model_type,
        "scvi_tools_version": scvi.__version__,
        "cells": int(working.n_obs),
        "genes": int(working.n_vars),
        "gene_id_kind": scio.classify_gene_ids(working.var_names)["kind"],
        "latent_dims": latent,
        "batch_column": batch_column,
        "label_column": label_column,
        "batches": sorted(map(str, working.obs[BATCH_KEY].unique())),
        "proteins": list(map(str, proteins.columns)) if proteins is not None else None,
        "cell_types": sorted(set(working.obs[LABEL_KEY]) - {UNLABELED}) if label_column else None,
    }
    metrics = _history_metrics(model) if model_type != "scANVI" else vae_metrics

    def write_bundle(model_dir):
        os.makedirs(model_dir, exist_ok=True)
        model.save(model_dir, overwrite=True, save_anndata=False)
        if model_type == "totalVI" and label_column:
            # totalVI has no classifier, so a query is labelled by its nearest reference cells.
            known = working.obs[LABEL_KEY].values != UNLABELED
            np.save(os.path.join(model_dir, REFERENCE_LATENT), embedding[known].astype(np.float32))
            pd.DataFrame({"label": working.obs[LABEL_KEY].values[known]}).to_csv(
                os.path.join(model_dir, REFERENCE_LABELS), index=False)
        with open(os.path.join(model_dir, REFERENCE_INFO), "w") as fh:
            json.dump(info, fh, indent=2)

    hooks.register_model(write_bundle, metrics)

    summary = scio.write_outputs(
        original, out_dir, tool=tool, model=model_type, embedding=embedding,
        labels=labels, label_scores=scores,
        extra_summary={
            "model_type": model_type, "counts_source": counts_source, "genes_used": int(working.n_vars),
            "cells_dropped": dropped, "latent_dims": latent, "epochs_trained": _epochs_trained(model),
            "batches": len(info["batches"]), "proteins": len(info["proteins"] or []),
            "labeled_cells": int((working.obs[LABEL_KEY] != UNLABELED).sum()) if label_column else None,
            "metrics": metrics, "device": _device(), "train_seconds": round(trained - started, 1),
            "seconds": round(time.time() - started, 1), "scvi_tools_version": scvi.__version__, **extra,
        })
    _log(f"done: {summary['cells']} cells, {summary['embedding_dims']} dims, {summary['seconds']} s")
    return summary


def _epochs_trained(model):
    frame = getattr(model, "history", {}).get("elbo_train")
    return int(len(frame)) if frame is not None else None


# Everything an scVI-tools model.pt pickles (scvi-tools 1.x save(): the module's state dict, the
# AnnData registry with its pandas frames, var_names): containers, numpy and pandas reconstruction,
# and torch tensors. A user's model is downloaded from storage its owner can write to, and
# scvi-tools loads it with torch.load(weights_only=False), which runs whatever the pickle names.
# So the file is vetted first with an unpickler that can only reach these names.
CHECKPOINT_GLOBALS = frozenset({
    ("builtins", "bytes"), ("builtins", "bytearray"), ("builtins", "dict"), ("builtins", "list"),
    ("builtins", "set"), ("builtins", "frozenset"), ("builtins", "tuple"), ("builtins", "slice"),
    ("builtins", "complex"), ("builtins", "object"), ("_codecs", "encode"),
    ("collections", "OrderedDict"), ("collections", "defaultdict"),
    ("numpy", "dtype"), ("numpy", "ndarray"), ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("pandas._libs.internals", "_unpickle_block"), ("pandas.core.frame", "DataFrame"),
    ("pandas.core.series", "Series"), ("pandas.core.internals.managers", "BlockManager"),
    ("pandas.core.internals.managers", "SingleBlockManager"), ("pandas.core.indexes.base", "Index"),
    ("pandas.core.indexes.base", "_new_Index"), ("pandas.core.indexes.range", "RangeIndex"),
    ("pandas.core.arrays.categorical", "Categorical"), ("pandas.core.indexes.category", "CategoricalIndex"),
    ("pandas.core.dtypes.dtypes", "CategoricalDtype"),
    ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_parameter"),
    ("torch", "Size"), ("torch", "device"),
    *(("torch", f"{kind}Storage") for kind in ("Float", "Double", "Half", "BFloat16", "Long", "Int", "Short", "Char", "Byte", "Bool")),
})


class _Inert:
    """Stands in for every object while vetting: building it runs nothing."""

    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return _Inert()

    def __setstate__(self, state):
        pass

    def __setitem__(self, key, value):
        pass

    def append(self, value):
        pass

    def extend(self, values):
        pass


def check_checkpoint(path):
    """Refuse a model.pt whose pickle names anything outside CHECKPOINT_GLOBALS. Imports and runs nothing."""
    import pickle
    import zipfile

    class Vetting(pickle.Unpickler):
        def find_class(self, module, name):
            module = {"__builtin__": "builtins", "copy_reg": "copyreg"}.get(module, module)  # protocol 2 names
            if (module, name) not in CHECKPOINT_GLOBALS:
                raise InputError(f"The selected model's file contains '{module}.{name}', which a scVI-tools "
                                 "model does not. Pick a model trained with scVI Integration.")
            return _Inert

        def persistent_load(self, pid):
            return _Inert()

    try:
        with zipfile.ZipFile(path) as archive:
            pickles = [n for n in archive.namelist() if n.endswith(".pkl")]
            if not pickles:
                raise InputError("The selected model's file is not a scVI-tools model.")
            for member in pickles:
                with archive.open(member) as fh:
                    Vetting(fh).load()
    except InputError:
        raise
    except Exception as exc:
        raise InputError("The selected model's file could not be read as a scVI-tools model.") from exc



def _user_reference(ref_dir):
    path = os.path.join(ref_dir, REFERENCE_INFO)
    if not os.path.exists(path):
        raise InputError("The selected model is not a scVI-tools model. Pick a model trained with scVI Integration.")
    model = os.path.join(ref_dir, "model.pt")
    if not os.path.exists(model):
        raise InputError("The selected model has no model.pt. Pick a model trained with scVI Integration.")
    check_checkpoint(model)
    with open(path) as fh:
        return json.load(fh)

def _registry_setup(ref_dir):
    """(batch key, label key, unlabeled category, counts layer, reference batch names, n genes) from the saved model."""
    import torch

    # Read the saved model onto the CPU: the public references were saved from a GPU, and
    # scvi-tools' load_registry would try to put their tensors back on one.
    saved = torch.load(os.path.join(ref_dir, "model.pt"), map_location="cpu", weights_only=False)
    registry = saved["attr_dict"]["registry_"]
    setup = registry["setup_args"]
    fields = registry["field_registries"]
    batches = list(map(str, fields.get("batch", {}).get("state_registry", {}).get("categorical_mapping", [])))
    return {"batch_key": setup.get("batch_key"), "labels_key": setup.get("labels_key"),
            "unlabeled": setup.get("unlabeled_category"), "layer": setup.get("layer"), "batches": batches}


def map_query(job, out_dir, ref_dir, tool="scvi-inference"):
    """Map the uploaded cells onto a model trained by this tool (ref_dir holds model.pt + tamarind_reference.json).

    Not a forward pass: scArches trains the query batches' weights for `max_epochs` (default 100) first.
    """
    import scvi

    scvi.settings.seed = SEED
    settings = job.get("settings") or {}
    started = time.time()

    info = _user_reference(ref_dir)
    model_type = info["model_type"]
    scvi_cls = {"scVI": scvi.model.SCVI, "scANVI": scvi.model.SCANVI, "totalVI": scvi.model.TOTALVI}[model_type]
    setup = _registry_setup(ref_dir)

    original, working = load_input(job, keep_protein=model_type == "totalVI")
    counts_source = working.uns.get("tamarind_counts_source", "X")
    working = _set_gene_names(working, job.get("gene_column"))
    if model_type == "totalVI":
        _query_proteins(working, info)

    batch_column = job.get("batch_column")
    batches = _query_batches(_batches(working.obs[batch_column], batch_column) if batch_column else None,
                             working.n_obs, setup["batches"])
    if setup["batch_key"]:
        working.obs[setup["batch_key"]] = batches
    if setup["labels_key"]:
        working.obs[setup["labels_key"]] = setup["unlabeled"]
    if setup["layer"]:
        working.layers[setup["layer"]] = working.X.copy()

    working, found, overlap = _match_genes(scvi_cls, working, ref_dir, info)
    original, working, dropped = _drop_empty_cells(original, working)
    _log(f"mapping {working.n_obs} cells onto the {model_type} reference, device {_device()}")
    model = scvi_cls.load_query_data(working, ref_dir)
    epochs = _epochs(settings)
    # "Auto" for mapping is MAPPING_AUTO_EPOCHS (scvi-tools' reference-mapping tutorials), not the
    # training heuristic, which asks up to 400 passes of a query whose only new weights are its batches.
    train_kwargs = {"max_epochs": epochs or MAPPING_AUTO_EPOCHS, "plan_kwargs": {"weight_decay": 0.0}}
    if model_type != "scANVI":
        train_kwargs["early_stopping"] = epochs is None
    model.train(**train_kwargs)
    embedding = model.get_latent_representation()

    labels = scores = None
    if model_type == "scANVI":
        labels, scores = _predict(model, working)
    elif os.path.exists(os.path.join(ref_dir, REFERENCE_LATENT)):
        labels, scores = _knn_labels(np.load(os.path.join(ref_dir, REFERENCE_LATENT)), _reference_labels(ref_dir), embedding)

    reference_summary = {"reference_cells": info.get("cells")}
    summary = scio.write_outputs(
        original, out_dir, tool=tool, model=model_type, embedding=embedding,
        labels=labels, label_scores=scores,
        extra_summary={
            "model_type": model_type, "counts_source": counts_source, **reference_summary,
            "reference_genes": len(working.var_names), "genes_found": found, "gene_overlap": round(overlap, 4),
            "cells_dropped": dropped, "epochs_trained": _epochs_trained(model), "device": _device(),
            "seconds": round(time.time() - started, 1), "scvi_tools_version": scvi.__version__,
        })
    _log(f"done: {summary['cells']} cells, {summary['seconds']} s")
    return summary

def _match_genes(scvi_cls, working, ref_dir, info):
    ref_genes = scvi_cls.prepare_query_anndata(working, ref_dir, return_reference_var_names=True)
    found = int(pd.Index(ref_genes).isin(working.var_names).sum())
    overlap = found / max(len(ref_genes), 1)
    _log(f"{found} of the reference's {len(ref_genes)} genes are in the query ({overlap:.0%})")
    if overlap < MIN_GENE_OVERLAP:
        query_kind = scio.classify_gene_ids(working.var_names)["kind"]
        hint = ""
        if query_kind != info.get("gene_id_kind"):
            hint = (f" The reference names genes by {_kind_label(info.get('gene_id_kind'))} and this file by "
                    f"{_kind_label(query_kind)}; name the gene-metadata column that matches the reference.")
        raise InputError(
            f"Only {found} of the reference's {len(ref_genes)} genes are in this file ({overlap:.0%}); "
            f"mapping needs at least {MIN_GENE_OVERLAP:.0%}." + hint)
    # Subset to the reference's genes in its order, zero-filling the ones the query lacks.
    prepared = scvi_cls.prepare_query_anndata(working, ref_dir, inplace=False)
    return prepared, found, overlap

def _kind_label(kind):
    return "Ensembl IDs" if kind == "ensembl" else "gene symbols"

def _query_batches(names, n_cells, reference_batches):
    """Query batch labels that never equal a reference batch.

    load_query_data adds weights only for NEW batch categories, so a query batch that shares a
    reference batch's name would be merged into it instead of being learned. Each query batch gets a
    "query" prefix, made longer until no label collides with a reference one.
    """
    taken = set(map(str, reference_batches))
    labels = np.full(n_cells, "", dtype=object) if names is None else np.asarray(names, dtype=object)
    prefix = QUERY_BATCH if names is None else QUERY_BATCH_PREFIX
    while True:
        out = np.array([prefix + str(b) for b in labels], dtype=object)
        if taken.isdisjoint(out):
            return out.astype(str)
        prefix = "_" + prefix

def _query_proteins(working, info):
    wanted = info.get("proteins") or []
    proteins = working.obsm.get(scio.PROTEIN_OBSM_KEY)
    if proteins is None:
        raise InputError("This reference was trained on CITE-seq data with protein counts, and the file has no "
                         "antibody-capture features. Upload the query's matrix with its protein counts.")
    missing = [p for p in wanted if p not in proteins.columns]
    if missing:
        raise InputError(f"The query is missing {len(missing)} of the reference's proteins: "
                         + ", ".join(missing[:10]) + (" ..." if len(missing) > 10 else "") + ".")
    working.obsm[scio.PROTEIN_OBSM_KEY] = proteins[wanted]
