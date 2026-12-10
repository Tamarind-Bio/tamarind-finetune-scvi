# scVI Integration (scVI, scANVI, totalVI), finetuning tool

Train an scVI-tools model on your own single-cell data on Tamarind, watch the loss curves live, compare runs in Experiments,
and map new cells onto the model you trained. Open source; fork it to change the training.

It is a port of Tamarind's built-in **scVI Integration** tool (`scvi`) and of its inference tool **scVI Reference Mapping
(Custom Model)** (`scvi-inference`). There are no pretrained weights: every model trains from scratch on the cells you upload.

## What it trains

You upload a count matrix (raw counts) and, optionally, a batch column and a cell type column. The model follows the inputs:

| Your file | Model |
|---|---|
| has antibody-capture (CITE-seq protein) features | **totalVI** |
| a **Cell Type Column** is given | **scANVI** (scVI pre-training, then 20 classifier epochs on the labels) |
| otherwise | **scVI** (removes batch differences when a **Batch Column** is given) |

The deliverable of a run is `results.h5ad` (every input gene, the integrated embedding `X_<model>`, a UMAP, and for scANVI a
cell type prediction and score for every cell), plus `embeddings.npy`, `cells.csv` (cell_id, UMAP, scANVI labels),
`summary.json`, and, if asked, `differential_expression.csv`. They are written to the run's output folder next to the model.
The registered **model** is the trained scVI-tools model folder (`model.pt` and `tamarind_reference.json`, and for a totalVI
model trained with cell types, the reference latent space and labels). A totalVI run does not label its own cells (totalVI
has no classifier, as in the built-in tool): the cell types are kept so that the predictor can label new cells by their
nearest labelled neighbours.

**Input formats.** `countsFile`: an `.h5ad` file (AnnData, cells x genes), a 10x Genomics `.h5` file
(`filtered_feature_bc_matrix.h5`), or a `.zip` of a 10x MTX folder (`matrix.mtx(.gz)`, `barcodes.tsv(.gz)`,
`features.tsv(.gz)` or `genes.tsv(.gz)`). It must hold **raw integer counts**: in `X`, in the layer named by *Counts Layer*,
in `layers["counts"]`, or in `.raw`. Up to 5 GB, and a file that expands to more than 5 GB when loaded (compressed matrices do) is refused. A batch or cell type column is a column of `obs` (a blank cell type means
"unlabelled": scANVI learns from the labelled cells and predicts all of them). Gene IDs are used as named, or from the `var`
column named by *Gene Name Column*; versioned Ensembl IDs lose their `.N` suffix; genes sharing an ID are summed.

## Settings

Hyperparameters (the submit form's training knobs; same names, defaults and bounds as the built-in tool):

| Setting | Type | Default | Meaning |
|---|---|---|---|
| `autoEpochs` | boolean | true | Pick the number of passes from the number of cells and stop early once the validation ELBO stops improving (patience 45). |
| `epochs` | int, 1 to 1000 | 200 | Training passes. Used only when `autoEpochs` is off. |
| `latentDims` | int, 2 to 100 | 10 | Embedding size. |
| `variableGenes` | int, 500 to 20000 | 3000 | The n most variable genes (seurat_v3 on raw counts, per batch) the model learns from; every gene is kept in the results. |

Inputs (not hyperparameters): `countsFile`, `batchColumn`, `labelColumn`, `geneColumn`, `countsLayer`, and the output options
`denoisedExpression` (also store the model's denoised expression), `compareGroups` with `conditionColumn`, `group1`, `group2`
(batch-aware differential expression between two groups, written to `differential_expression.csv`).

Fixed as in the built-in tool: scArches-ready architecture (layer norm, batch-aware encoders, dropout 0.2, 2 layers), negative
binomial likelihood, the scvi-tools default learning rate (1e-3 for scVI and scANVI, 4e-3 for totalVI; constant), batch size 128, a random 90/10 train/validation split of
the cells, seed 0, 20 classifier epochs for scANVI.

**Do not compare runs across `variableGenes`, or across scVI / scANVI / totalVI.** The ELBO scales with the number of genes and the
three models have different objectives, so a sweep over `variableGenes`, or over files that switch the model (a cell type column,
protein features), ranks by something that is not comparable. Sweep `latentDims`, `epochs`, or `autoEpochs` with the data and the
gene count held fixed.

## What it reports

Live, one point per epoch (step = epoch, 0-based), from the Lightning callback in `train.py`:
`train/elbo`, `val/elbo`, `train/reconstruction_loss`, `val/reconstruction_loss`, `train/kl_local`, `val/kl_local`,
`train/kl_global`, `val/kl_global`, `train/loss`, `val/loss`, `train/kl_weight`, `train/lr`, `epoch`. For scANVI the 20 classifier
epochs continue the step axis under their own names so they do not mix with the scVI series the objective reads:
`train/scanvi/*` and `val/scanvi/*` (`elbo`, `reconstruction_loss`, `kl_*`, `loss`, `classification_loss`, `accuracy`, `f1_score`,
`calibration_error`).

**Objective: `val/elbo`, min.** The model is unsupervised, so the ELBO is the only signal; `val/elbo` is measured on the 10% of
cells the trainer holds out (`tm.log_dataset` records which cells, with an explicit `cell_id` key). There is no supervised
metric and no batch-integration metric. There is no separate test split.

**Checkpoint:** one, at the end of training, holding the complete model folder; it is labelled with the last epoch's numbers
(for scANVI, the scVI pre-training's, as the built-in model card does). The built-in tool also ships the last epoch's model and
reports its last-epoch ELBO, and `results.h5ad` comes from that same model, so this keeps the registered model and the results
file consistent. Final scores are also logged as `final/*`.

## Serving the model

`@tm.predictor` (`ScviMapper`): maps new cells onto a model trained by this tool, as the built-in `scvi-inference` does. It is not
a forward pass: scArches trains the weights of the new cells' batches for `epochs` passes (default 100) before embedding them.

- Inputs: `countsFile` (`.h5ad`, `.h5` or `.zip`, raw counts, genes named as in the training data), `batchColumn`, `geneColumn`,
  `countsLayer`, `epochs` (1 to 1000, default 100).
- Output `predictions.csv`: one row per cell kept: `cell_id`, `umap_1`, `umap_2` (empty when the layout is skipped: 15 cells or
  fewer, over 1M), and `<model>_label` and `<model>_label_score` (`scvi`, `scanvi` or `totalvi`) when the model knows cell types
  (scANVI, or totalVI trained with a cell type column). The same files the built-in tool writes (`results.h5ad` with the
  embedding and labels, `embeddings.npy`, `cells.csv`, `summary.json`) are written to the run's output folder.
- Cells with no counts in the model's genes are dropped (fewer rows than input cells); at least 50% of the model's genes must
  be present in the file (and at least 50 cells must have counts).
- `model.pt` is a pickle that scvi-tools loads with `weights_only=False`, so the predictor first vets it with an inert unpickler
  that can only reach scvi-tools' own types (as the built-in tool does).
- Models trained by this tool only. Public reference mapping (`scvi-reference-mapping`) takes no model and stays a built-in tool.
- The predictor declares no `task`: its rows are cells, not molecules, so they are not ingested as molecule properties.

## Differences from the built-in Tamarind tool

Only changes the platform forces or that tracking needs:

- **Validation every epoch.** `model.train(..., check_val_every_n_epoch=1)` in every phase. scvi-tools evaluates the held-out cells
  only when early stopping is on, so a fixed-epoch run (`autoEpochs` off) had no validation ELBO at all and an empty model card.
  Evaluating updates no weight, but the extra data-loader iterators draw from the random stream, so a fixed-epoch run is **not
  bit-identical** to the built-in's (measured on a 360-cell fixture, 8 epochs: training ELBO 540.16 vs 540.32, embeddings differ
  by up to 0.43). Auto-length runs already validated every epoch.
- **Metrics through `tm.log`** from a Lightning callback instead of `history.json` after training; the registered model comes from
  `tm.checkpoint` (one checkpoint, at the end) instead of the `out/model` folder.
- **Resources** are the built-in's (T4, 24Gi, 4 CPUs); timeout 16 h (the built-in default hard timeout; the platform allows 24).
- **Expanded size capped at 5 GB.** The shared single-cell loader refuses a file that expands past 60 GB, far over this tool's 24Gi pod,
  and the built-in passes no cap of its own, so a compressed matrix that expands to 5 to 60 GB was accepted and could not fit the
  pod once its copies were made. `scvi_run.load_input` (training and the predictor) passes a 5 GB cap, checked from the file's headers before anything is
  read: an HDF5 file's uncompressed dataset bytes, or 24 bytes per entry declared by a zipped MTX. Measured on scVI (CPU, 1 epoch,
  synthetic counts of about 2,000 nonzeros a cell): the peak of array allocations over a whole run is 4.0 x the expanded size, so
  5 GB is about 20 GB of the 24 GB pod and 6 GB would fill it. The totalVI and scANVI paths and a GPU run were not measured. A file under the
  cap behaves exactly as before. Two sizes the headers do not show are read before loading: the real length of variable-length
  HDF5 values (cell ids and other text; charged 64 bytes plus their length, where the shared check charges a flat 64), and the three
  members of a zipped MTX folder, decompressed and counted without writing (the shared check reads only the matrix's declared entries
  and lets the members expand to 60 GB). The zipped members share the 5 GB as text plus 64 bytes for each barcode and feature row (a
  parsed row measured 63 bytes held and about 100 at the peak for short ids, against 7 to 21 bytes of text), so a matrix declaring
  close to 5 GB / 24 bytes entries, or tens of millions of cells, can fail that count. Antibody-capture (protein) features are turned into a dense cells x proteins table by the shared
  loader; a protein block that is sparse on disk costs as much as a full one, so the loader's call is refused first when
  cells x protein features x 12 bytes (the measured peak: 8 bytes a pair for 4-byte counts, 12 for 8-byte) passes the same 5 GB.
  A realistic dense CITE-seq block peaked at 2.1 to 2.4 x its stored bytes, which the cap already counts, so this only binds
  on files with an unusually large number of protein features. Not looked into: strings inside HDF5 compound types, files
  crafted to share one string between many elements, and the transient parse peak (about 100 bytes a row) and the AnnData copies of
  the cell index, which are not charged on top of the 64 bytes a row (tens of millions of cells in one zipped MTX can still be tight).
- **Left out:** the job-page viewer store (`results.zarr.zip`) and `history.json`, which are keyed to built-in job types and the
  old curve reader; the input checks that the built-in does in its staging step
  (extension, 5 GB, settings ranges) run in the script instead.
- **totalVI with a cell type column** writes no label columns for the training cells, exactly as the built-in tool does (its form text for
  the cell type column says it predicts a type for every cell, which holds for scANVI only); this tool's text says so.
- **Predictor:** the model's inputs `countsFile`, `batchColumn`, `geneColumn`, `countsLayer`, `epochs` keep the built-in form's names.
  The built-in output files are not declared as typed outputs (the platform has no output type for `.h5ad` or `.npy`).

## Upstream and licences

Upstream code: [scvi-tools](https://github.com/scverse/scvi-tools) 1.4.2 (BSD-3-Clause), scanpy 1.11.5 and anndata 0.12.19
(BSD-3-Clause), installed from PyPI at the versions the built-in image uses. `scvi_run.py` and `singlecell_io.py` are
vendored from Tamarind's `tamarind-utils` at commit `902329d6f` (the file headers name the source and list the edits).
Weights: none. The Tamarind SDK (`tamarind-cli`, Apache-2.0) is installed from a pinned commit tarball.

## Develop locally (CPU, no Docker)

```bash
# contract and settings tests only (what CI runs)
uv run --python 3.12 --with pytest --with numpy --with pandas --with scipy --with anndata --with h5py \
  --with https://github.com/Tamarind-Bio/tamarind-cli/archive/554fe2fa18afdbae9002a812851482837d033a8c.tar.gz \
  pytest tests -q
# the real training and predictor paths too (about 3 minutes): add the image's pins
uv run --python 3.12 --with pytest --with scvi-tools==1.4.2 --with scanpy==1.11.5 --with anndata==0.12.19 \
  --with scikit-misc==0.5.3 --with torch==2.15.0 --with "pandas<3" --with scipy==1.17.1 --with pynndescent==0.6.0 \
  --with umap-learn==0.5.12 --with scikit-learn==1.9.1 --with h5py \
  --with https://github.com/Tamarind-Bio/tamarind-cli/archive/554fe2fa18afdbae9002a812851482837d033a8c.tar.gz \
  pytest tests -q
python dev/check_conformance.py tamarind_run --objective val/elbo:min --require-file tamarind_sidecar.json \
  --require-file model.pt --require-file tamarind_reference.json --source train.py
```

`tests/` build their fixtures in code (`dev/make_example_inputs.py` writes two tiny synthetic matrices if you want files to try;
nothing is committed). `tm_track.py` and `dev/check_conformance.py` are shared across the Tamarind finetuning repos and identical in each.
