"""scVI Integration (scVI, scANVI or totalVI), trained from scratch on your cells, with live metrics and a predictor.

Port of the built-in `scvi` tool (tamarind-utils @ 902329d6f: run_scripts/run_scvi.py, get_inputs.py _scvi_settings), reporting
through tm_track. The training itself lives in scvi_run.py (vendored, same algorithm and defaults); this file holds the
decorators, the reporting hooks and the predictor.

The deliverable of an integration run is results.h5ad (every input gene, the integrated embedding, a UMAP, and for scANVI
cell type predictions), written to the run folder next to the model. The registered model is the
trained scVI-tools model: scvi_run.map_query() (the predictor) maps new cells onto it.
"""

import importlib
import os
import sys
from pathlib import Path

import pandas as pd
import tamarind as tm

import scvi_run
import tm_track

# Inputs that are not hyperparameters: data files and column names (plus the output options).
TEXT_INPUTS = ("geneColumn", "countsLayer", "labelColumn", "batchColumn", "conditionColumn", "group1", "group2")
OPTION_INPUTS = ("denoisedExpression", "compareGroups")


@tm.training_run(
    gpu="T4",            # the built-in tool's resources (resource-configs.prod.yaml: scvi, T4 / 24Gi / cpu 4)
    memory="24Gi",
    cpu=4,
    timeout_hours=16,    # the built-in default hard timeout (16 h); the platform allows at most 24
    hyperparameters={
        # Same names, defaults and bounds as the built-in form (job_settings.js `scvi`, get_inputs._scvi_settings).
        "autoEpochs": tm.Bool(
            True,
            display_name="Choose Training Length Automatically",
            description="Set the number of training passes from the number of cells, and stop once the model stops improving.",
        ),
        "epochs": tm.Int(
            200, 1, 1000,
            display_name="Training Passes",
            description="How many times training goes through all the cells. Used only when the training length is not automatic.",
            conditionals=[{"otherSettingName": "autoEpochs", "checkType": "equals", "otherSettingValue": False}],
        ),
        "latentDims": tm.Int(
            10, 2, 100,
            display_name="Embedding Size",
            description="How many numbers describe each cell in the learned map. 10 to 30 suits most datasets.",
        ),
        "variableGenes": tm.Int(
            3000, 500, 20000,
            display_name="Number of Genes",
            description="How many of the most variable genes the model learns from. Every gene is kept in the results.",
        ),
    },
    # The ELBO is the only objective scVI-tools has (the model is unsupervised), it is measured per epoch on the 10% of
    # cells the trainer holds out, and it is NOT comparable across Number of Genes, nor across scVI / scANVI / totalVI.
    objective=("val/elbo", "min"),
    artifact="model",
    plots=[
        {"type": "curve", "metric": "val/elbo"},
        {"type": "curve", "metric": "train/elbo"},
        {"type": "curve", "metric": "val/reconstruction_loss"},
        {"type": "curve", "metric": "train/reconstruction_loss"},
        {"type": "curve", "metric": "val/kl_local"},
        {"type": "curve", "metric": "train/kl_local"},
        {"type": "distribution", "metric": "val/elbo"},
        {"type": "scatter", "metric": "val/elbo", "x": "latentDims"},
    ],
)
def main():
    hp = tm.hyperparameters()
    values = {**{name: _input_value(name) for name in TEXT_INPUTS + OPTION_INPUTS}, **hp}
    counts = _input_path("countsFile")
    run_dir = Path(tm.run_dir())
    try:
        settings = scvi_run.integrate_settings(values)
        job = scvi_run.build_job(counts, values, settings)
        summary = scvi_run.integrate(job, str(run_dir), tool="scvi", hooks=TrackingHooks(hp, settings))
        # There are no pretrained weights (Dockerfile): every model trains from scratch, so what is recorded is the
        # architecture, which the inputs decide (scVI, scANVI or totalVI) and only the run itself resolves.
        tm.base_model(f"scvi-tools-{summary['model_type']}")
    except scvi_run.InputError as exc:
        # The built-in tool prints this with an exit-2 marker so the customer sees the message; a custom tool's
        # job log carries stderr.
        print(f"[scvi] input error: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2) from exc


# --------------------------------------------------------------------------------------------- reporting


def _renamed(raw: str, namespace_suffix: str = "") -> str | None:
    """scVI-tools' logged name -> tm_track name, or None to skip it.

    `<x>_train` and `train_<x>` -> train/<x>; `<x>_validation` and `validation_<x>` -> val/<x> (so `train_loss` is
    train/loss and `validation_accuracy` is val/accuracy). A name with neither is a training-side value (kl_weight).
    namespace_suffix prefixes the metric for the second phase of scANVI so its series do not share a name with the
    scVI pre-training series that the objective reads (val/scanvi/elbo, not val/elbo).
    """
    if raw.startswith("lr-"):
        return None  # LearningRateMonitor's copy of train/lr, which the callback logs itself
    for prefix, namespace in (("train_", "train"), ("validation_", "val")):
        if raw.startswith(prefix):
            return f"{namespace}/{namespace_suffix}{raw[len(prefix):]}"
    for suffix, namespace in (("_train", "train"), ("_validation", "val")):
        if raw.endswith(suffix):
            return f"{namespace}/{namespace_suffix}{raw[: -len(suffix)]}"
    return f"train/{namespace_suffix}{raw}"


def _epoch_callback(phase: str, clock: tm_track.StepClock, state: dict):
    """A Lightning callback that logs scVI-tools' per-epoch metrics, one point per epoch.

    scVI-tools aggregates its metrics per epoch (not per step), and trainer.callback_metrics holds the current epoch's
    train and validation values at on_train_epoch_end, which tm_track.lightning_callback (per-batch, global_step) does
    not match. Step = epoch (0-based) on the shared clock, so scANVI's second phase continues the axis.
    """
    pl = importlib.import_module("lightning.pytorch")
    suffix = "scanvi/" if phase == "scANVI" else ""

    class EpochMetrics(pl.Callback):
        def on_train_epoch_end(self, trainer, pl_module):
            try:
                step = clock.step(int(trainer.current_epoch))
                out = {}
                for raw, value in dict(trainer.callback_metrics).items():
                    name = _renamed(str(raw), suffix)
                    if name is not None:
                        out[name] = value
                out[f"train/{suffix}lr"] = trainer.optimizers[0].param_groups[0]["lr"]
                out["epoch"] = step + 1
                tm_track.log(out, step=step)
                state["last"][phase] = (step, tm_track.numeric(out))
            except Exception as exc:  # noqa: BLE001 - reporting must never end a training run
                print(f"[tm_track] epoch metrics not logged: {exc}", file=sys.stderr, flush=True)

    return EpochMetrics()


class TrackingHooks(scvi_run.DefaultHooks):
    """What the platform needs from the run: live curves, the datasets, and one registered model."""

    def __init__(self, hyperparameters, settings):
        super().__init__(str(tm.run_dir()))
        self.hyperparameters = dict(hyperparameters)
        self.settings = settings
        self.clock = tm_track.StepClock()
        self.state = {"last": {}, "primary": None}

    def train_callbacks(self, phase):
        if phase == "scANVI":
            self.clock.next_segment()  # continue the step axis after the scVI pre-training
        if self.state["primary"] is None:
            self.state["primary"] = phase
        return [_epoch_callback(phase, self.clock, self.state)]

    def trained(self, phase, model, working):
        if phase != self.state["primary"]:
            return  # scANVI's own train/validation split is a second one; the objective is the first phase's
        cells = pd.DataFrame({"cell_id": working.obs_names.astype(str)})
        for role, indices in (("train", "train_indices"), ("validation", "validation_indices"),
                              ("test", "test_indices")):
            rows = getattr(model, indices, None)
            if rows is not None and len(rows):
                tm_track.log_dataset_safe(cells.iloc[list(rows)], role=role, name=f"{phase} {role} cells", key="cell_id")

    def register_model(self, write_bundle, metrics):
        # The built-in tool ships the LAST epoch's model and reports its last-epoch ELBO. So does this: one checkpoint,
        # at the end, holding the complete model folder (model.pt, tamarind_reference.json, and for labelled totalVI the
        # reference latent space and labels). It is labelled with the primary phase's last-epoch metrics, which for
        # scANVI are the scVI pre-training's (as in the built-in model card).
        step, last = self.state["last"][self.state["primary"]]
        sidecar = {
            "baseModel": "scvi-tools",
            "hyperparameters": self.hyperparameters,
            "metrics": metrics,
            "note": "model.pt + tamarind_reference.json are what the predictor reads; this file is descriptive.",
        }
        tm_track.save_checkpoint(step, last, write_bundle, sidecar=sidecar)
        tm_track.log_final({k: v for k, v in last.items() if k.startswith(("val/", "train/")) and "lr" not in k}, step)


# --------------------------------------------------------------------------------------------- inputs


def _input_value(name: str, inputs: dict | None = None):
    """A non-file input: inputs.json first (predictor), then the environment variable of the same name."""
    if inputs and inputs.get(name) not in (None, ""):
        return inputs[name]
    return os.environ.get(name) or None


def _input_path(name: str, inputs: dict | None = None) -> str:
    """The staged path of a file input: its environment variable, inputs.json, or /app/inputs/<name>.*."""
    value = (inputs or {}).get(name) or os.environ.get(name)
    if isinstance(value, list):
        value = value[0] if value else None
    if value:
        return str(value)
    for folder in (Path("/app/inputs"), Path("inputs")):
        found = sorted(folder.glob(f"{name}.*")) if folder.is_dir() else []
        if found:
            return str(found[0])
    return ""


# --------------------------------------------------------------------------------------------- predictor


def _prediction_dir() -> Path:
    """Where the predictor's extra files (results.h5ad, embeddings.npy, ...) go: beside predictions.csv, which the platform
    places in /app/out (TAMARIND_PREDICTIONS_FILE); the run folder otherwise (a laptop run)."""
    target = os.environ.get("TAMARIND_PREDICTIONS_FILE")
    path = Path(target).parent if target else Path(tm.run_dir())
    path.mkdir(parents=True, exist_ok=True)
    return path


@tm.predictor(
    gpu="T4",            # same as the built-in scvi-inference tool
    memory="24Gi",
    inputs=[
        {"name": "countsFile", "type": "file", "extension": ["h5ad", "h5", "zip"], "required": True,
         "displayName": "Count Matrix",
         "descr": "Your single-cell data: an .h5ad file, a 10x Genomics .h5 file, or a zipped 10x folder with the matrix, "
                  "barcodes and features files. It must hold raw counts. Up to 5 GB, and a file that expands to more than "
                  "5 GB when loaded (compressed matrices do) is refused. Genes must be named the same way "
                  "as in the data the model was trained on."},
        {"name": "batchColumn", "type": "text", "required": False, "displayName": "Batch Column",
         "descr": "The cell information column that says which sample or batch each cell came from."},
        {"name": "geneColumn", "type": "text", "required": False, "displayName": "Gene Name Column",
         "descr": "Leave blank to use the file's gene names. To use another gene name column instead, for example one "
                  "holding Ensembl IDs, choose it here."},
        {"name": "countsLayer", "type": "text", "required": False, "displayName": "Counts Layer",
         "descr": "The layer that holds raw counts in an .h5ad file. Leave blank to find the raw counts automatically."},
        {"name": "epochs", "type": "number", "default": 100, "lowerBound": 1, "upperBound": 1000, "required": False,
         "displayName": "Training Passes",
         "descr": "How many passes train the new cells' batch weights before they are embedded (the model itself stays fixed)."},
    ],
    # Rows are the cells kept. The cell type columns (<model>_label, <model>_label_score) exist only when the model
    # knows cell types (scANVI, or totalVI trained with a cell type column); they come out as extra columns.
    outputs={"cell_id": "string", "umap_1": "number", "umap_2": "number"},
)
class ScviMapper:
    """Maps new cells onto a model this tool trained (the built-in scvi-inference behaviour)."""

    def load(self, artifact_dir):
        self.weights = Path(artifact_dir)
        # Reads tamarind_reference.json and vets model.pt with an inert unpickler: scvi-tools loads it with
        # weights_only=False, and the file comes from storage its owner can write to.
        self.info = scvi_run._user_reference(str(self.weights))

    def predict(self, inputs):
        inputs = dict(inputs or {})
        values = {name: _input_value(name, inputs) for name in ("geneColumn", "countsLayer", "batchColumn", "epochs")}
        try:
            settings = scvi_run.mapping_settings(values)
            job = scvi_run.build_job(_input_path("countsFile", inputs), values, settings,
                                     columns=("geneColumn", "countsLayer", "batchColumn"))
            out_dir = _prediction_dir()
            scvi_run.map_query(job, str(out_dir), str(self.weights))
        except scvi_run.InputError as exc:
            raise RuntimeError(str(exc)) from exc  # the SDK fails the job with the exception text
        # Ids and class names are read as the strings that were written ("01" stays "01"; a class called "NA" or "null" is not
        # a missing value); only the coordinates and scores are parsed as numbers.
        table = pd.read_csv(out_dir / "cells.csv", dtype=str, keep_default_na=False)
        for column in table.columns:
            if column in ("umap_1", "umap_2") or column.endswith("_label_score"):
                table[column] = pd.to_numeric(table[column], errors="coerce")
            else:
                table[column] = table[column].where(table[column] != "", None)
        for column in ("umap_1", "umap_2"):  # the layout is skipped for 15 cells or fewer, and above 1M
            if column not in table.columns:
                table[column] = None
        # results.h5ad (the cells with every gene, the embedding, the UMAP and the labels), embeddings.npy and summary.json
        # sit next to predictions.csv in the run folder, as the built-in tool writes them.
        return table.astype(object).where(table.notna(), None).to_dict("records")


if __name__ == "__main__":
    main()
