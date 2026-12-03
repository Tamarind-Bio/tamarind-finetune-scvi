"""CPU smoke: the REAL training path (scVI, scANVI, totalVI) on a tiny synthetic fixture, then the predictor on what it
wrote, then the conformance checker. Nothing is stubbed: scvi-tools trains for a few epochs on 360 synthetic cells.

The fixtures are generated in code (dev/make_example_inputs.py); no data file is committed. Tests that need scvi-tools are
skipped when it is not installed (CI installs only the SDK and numpy/pandas/scipy/anndata, so it runs the contract tests;
the training and predictor tests run wherever `pip install scvi-tools==1.4.2` was done, which is the image's pin).
"""

import contextlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("scipy")
pytest.importorskip("anndata")
pytest.importorskip("tamarind")

import scvi_run  # noqa: E402
import train  # noqa: E402

needs_scvi = pytest.mark.skipif(importlib.util.find_spec("scvi") is None, reason="scvi-tools is not installed")


def _make_fixture(with_proteins: bool, path: Path) -> Path:
    spec = importlib.util.spec_from_file_location("make_example_inputs", ROOT / "dev" / "make_example_inputs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.make(with_proteins).write_h5ad(path, compression="gzip")
    return path


# ---------------------------------------------------------------------------------------------- contract (runs in CI)


def test_decorated_block_is_what_the_platform_will_read():
    from tamarind.finetune.decorators import registered

    block = registered("training_run")["block"]
    assert block["objective"] == {"metric": "val/elbo", "mode": "min"}
    assert block["timeoutHours"] == 16
    assert set(block["hyperparameters"]) == {"autoEpochs", "epochs", "latentDims", "variableGenes"}
    defaults = {name: spec["default"] for name, spec in block["hyperparameters"].items()}
    assert defaults == {"autoEpochs": True, "epochs": 200, "latentDims": 10, "variableGenes": 3000}
    bounds = {name: (spec["min"], spec["max"]) for name, spec in block["hyperparameters"].items() if "min" in spec}
    assert bounds == {"epochs": (1, 1000), "latentDims": (2, 100), "variableGenes": (500, 20000)}
    assert len(block["plots"]) <= 12
    predictor = registered("predictor")["block"]
    names = {entry["name"] for entry in predictor["inputs"]}
    assert names == {"countsFile", "batchColumn", "geneColumn", "countsLayer", "epochs"}
    assert next(e for e in predictor["inputs"] if e["name"] == "countsFile")["extension"] == ["h5ad", "h5", "zip"]
    assert [c["name"] for c in predictor["producedOutputs"][0]["columns"]] == ["cell_id", "umap_1", "umap_2"]
    config = json.loads((ROOT / "config.json").read_text())
    taken = {entry["name"] for entry in config["inputs"]}
    assert not taken & set(block["hyperparameters"])  # a name is a hyperparameter or an input, not both
    assert not taken & {"model", "modelId", "baseModel", "trainingJob", "task"}  # reserved when a predictor exists


@pytest.mark.parametrize(
    ("raw", "suffix", "expected"),
    [
        ("elbo_train", "", "train/elbo"),
        ("elbo_validation", "", "val/elbo"),
        ("reconstruction_loss_validation", "", "val/reconstruction_loss"),
        ("train_loss", "", "train/loss"),
        ("validation_loss", "", "val/loss"),
        ("kl_weight", "", "train/kl_weight"),
        ("train_accuracy", "scanvi/", "train/scanvi/accuracy"),
        ("validation_f1_score", "scanvi/", "val/scanvi/f1_score"),
        ("elbo_validation", "scanvi/", "val/scanvi/elbo"),
        ("lr-Adam", "", None),
    ],
)
def test_scvi_tools_metric_names_map_into_the_platforms_namespaces(raw, suffix, expected):
    assert train._renamed(raw, suffix) == expected


def test_settings_follow_the_built_in_forms_defaults_and_bounds():
    base = scvi_run.integrate_settings({})
    assert base == {"max_epochs": None, "latent_dims": 10, "variable_genes": 3000, "denoised": False}
    assert scvi_run.integrate_settings({"autoEpochs": "false"})["max_epochs"] == 200
    assert scvi_run.integrate_settings({"autoEpochs": False, "epochs": 7})["max_epochs"] == 7
    assert scvi_run.mapping_settings({}) == {"max_epochs": 100}
    compare = scvi_run.integrate_settings({"compareGroups": "True", "conditionColumn": "ct", "group1": "a", "group2": ""})
    assert compare["compare"] == {"column": "ct", "group1": "a", "group2": None}
    for bad in ({"latentDims": 1}, {"latentDims": 101}, {"variableGenes": 499}, {"autoEpochs": False, "epochs": 1001},
                {"compareGroups": True}, {"compareGroups": True, "conditionColumn": "c", "group1": "g", "group2": "g"},
                {"denoisedExpression": "maybe"}):
        with pytest.raises(scvi_run.InputError):
            scvi_run.integrate_settings(bad)


@contextlib.contextmanager
def _within(seconds):
    """Fail instead of hanging: a loop that never advances would otherwise sit until the CI job times out."""
    if not hasattr(signal, "SIGALRM"):
        pytest.skip("needs SIGALRM")

    def expired(signum, frame):
        raise TimeoutError(f"still running after {seconds} s")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


@pytest.mark.parametrize(
    ("names", "reference", "expected"),
    [
        (None, ["reference"], ["query", "query"]),  # no batch column, the common case
        (["a", "b"], ["reference"], ["query: a", "query: b"]),
        (None, ["query"], ["_query", "_query"]),  # a reference trained with a batch named "query": the prefix must grow
        (None, ["query", "_query"], ["__query", "__query"]),
        (["a", "b"], ["query: b"], ["_query: a", "_query: b"]),  # one collision lengthens the prefix of every label
        (["a", "a"], ["query: a", "_query: a"], ["__query: a", "__query: a"]),
    ],
)
def test_query_batches_never_equal_a_reference_batch(names, reference, expected):
    with _within(10):
        out = scvi_run._query_batches(names, 2, reference)
    assert list(out) == expected
    assert not set(out) & set(reference)  # load_query_data trains weights only for batches the reference lacks


def test_build_job_refuses_what_the_built_in_staging_refuses(tmp_path):
    good = _make_fixture(False, tmp_path / "x.h5ad")
    with pytest.raises(scvi_run.InputError, match="Upload a count matrix"):
        scvi_run.build_job("", {}, {})
    with pytest.raises(scvi_run.InputError, match="Unsupported file type"):
        scvi_run.build_job(str(tmp_path / "x.csv"), {}, {})
    with pytest.raises(scvi_run.InputError, match="must be different"):
        scvi_run.build_job(str(good), {"batchColumn": "a", "labelColumn": "a"}, {})
    job = scvi_run.build_job(str(good), {"batchColumn": "sample"}, {"max_epochs": 3})
    assert job["input_format"] == "h5ad" and job["batch_column"] == "sample" and job["label_column"] is None


def _hdf5_of_logical_size(path: Path, nbytes: int) -> Path:
    """An .h5ad-named HDF5 file whose one dataset expands to nbytes but holds nothing: an unallocated chunked dataset costs a
    few KB on disk, which is how a highly compressible upload looks to the size check (it reads shapes only)."""
    import h5py

    with h5py.File(path, "w") as fh:
        fh.create_dataset("X/data", shape=(nbytes // 4,), dtype="float32", chunks=(1 << 20,), compression="gzip")
    return path


def _zipped_mtx_declaring(path: Path, entries: int) -> Path:
    """A zip whose matrix.mtx holds only its header, which declares `entries` nonzeros: the size check reads the header."""
    import zipfile

    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("matrix.mtx", f"%%MatrixMarket matrix coordinate integer general\n100 100 {entries}\n")
    return path


@pytest.mark.parametrize("keep_protein", [False, True])
@pytest.mark.parametrize(
    ("make", "size_in_cap_multiples"),
    [
        (_hdf5_of_logical_size, 1.5),  # 9 GiB: under the shared 60 GiB guard, over what a 24 GiB pod can hold
        (_hdf5_of_logical_size, 9.0),  # 54 GiB: just under the shared guard
        (lambda path, nbytes: _zipped_mtx_declaring(path, nbytes // 24), 1.5),  # entries x 24 bytes, as mmread holds them
    ],
    ids=["hdf5-1.5x", "hdf5-9x", "mtx-1.5x"],
)
def test_loading_refuses_inputs_that_would_not_fit_the_pod(tmp_path, make, size_in_cap_multiples, keep_protein):
    """The shared guards allow 60 GiB of expanded input; this tool's pod has 24 GiB, so the tool passes its own cap to every
    load (scvi_run.load_input: integrate and map_query both go through it)."""
    nbytes = int(size_in_cap_multiples * scvi_run.MAX_LOGICAL_BYTES)
    assert nbytes < scvi_run.scio.HDF5_MAX_LOGICAL_BYTES  # the shared guard alone would have accepted it
    path = make(tmp_path / ("big.h5ad" if make is _hdf5_of_logical_size else "big.zip"), nbytes)
    job = scvi_run.build_job(str(path), {}, {})
    with pytest.raises(scvi_run.InputError, match="limit"):
        scvi_run.load_input(job, keep_protein=keep_protein)


def _hdf5_with_long_strings(path: Path, count: int, each: int) -> Path:
    """`count` variable-length strings of `each` bytes: the flat 64 bytes an element is charged undercounts them, and the
    payload is stored uncompressed in the file's heap, so the file is as large as the payload."""
    import h5py
    import numpy as np

    with h5py.File(path, "w") as fh:
        fh.create_dataset("obs/_index", data=np.array(["a" * each] * count, dtype=object), dtype=h5py.string_dtype())
    return path


def _zip_of(path: Path, members: dict) -> Path:
    """A zip of the named members: bytes are stored as given and gzipped when the name ends in .gz."""
    import gzip
    import zipfile

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, gzip.compress(data) if name.endswith(".gz") else data)
    return path


_MTX_HEAD = b"%%MatrixMarket matrix coordinate integer general\n3 3 3\n1 1 1\n2 2 1\n3 3 1\n"
_SMALL_CAP = 8 * 1024**2
_BARCODES_OVER_CAP = b"AAACCTGAGAAACCAT-1\n" * (_SMALL_CAP // 19 + 1)  # expands past the cap, compresses to a few KB


@pytest.mark.parametrize(
    ("name", "build"),
    [
        ("vlen-strings", lambda tmp: _hdf5_with_long_strings(tmp / "long.h5ad", 10, 1024**2)),  # 10 MiB of payload, 640 B flat
        ("zip-gz-barcodes", lambda tmp: _zip_of(tmp / "bomb.zip", {"matrix.mtx": _MTX_HEAD, "barcodes.tsv.gz": _BARCODES_OVER_CAP,
                                                                   "features.tsv": b"g1\ng2\ng3\n"})),
        # 150,000 short barcodes: 3 bytes a row of text, but a Python string each once parsed (150,000 x 64 B > 8 MiB)
        ("zip-many-short-rows", lambda tmp: _zip_of(tmp / "rows.zip", {"matrix.mtx": _MTX_HEAD, "barcodes.tsv": b"c1\n" * 150_000,
                                                                       "features.tsv": b"g1\ng2\ng3\n"})),
        ("zip-plain-features", lambda tmp: _zip_of(tmp / "bomb.zip", {"matrix.mtx": _MTX_HEAD, "barcodes.tsv": b"c1\nc2\nc3\n",
                                                                      "features.tsv": _BARCODES_OVER_CAP})),
    ],
)
def test_loading_counts_what_variable_length_values_and_zip_members_expand_to(tmp_path, monkeypatch, name, build):
    """The header checks cannot see these: a long-string HDF5 file charges 64 bytes an element, and a zip's header check reads
    only matrix.mtx's declared entries. Both are read for their real size before anything loads (cap shrunk to 8 MiB)."""
    monkeypatch.setattr(scvi_run, "MAX_LOGICAL_BYTES", _SMALL_CAP)
    path = build(tmp_path)
    job = scvi_run.build_job(str(path), {}, {})
    scvi_run.scio.check_input_limits(job, max_bytes=_SMALL_CAP)  # the shared header checks accept it: that is the gap
    with pytest.raises(scvi_run.InputError, match="limit"):
        scvi_run.load_input(job, keep_protein=False)


def _cite_file(path: Path, cells: int, proteins: int) -> Path:
    """A sparse CITE-seq matrix: 3 genes and `proteins` antibody-capture features, one nonzero count a cell, so the stored
    bytes are tiny while the dense cells x proteins table the loader builds is not."""
    import anndata
    import scipy.sparse as sp

    rows = np.arange(cells)
    matrix = sp.csr_matrix((np.ones(cells, dtype=np.float32), (rows, rows % (3 + proteins))), shape=(cells, 3 + proteins))
    var = pd.DataFrame({"feature_types": ["Gene Expression"] * 3 + ["Antibody Capture"] * proteins},
                       index=[f"g{i}" for i in range(3)] + [f"CD{i}_protein" for i in range(proteins)])
    anndata.AnnData(X=matrix, obs=pd.DataFrame(index=[f"c{i}" for i in range(cells)]), var=var).write_h5ad(path, compression="gzip")
    return path


def test_loading_refuses_a_dense_protein_table_the_stored_bytes_do_not_show(tmp_path, monkeypatch):
    """1,000 cells x 1,000 protein features is a few KB on disk and 1M pairs as the dense float32 table singlecell_io builds
    (12 bytes a pair at the measured peak): over an 8 MiB cap it is refused before the table exists."""
    monkeypatch.setattr(scvi_run, "MAX_LOGICAL_BYTES", _SMALL_CAP)
    big = _cite_file(tmp_path / "wide.h5ad", 1000, 1000)
    job = scvi_run.build_job(str(big), {}, {})
    scvi_run.scio.check_input_limits(job, max_bytes=_SMALL_CAP)  # every stored-size check accepts it: that is the gap
    with pytest.raises(scvi_run.InputError, match="antibody-capture.*limit"):
        scvi_run.load_input(job, keep_protein=True)
    ok = _cite_file(tmp_path / "narrow.h5ad", 1000, 50)  # 50k pairs: well under the cap, loads
    _original, working = scvi_run.load_input(scvi_run.build_job(str(ok), {}, {}), keep_protein=True)
    assert working.obsm[scvi_run.scio.PROTEIN_OBSM_KEY].shape == (1000, 50)


def test_small_variable_length_values_and_zip_members_are_not_refused(tmp_path):
    scvi_run.check_vlen_payloads(str(_hdf5_with_long_strings(tmp_path / "ok.h5ad", 3, 1000)), _SMALL_CAP)
    ok = _zip_of(tmp_path / "ok.zip", {"matrix.mtx.gz": _MTX_HEAD, "barcodes.tsv": b"c1\nc2\nc3\n", "features.tsv.gz": b"g1\ng2\ng3\n"})
    scvi_run.check_zip_expansion(str(ok), _SMALL_CAP)
    original, working = scvi_run.load_input(scvi_run.build_job(str(ok), {}, {}), keep_protein=False)
    assert original.shape == (3, 3)


def test_a_normal_input_loads_through_the_capped_path(tmp_path):
    good = _make_fixture(False, tmp_path / "x.h5ad")
    original, working = scvi_run.load_input(scvi_run.build_job(str(good), {}, {}), keep_protein=False)
    assert original.n_obs == working.n_obs == 360


def test_every_load_goes_through_the_one_capped_helper():
    """integrate and map_query must not call singlecell_io.load_job_input directly: that would skip the pod's cap."""
    import ast

    tree = ast.parse((ROOT / "scvi_run.py").read_text())
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef) or fn.name == "load_input":
            continue
        for call in ast.walk(fn):
            if isinstance(call, ast.Call) and getattr(call.func, "attr", getattr(call.func, "id", "")) == "load_job_input":
                pytest.fail(f"{fn.name} calls load_job_input directly; use load_input")
    assert any(isinstance(n, ast.FunctionDef) and n.name == "load_input" for n in tree.body)


def test_predictor_files_land_beside_predictions_csv(tmp_path, monkeypatch):
    monkeypatch.setenv("TAMARIND_PREDICTIONS_FILE", str(tmp_path / "out" / "predictions.csv"))
    assert train._prediction_dir() == tmp_path / "out"
    monkeypatch.delenv("TAMARIND_PREDICTIONS_FILE")
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(tmp_path / "run"))
    assert train._prediction_dir() == tmp_path / "run"


def test_predictor_returns_ids_and_class_names_as_the_strings_that_were_written(tmp_path, monkeypatch):
    """review round 7: cells.csv was read with default NA parsing, so a class called NA or null came back as None, "01" came back
    as 1, and a score or coordinate must still be a number (a blank coordinate is None)."""
    run_dir = tmp_path / "predict"
    run_dir.mkdir()
    (run_dir / "cells.csv").write_text(
        "cell_id,umap_1,umap_2,scvi_label,scvi_label_score\n"
        "NA,0.5,1.5,NA,1.0\n"
        "007,,,01,0.75\n"
        "null,2.5,3.5,null,0.5\n"
    )
    monkeypatch.delenv("TAMARIND_PREDICTIONS_FILE", raising=False)
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(run_dir))
    monkeypatch.setattr(scvi_run, "mapping_settings", lambda values: {})
    monkeypatch.setattr(scvi_run, "build_job", lambda *args, **kwargs: object())
    monkeypatch.setattr(scvi_run, "map_query", lambda *args, **kwargs: None)
    mapper = train.ScviMapper.__new__(train.ScviMapper)
    mapper.weights = tmp_path
    rows = mapper.predict({"countsFile": str(tmp_path / "query.h5ad")})
    assert [r["cell_id"] for r in rows] == ["NA", "007", "null"]
    assert [r["scvi_label"] for r in rows] == ["NA", "01", "null"]
    assert [r["scvi_label_score"] for r in rows] == [1.0, 0.75, 0.5]
    assert [r["umap_1"] for r in rows] == [0.5, None, 2.5]


def test_the_totalvi_reference_labels_keep_na_like_class_names(tmp_path):
    """review round 7: a reference cell type called NA or null reached the nearest-neighbour vote as a missing value."""
    pd.DataFrame({"label": ["NA", "null", "NA", "None"]}).to_csv(tmp_path / scvi_run.REFERENCE_LABELS, index=False)
    labels = scvi_run._reference_labels(str(tmp_path))
    assert list(labels) == ["NA", "null", "NA", "None"]
    latent = np.array([[0.0, 0.0], [1.0, 1.0], [0.1, 0.1], [5.0, 5.0]], dtype=np.float32)
    voted, scores = scvi_run._knn_labels(latent, labels, np.array([[0.05, 0.05]], dtype=np.float32), k=3)
    assert list(voted) == ["NA"] and scores[0] == pytest.approx(2 / 3)


def test_input_errors_reach_the_job_log(tmp_path, monkeypatch):
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("TAMARIND_HYPERPARAMETERS", "")
    monkeypatch.setenv("countsFile", str(tmp_path / "missing.h5ad"))
    with pytest.raises(SystemExit) as exit_info:
        train.main()
    assert exit_info.value.code == 2


# ---------------------------------------------------------------------------------------------- real path (needs scvi-tools)


def _env(run_dir: Path, **values) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in {"epochs", "autoEpochs", "latentDims", "variableGenes"}}
    env.update({"TAMARIND_RUN_DIR": str(run_dir), "TAMARIND_HYPERPARAMETERS": ""})
    env.update({k: str(v) for k, v in values.items()})
    return env


def registered_dir(run_dir: Path, mode: str = "min", metric: str = "val/elbo") -> Path:
    """The directory the worker registers: the best recorded checkpoint by the objective that still holds a file."""
    records = [json.loads(line) for line in (run_dir / "checkpoints.jsonl").read_text().splitlines() if line.strip()]
    live = [r for r in records if Path(r["path"]).is_dir() and any(p.is_file() for p in Path(r["path"]).rglob("*"))]
    scored = [r for r in live if metric in r.get("metrics", {})]
    pick = min if mode == "min" else max
    return Path(pick(scored, key=lambda r: r["metrics"][metric])["path"])


def run_training(tmp_path, name, counts, **values):
    run_dir = tmp_path / name
    env = _env(run_dir, countsFile=counts, autoEpochs="false", epochs=5, latentDims=5, **values)
    done = subprocess.run([sys.executable, "train.py"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
    return run_dir


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    pytest.importorskip("scvi")
    tmp = tmp_path_factory.mktemp("scvi")
    rna = _make_fixture(False, tmp / "rna.h5ad")
    cite = _make_fixture(True, tmp / "cite.h5ad")
    return {
        "counts": {"rna": rna, "cite": cite},
        "scVI": run_training(tmp, "scvi", rna, batchColumn="sample"),
        "scANVI": run_training(tmp, "scanvi", rna, batchColumn="sample", labelColumn="cell_type"),
        "totalVI": run_training(tmp, "totalvi", cite, batchColumn="sample", labelColumn="cell_type"),
    }


def _conformance(run_dir: Path, *extra: str):
    return subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run_dir), "--objective", "val/elbo:min",
         "--require-file", "tamarind_sidecar.json", "--require-file", "model.pt",
         "--require-file", "tamarind_reference.json", "--source", "train.py", *extra],
        capture_output=True, text=True, cwd=ROOT,
    )


@needs_scvi
@pytest.mark.parametrize("kind", ["scVI", "scANVI", "totalVI"])
def test_training_reports_what_the_platform_reads(trained, kind):
    run_dir = trained[kind]
    checked = _conformance(run_dir)
    assert checked.returncode == 0, checked.stdout + checked.stderr
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    curve = [r for r in rows if "step" in r]
    primary = [r for r in curve if "epoch" in r and "val/elbo" in r]  # log_final repeats the last point without `epoch`
    assert len(primary) == 5  # one point per epoch, validation included although the epochs are fixed
    assert [r["step"] for r in primary] == [0, 1, 2, 3, 4]
    assert all(r["epoch"] == r["step"] + 1 for r in primary)
    if kind == "scANVI":
        second = [r for r in curve if "epoch" in r and "val/scanvi/elbo" in r]
        assert [r["step"] for r in second] == list(range(5, 25))  # 20 classifier epochs continue the step axis
        assert any("val/scanvi/accuracy" in r for r in second)
    # the registered model: one checkpoint, labelled with the last scVI/totalVI epoch's numbers, holding the whole bundle
    chosen = registered_dir(run_dir)
    assert {p.name for p in chosen.iterdir()} >= {"model.pt", "tamarind_reference.json", "tamarind_sidecar.json"}
    record = json.loads((run_dir / "checkpoints.jsonl").read_text().splitlines()[-1])
    assert record["step"] == 4 and record["metrics"]["val/elbo"] == primary[-1]["val/elbo"]
    info = json.loads((chosen / "tamarind_reference.json").read_text())
    assert info["model_type"] == kind
    assert (chosen / "reference_latent.npy").exists() == (kind == "totalVI")
    datasets = [json.loads(line) for line in (run_dir / "datasets.jsonl").read_text().splitlines()]
    assert {d["role"]: d["rows"] for d in datasets} == {"train": 324, "validation": 36}
    for name in ("results.h5ad", "embeddings.npy", "cells.csv", "summary.json"):
        assert (run_dir / name).exists()
    # Only scANVI has a classifier: a totalVI run keeps its cell types for the predictor and labels no training cell (README).
    labelled = [c for c in pd.read_csv(run_dir / "cells.csv").columns if c.endswith("_label")]
    assert labelled == (["scanvi_label"] if kind == "scANVI" else [])


@needs_scvi
def test_logged_curves_are_the_trainers_own_epoch_values(tmp_path):
    """The callback reads trainer.callback_metrics at on_train_epoch_end: check it is this epoch's value, not the last one's."""
    run_dir = tmp_path / "run"
    seen = {}

    class Capturing(train.TrackingHooks):
        def trained(self, phase, model, working):
            seen["history"] = {k: [float(v) for v in model.history[k].iloc[:, 0]] for k in ("elbo_train", "elbo_validation")}
            super().trained(phase, model, working)

    os.environ.update({"TAMARIND_RUN_DIR": str(run_dir), "TAMARIND_HYPERPARAMETERS": ""})
    try:
        counts = _make_fixture(False, tmp_path / "rna.h5ad")
        settings = scvi_run.integrate_settings({"autoEpochs": False, "epochs": 6, "latentDims": 4})
        job = scvi_run.build_job(str(counts), {"batchColumn": "sample"}, settings)
        scvi_run.integrate(job, str(run_dir), hooks=Capturing({}, settings))
    finally:
        os.environ.pop("TAMARIND_RUN_DIR"), os.environ.pop("TAMARIND_HYPERPARAMETERS")
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    curve = [r for r in rows if "step" in r and "epoch" in r and "val/elbo" in r][:6]
    np.testing.assert_allclose([r["train/elbo"] for r in curve], seen["history"]["elbo_train"], rtol=1e-5)
    np.testing.assert_allclose([r["val/elbo"] for r in curve], seen["history"]["elbo_validation"], rtol=1e-5)


@needs_scvi
@pytest.mark.parametrize(("kind", "counts", "labels"), [("scVI", "rna", False), ("scANVI", "rna", True), ("totalVI", "cite", True)])
def test_predictor_maps_new_cells_from_a_read_only_weights_directory(trained, tmp_path, kind, counts, labels):
    weights = tmp_path / "weights"
    shutil.copytree(registered_dir(trained[kind]), weights)
    for path in [weights, *weights.rglob("*")]:
        path.chmod(0o555 if path.is_dir() else 0o444)  # load_query_data must only read
    run_dir = tmp_path / "predict"
    out = tmp_path / "predictions.csv"
    done = subprocess.run(
        [sys.executable, "-m", "tamarind.finetune", "predict", "--predictor", "train.py:ScviMapper", "--weights", str(weights),
         "--input", f"countsFile={trained['counts'][counts]}", "--input", "epochs=3", "--out", str(out)],
        cwd=ROOT, env=_env(run_dir), capture_output=True, text=True,
    )
    for path in [weights, *weights.rglob("*")]:
        path.chmod(0o755 if path.is_dir() else 0o644)
    assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-3000:]
    frame = pd.read_csv(out)
    key = kind.lower()
    expected = ["cell_id", "umap_1", "umap_2"] + ([f"{key}_label", f"{key}_label_score"] if labels else [])
    assert list(frame.columns) == expected and len(frame) == 360
    assert frame["umap_1"].notna().all()
    if labels:
        assert frame[f"{key}_label"].isin({"type_1", "type_2", "type_3"}).all()
        assert frame[f"{key}_label_score"].between(0, 1).all()
    for name in ("results.h5ad", "embeddings.npy", "summary.json", "cells.csv"):
        assert (run_dir / name).exists()
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["model_type"] == kind and summary["epochs_trained"] == 3  # the query batches trained for `epochs`
    checked = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(trained[kind]), "--objective", "val/elbo:min", "--predictions", str(out),
         "--columns", "cell_id,umap_1,umap_2"],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert checked.returncode == 0, checked.stdout + checked.stderr


@needs_scvi
def test_a_model_file_that_names_code_is_refused_before_it_is_loaded(trained, tmp_path):
    import pickle
    import zipfile

    weights = tmp_path / "weights"
    shutil.copytree(registered_dir(trained["scVI"]), weights)

    class Evil:
        def __reduce__(self):
            return (os.system, ("echo should-never-run",))

    with zipfile.ZipFile(weights / "model.pt", "w") as archive:
        archive.writestr("archive/data.pkl", pickle.dumps(Evil()))
    predictor = train.ScviMapper()
    with pytest.raises(scvi_run.InputError, match="system"):
        predictor.load(weights)
