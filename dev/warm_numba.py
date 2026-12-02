"""Build-time check: train scVI for two epochs on random counts and lay out a UMAP, so numba's cache is warm and a broken
install fails the image build instead of the first job. Runs on CPU; no data, no network."""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import anndata  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import scvi  # noqa: E402

import singlecell_io  # noqa: E402

rng = np.random.default_rng(0)
counts = rng.poisson(rng.gamma(2.0, 1.0, size=(1, 120)), size=(300, 120)).astype(np.float32)
adata = anndata.AnnData(
    X=sp.csr_matrix(counts),
    obs=pd.DataFrame({"b": rng.choice(["a", "b"], 300)}, index=[f"c{i}" for i in range(300)]),
    var=pd.DataFrame(index=[f"g{i}" for i in range(120)]),
)
scvi.model.SCVI.setup_anndata(adata, batch_key="b")
model = scvi.model.SCVI(adata, n_latent=5)
model.train(max_epochs=2, accelerator="cpu", check_val_every_n_epoch=1, enable_progress_bar=False)
embedding = model.get_latent_representation()
assert singlecell_io.umap_of(embedding).shape == (300, 2)
print("warm-up ok")
