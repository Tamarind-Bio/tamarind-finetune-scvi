"""Tiny synthetic count matrices (deterministic; no real data, nothing to download). Tests import make() and build their
fixtures in a temp dir. Example files are never committed: this script writes them under ~/tamarind-repos/examples/.

    python dev/make_example_inputs.py [OUT_DIR]   (default ~/tamarind-repos/examples/finetune/scvi)

example_counts.h5ad       360 cells x 300 genes, raw integer counts in X, obs: cell_type (3 types), sample (2 batches)
example_counts_cite.h5ad  the same cells plus 8 antibody-capture (protein) features, so the tool trains totalVI
"""

import sys
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import scipy.sparse as sp


def make(with_proteins: bool, seed: int = 0) -> anndata.AnnData:
    rng = np.random.default_rng(seed)
    n_cells, n_genes, n_types, n_batches = 360, 300, 3, 2
    cell_type = np.repeat([f"type_{i + 1}" for i in range(n_types)], n_cells // n_types)
    sample = rng.choice([f"sample_{i + 1}" for i in range(n_batches)], size=n_cells)
    base = rng.gamma(2.0, 0.6, size=n_genes)
    rates = np.tile(base, (n_cells, 1))
    for t in range(n_types):  # each type over-expresses its own block of 30 genes
        rows = cell_type == f"type_{t + 1}"
        rates[np.ix_(rows, np.arange(t * 30, t * 30 + 30))] *= 6.0
    rates *= np.where(sample == "sample_2", 1.4, 1.0)[:, None]  # a batch effect
    counts = rng.poisson(rates).astype(np.float32)
    var = pd.DataFrame(index=[f"gene_{i:03d}" for i in range(n_genes)])
    if with_proteins:
        protein = rng.poisson(np.where(cell_type[:, None] == np.array([f"type_{i % 3 + 1}" for i in range(8)]), 20.0, 3.0))
        counts = np.hstack([counts, protein.astype(np.float32)])
        var = pd.DataFrame(index=list(var.index) + [f"CD{i + 1}_protein" for i in range(8)])
        var["feature_types"] = ["Gene Expression"] * n_genes + ["Antibody Capture"] * 8
    obs = pd.DataFrame({"cell_type": cell_type, "sample": sample}, index=[f"cell_{i:04d}" for i in range(n_cells)])
    return anndata.AnnData(X=sp.csr_matrix(counts), obs=obs, var=var)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "tamarind-repos/examples/finetune/scvi"
    out.mkdir(parents=True, exist_ok=True)
    make(False).write_h5ad(out / "example_counts.h5ad", compression="gzip")
    make(True).write_h5ad(out / "example_counts_cite.h5ad", compression="gzip")
    print(f"wrote {out}/example_counts.h5ad and {out}/example_counts_cite.h5ad")
