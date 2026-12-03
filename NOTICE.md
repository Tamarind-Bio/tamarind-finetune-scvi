# Third-party notices

This tool builds on the work below. A licence text that is checked into this repository sits in the path named in the last column. Code and weights that the Dockerfile downloads when the image is built are not stored here, and pip dependencies keep their own licence files.

The files Tamarind wrote in this repository are under the BSD 3-Clause licence (root `LICENSE`, Copyright (c) 2026 Tamarind Bio, Inc.), chosen to match the BSD-3-Clause libraries this tool builds on (scvi-tools, scanpy, anndata). There is no upstream project licence to copy: the tool is Tamarind's own glue over those libraries. Rows marked OPEN are licence questions nobody has answered.

| Component | Licence | Source | Notes |
|---|---|---|---|
| scvi-tools 1.4.2, scanpy 1.11.5, anndata 0.12.19 | BSD-3-Clause | PyPI | installed as dependencies; each wheel carries its own licence file |
| `scvi_run.py`, `singlecell_io.py` | written by Tamarind | tamarind-utils | headers name the source and pin |
