# Third-party notices

This tool builds on the work below. A licence text that is checked into this repository sits in the path named in the last column. Code and weights that the Dockerfile downloads when the image is built are not stored here, and pip dependencies keep their own licence files.

There is no LICENSE file: the tool is Tamarind's own glue over BSD-3-Clause libraries, so there is no upstream project licence to copy. Open for Kyle. Rows marked OPEN are licence questions nobody has answered.

| Component | Licence | Source | Notes |
|---|---|---|---|
| scvi-tools 1.4.2, scanpy 1.11.5, anndata 0.12.19 | BSD-3-Clause | PyPI | installed as dependencies; each wheel carries its own licence file |
| `scvi_run.py`, `singlecell_io.py` | written by Tamarind | tamarind-utils | headers name the source and pin |
