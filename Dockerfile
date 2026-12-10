# scVI Integration (scVI / scANVI / totalVI) trained from scratch. PUBLIC base image; nothing is private.
# There are no pretrained weights: every model trains on the uploaded cells, so there is nothing to bake or fetch and the
# image needs no network at run time. Dependency pins are the built-in tool's (scvi-tools 1.4.2 and the versions it was
# validated with): pynndescent 0.6.0 because 0.7.0 breaks scanpy 1.11's neighbors above 4,096 cells; pandas<3 because
# anndata cannot write h5ad with pandas 3.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NUMBA_CACHE_DIR=/opt/numba-cache

# torch from PyPI is the CUDA build on linux/amd64; the check below fails the build if it does not cover the T4 (sm_75) the
# tool runs on (the platform also offers L4, sm_89). The SDK is installed from a tarball of the pinned commit (PyPI 0.7.1
# lacks tm.log_dataset and @tm.splitter; python:*-slim has no git).
RUN pip install --upgrade pip && pip install \
        "scvi-tools==1.4.2" "scanpy==1.11.5" "anndata==0.12.19" "scikit-misc==0.5.3" \
        "torch==2.15.0" "scikit-learn==1.9.1" "umap-learn==0.5.12" \
        "pynndescent==0.6.0" "scipy==1.17.1" "pandas<3" \
        https://github.com/Tamarind-Bio/tamarind-cli/archive/554fe2fa18afdbae9002a812851482837d033a8c.tar.gz
RUN python -c "import torch, scvi, scanpy, anndata, skmisc, tamarind; \
flags = torch._C._cuda_getArchFlags(); print('torch', torch.__version__, 'cuda', torch.version.cuda, flags); \
assert torch.version.cuda, 'CPU-only torch'; assert 'sm_75' in flags, flags; \
assert scvi.__version__ == '1.4.2', scvi.__version__; assert hasattr(tamarind, 'log_dataset')"

WORKDIR /app
COPY . /app

# Warm numba's on-disk cache (UMAP / pynndescent) and exercise the training path once, so the first job does not pay the
# JIT compile and a broken install fails here. The cache lives in /opt, outside /app, which uploaded source replaces.
RUN python dev/warm_numba.py
