#!/usr/bin/env bash
# Builds torch-radon (https://github.com/matteo-ronchetti/torch-radon, version 1.0.0) for the active Python
# environment and puts it on its path. Run from the repo root, after `pip install -r requirements.txt`.
# Needs: an NVIDIA GPU, the CUDA toolkit in $CUDA_HOME (nvcc), git and conda.
#
# This is the build that worked on our machine (RTX 5060 Ti, CUDA 12.9, Ubuntu 20.04). Upstream's own installer
# stops at compute capability 86 and at older compilers, hence the two steps below.
set -euo pipefail

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
# compute capabilities compiled into torch-radon; 120 is the RTX 50 series
CAPS="${TORCH_RADON_CAPS:-75, 80, 86, 89, 120}"
PY="${PYTHON:-python}"

[ -d torch-radon ] || git clone https://github.com/matteo-ronchetti/torch-radon.git
git -C torch-radon checkout -q 5796b2a07e3bb0a248430e9a07fb48db5994d4ea

# PyTorch headers need C++20: use GCC 13 from a conda env if the system compiler is older
conda env list | grep -q '^ctvibration-build ' || \
    conda create -y -q -n ctvibration-build -c conda-forge --override-channels "gxx_linux-64=13"
GXX_BIN="$(conda run -n ctvibration-build printenv CONDA_PREFIX)/bin"

(
    cd torch-radon
    rm -rf objs
    # setup.py hardcodes compute capabilities up to 86, so the CUDA objects are built here first;
    # setup.py then finds them up to date and skips them
    "$PY" -c "from build_tools import build; build(compute_capabilites=($CAPS), cuda_home='$CUDA_HOME')"
    CC="$GXX_BIN/x86_64-conda-linux-gnu-gcc" CXX="$GXX_BIN/x86_64-conda-linux-gnu-g++" \
    LDSHARED="$GXX_BIN/x86_64-conda-linux-gnu-g++ -shared" \
    LDFLAGS="-static-libstdc++ -static-libgcc" \
        "$PY" setup.py build_ext --inplace
)
# setup.py develop fails under pip's build isolation (it imports torch), so use a .pth file
echo "$PWD/torch-radon" > "$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/torch_radon.pth"

"$PY" -c "import torch_radon; print('torch-radon', torch_radon.__version__)"
