#!/usr/bin/env bash

export TORCH_CUDA_ARCH_LIST="5.2 6.0 6.1 7.0 7.5 8.0 8.6+PTX" 
# export FORCE_CUDA=1 #if you do not actually have cuda, workaround
PREFIX="${VIRTUAL_ENV:-${CONDA_PREFIX:-}}"
if [ -n "$PREFIX" ]; then
    python setup.py build install --prefix "$PREFIX"
else
    python setup.py build install
fi
