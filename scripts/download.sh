#!/bin/bash
# Download everything needed to rebuild this environment from scratch.
#
# Estimated total download size: ~0.17 GB (CIFAR-10, python version)
# Estimated disk usage after extraction: ~0.18 GB
#
# CIFAR-10 is only needed to re-create the frozen DiT in eval/model/
# (python eval/model/train_dit.py). The trained weights are committed and
# pinned by SHA-256, so evaluation itself needs no download.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/downloads

if [ ! -s data/downloads/cifar-10/data_batch_1 ]; then
  curl -L --fail https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz -o data/downloads/cifar-10-python.tar.gz
  tar -xzf data/downloads/cifar-10-python.tar.gz -C data/downloads
  rm -rf data/downloads/cifar-10
  mv data/downloads/cifar-10-batches-py data/downloads/cifar-10
  rm -f data/downloads/cifar-10-python.tar.gz
fi
