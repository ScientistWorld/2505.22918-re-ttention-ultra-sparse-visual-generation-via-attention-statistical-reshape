#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: < 0.1 GB
# Estimated disk usage after extraction: < 0.1 GB
#
# The scaled attention benchmark uses generated trajectories. The visual
# smoke-scale reproduction uses a tiny public PixArtAlphaPipeline checkpoint.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads
if [ ! -e data/downloads/tiny-pixart-alpha-pipe ]; then
  git clone https://huggingface.co/hf-internal-testing/tiny-pixart-alpha-pipe data/downloads/tiny-pixart-alpha-pipe
fi

base_url="https://huggingface.co/hf-internal-testing/tiny-pixart-alpha-pipe/resolve/main"
for file in \
  transformer/diffusion_pytorch_model.safetensors \
  text_encoder/model.safetensors \
  vae/diffusion_pytorch_model.safetensors; do
  path="data/downloads/tiny-pixart-alpha-pipe/${file}"
  if [ ! -s "${path}" ] || grep -q "git-lfs.github.com/spec" "${path}"; then
    curl -L --fail "${base_url}/${file}" -o "${path}"
  fi
done
