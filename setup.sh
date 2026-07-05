#!/usr/bin/env bash
# Setup for Linux (and WSL). Usage:
#   ./setup.sh             — shape generation only (no compilation needed)
#   ./setup.sh --texture   — also compile the texture-stage CUDA extensions
#                            (requires the CUDA toolkit / nvcc)
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
WITH_TEXTURE=0
if [[ "${1:-}" == "--texture" ]]; then WITH_TEXTURE=1; fi

echo "==> Creating virtual environment (.venv)"
"$PYTHON" -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

echo "==> Installing PyTorch (CUDA 12.4 build — supports RTX 20-series and newer)"
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

echo "==> Installing app dependencies"
pip install -r requirements.txt
pip install -r requirements-hunyuan.txt

echo "==> Fetching Hunyuan3D-2 (pipeline code; model weights download on first run)"
if [[ ! -d vendor/Hunyuan3D-2 ]]; then
  git clone --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git vendor/Hunyuan3D-2
else
  echo "    vendor/Hunyuan3D-2 already present, skipping clone"
fi

if [[ "$WITH_TEXTURE" == "1" ]]; then
  echo "==> Compiling texture-stage extensions for your GPU (needs nvcc)"
  # No prebuilt wheels: they are typically NOT built for older GPUs
  # (sm_75/RTX 20-series). Compiling locally targets your card correctly.
  pushd vendor/Hunyuan3D-2/hy3dgen/texgen/custom_rasterizer >/dev/null
  python setup.py install
  popd >/dev/null
  pushd vendor/Hunyuan3D-2/hy3dgen/texgen/differentiable_renderer >/dev/null
  python setup.py install
  popd >/dev/null
  echo "==> Texture extensions installed"
else
  echo "==> Skipped texture extensions (shape-only). Re-run with --texture to add them."
fi

echo
echo "Setup complete. Start the server with:  ./run.sh"
