#!/usr/bin/env bash
# Setup for Linux (and WSL) using uv (https://astral.sh/uv). Usage:
#   ./setup.sh             — shape generation only (no compilation needed)
#   ./setup.sh --texture   — also compile the texture-stage CUDA extensions
#                            (requires the CUDA toolkit / nvcc)
set -euo pipefail
cd "$(dirname "$0")"

WITH_TEXTURE=0
if [[ "${1:-}" == "--texture" ]]; then WITH_TEXTURE=1; fi

# 1) Ensure uv is installed.
if ! command -v uv >/dev/null 2>&1; then
  echo "==> uv not found — installing it from https://astral.sh/uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "Could not install uv automatically. Install it from https://astral.sh/uv and re-run." >&2
  exit 1
fi
echo "==> Using $(uv --version)"

# 2) Create the environment and install dependencies (uv reads pyproject.toml,
#    picks Python 3.11, and pulls the CUDA build of PyTorch automatically).
echo "==> Installing dependencies (includes PyTorch; first run downloads a few GB)"
uv sync --extra ai

# 3) Fetch the Hunyuan3D-2 pipeline code (model weights download on first run).
if [[ ! -d vendor/Hunyuan3D-2 ]]; then
  echo "==> Cloning Hunyuan3D-2"
  git clone --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git vendor/Hunyuan3D-2
else
  echo "==> vendor/Hunyuan3D-2 already present, skipping clone"
fi

# 4) Optionally build the texture-stage extensions for THIS GPU.
if [[ "$WITH_TEXTURE" == "1" ]]; then
  echo "==> Building texture-stage extensions for your GPU (needs nvcc)"
  # Prebuilt community wheels usually don't support older GPUs (sm_75 /
  # RTX 20-series); building locally targets your card. --no-build-isolation
  # lets them compile against the torch/pybind11 already in the venv.
  uv pip install setuptools wheel
  uv pip install --no-build-isolation \
    ./vendor/Hunyuan3D-2/hy3dgen/texgen/custom_rasterizer \
    ./vendor/Hunyuan3D-2/hy3dgen/texgen/differentiable_renderer
  echo "==> Texture extensions installed"
else
  echo "==> Shape-only setup. Re-run with --texture to add texturing."
fi

echo
echo "Setup complete. Start the server with:  ./run.sh        (or ./run.sh --mock)"
