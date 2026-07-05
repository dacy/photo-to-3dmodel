@echo off
rem Setup for Windows. Usage:
rem   setup.bat            — shape generation only (no compilation needed)
rem   setup.bat --texture  — also compile the texture-stage CUDA extensions
rem                          (requires CUDA Toolkit + Visual Studio Build Tools)
setlocal enabledelayedexpansion
cd /d "%~dp0"

set WITH_TEXTURE=0
if "%~1"=="--texture" set WITH_TEXTURE=1

echo ==^> Creating virtual environment (.venv)
python -m venv .venv || goto :error
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip || goto :error

echo ==^> Installing PyTorch (CUDA 12.4 build — supports RTX 20-series and newer)
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124 || goto :error

echo ==^> Installing app dependencies
pip install -r requirements.txt || goto :error
pip install -r requirements-hunyuan.txt || goto :error

echo ==^> Fetching Hunyuan3D-2 (pipeline code; model weights download on first run)
if not exist vendor\Hunyuan3D-2 (
  git clone --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git vendor\Hunyuan3D-2 || goto :error
) else (
  echo     vendor\Hunyuan3D-2 already present, skipping clone
)

if "%WITH_TEXTURE%"=="1" (
  echo ==^> Compiling texture-stage extensions for your GPU
  echo     This requires the CUDA Toolkit and Visual Studio Build Tools with
  echo     "Desktop development with C++". Prebuilt wheels from the community
  echo     usually do NOT support RTX 20-series cards - local compile does.
  pushd vendor\Hunyuan3D-2\hy3dgen\texgen\custom_rasterizer
  python setup.py install || goto :error
  popd
  pushd vendor\Hunyuan3D-2\hy3dgen\texgen\differentiable_renderer
  python setup.py install || goto :error
  popd
  echo ==^> Texture extensions installed
) else (
  echo ==^> Skipped texture extensions (shape-only^). Re-run with --texture to add them.
)

echo.
echo Setup complete. Start the server with:  run.bat
goto :eof

:error
echo.
echo Setup failed - see the error above.
exit /b 1
