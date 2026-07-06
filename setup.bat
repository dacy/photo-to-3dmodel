@echo off
rem Setup for Windows using uv (https://astral.sh/uv). Usage:
rem   setup.bat            — shape generation only (no compilation needed)
rem   setup.bat --texture  — also compile the texture-stage CUDA extensions
rem                          (requires CUDA Toolkit + Visual Studio Build Tools)
setlocal enabledelayedexpansion
cd /d "%~dp0"

set WITH_TEXTURE=0
if "%~1"=="--texture" set WITH_TEXTURE=1

rem 1) Ensure uv is installed.
where uv >nul 2>nul
if errorlevel 1 (
  echo ==^> uv not found - installing it from https://astral.sh/uv
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)
where uv >nul 2>nul
if errorlevel 1 (
  echo Could not install uv automatically. Install it from https://astral.sh/uv and re-run.
  exit /b 1
)

rem 2) Create the environment and install dependencies (uv reads pyproject.toml,
rem    picks Python 3.11, and pulls the CUDA build of PyTorch automatically).
echo ==^> Installing dependencies (includes PyTorch; first run downloads a few GB)
uv sync --extra ai || goto :error

rem 3) Fetch the Hunyuan3D-2 pipeline code (model weights download on first run).
if not exist vendor\Hunyuan3D-2 (
  echo ==^> Cloning Hunyuan3D-2
  git clone --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git vendor\Hunyuan3D-2 || goto :error
) else (
  echo ==^> vendor\Hunyuan3D-2 already present, skipping clone
)

rem 4) Optionally build the texture-stage extensions for THIS GPU.
if "%WITH_TEXTURE%"=="1" (
  echo ==^> Building texture-stage extensions for your GPU
  echo     Requires the CUDA Toolkit and Visual Studio Build Tools with
  echo     "Desktop development with C++". Prebuilt community wheels usually
  echo     do NOT support RTX 20-series cards - local compile does.
  uv pip install setuptools wheel || goto :error
  uv pip install --no-build-isolation vendor\Hunyuan3D-2\hy3dgen\texgen\custom_rasterizer vendor\Hunyuan3D-2\hy3dgen\texgen\differentiable_renderer || goto :error
  echo ==^> Texture extensions installed
) else (
  echo ==^> Shape-only setup. Re-run with --texture to add texturing.
)

echo.
echo Setup complete. Start the server with:  run.bat        ^(or run.bat --mock^)
goto :eof

:error
echo.
echo Setup failed - see the error above.
exit /b 1
