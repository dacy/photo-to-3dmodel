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
if not "%WITH_TEXTURE%"=="1" (
  echo ==^> Shape-only setup. Re-run with --texture to add texturing.
  goto :finish
)

echo ==^> Building texture-stage extensions for your GPU
echo     These are compiled from source and need two prerequisites:
echo       1. NVIDIA CUDA Toolkit  (provides nvcc)
echo       2. Visual Studio "Desktop development with C++"  (provides cl.exe)
echo     Checking for them now...
set "PREFLIGHT_OK=1"

rem Which CUDA version does the installed PyTorch expect? (e.g. 12.4)
set "TORCH_CUDA=12.4"
for /f "delims=" %%v in ('.venv\Scripts\python.exe -c "import torch;print(torch.version.cuda)" 2^>nul') do set "TORCH_CUDA=%%v"
if /i "%TORCH_CUDA%"=="None" set "TORCH_CUDA=12.4"
if not defined TORCH_CUDA set "TORCH_CUDA=12.4"

rem (a) Locate the CUDA Toolkit and wire up CUDA_HOME for this session.
call :find_cuda
if defined CUDA_ROOT (
  set "CUDA_HOME=%CUDA_ROOT%"
  set "CUDA_PATH=%CUDA_ROOT%"
  set "PATH=%CUDA_ROOT%\bin;%PATH%"
  echo     [ok] CUDA Toolkit: %CUDA_ROOT%
) else (
  call :no_cuda
)

rem (b) Make sure the MSVC C++ compiler is on PATH (load vcvars if needed).
call :ensure_msvc

if "%PREFLIGHT_OK%"=="0" (
  echo.
  echo Install the item^(s^) marked [X] above, then open a NEW terminal and re-run:
  echo     setup.bat --texture
  goto :error
)

rem We activated the VC environment ourselves (via vcvars64), so tell PyTorch's
rem build checker not to re-activate it - otherwise CUDAExtension refuses to
rem compile with "DISTUTILS_USE_SDK is not set".
set "DISTUTILS_USE_SDK=1"

rem Newer diffusers (0.39+) requires trust_remote_code=True to load Hunyuan's
rem custom multiview pipeline. The vendored call predates that; patch it here
rem (idempotent) so texture generation doesn't fail at model-load time.
echo ==^> Ensuring vendored texture pipeline works with the installed diffusers
powershell -NoProfile -Command "$f=[IO.Path]::GetFullPath('vendor\Hunyuan3D-2\hy3dgen\texgen\utils\multiview_utils.py'); if(Test-Path $f){ $c=[IO.File]::ReadAllText($f); if($c -notmatch 'trust_remote_code'){ $n=$c -replace 'custom_pipeline=custom_pipeline_path, torch_dtype=torch.float16\)','custom_pipeline=custom_pipeline_path, torch_dtype=torch.float16, trust_remote_code=True)'; [IO.File]::WriteAllText($f,$n); Write-Host '    patched multiview_utils.py (added trust_remote_code=True)' } else { Write-Host '    multiview_utils.py already patched' } }"

uv pip install setuptools wheel || goto :error
uv pip install --no-build-isolation vendor\Hunyuan3D-2\hy3dgen\texgen\custom_rasterizer vendor\Hunyuan3D-2\hy3dgen\texgen\differentiable_renderer || goto :error
echo ==^> Texture extensions installed

:finish
echo.
echo Setup complete. Start the server with:  run.bat        ^(or run.bat --mock^)
goto :eof

rem ---------------------------------------------------------------------------
rem Helpers
rem ---------------------------------------------------------------------------

:find_cuda
rem Sets CUDA_ROOT to a toolkit dir containing bin\nvcc.exe, or leaves it unset.
set "CUDA_ROOT="
if defined CUDA_HOME if exist "%CUDA_HOME%\bin\nvcc.exe" set "CUDA_ROOT=%CUDA_HOME%"
if defined CUDA_ROOT goto :eof
if defined CUDA_PATH if exist "%CUDA_PATH%\bin\nvcc.exe" set "CUDA_ROOT=%CUDA_PATH%"
if defined CUDA_ROOT goto :eof
set "CUDA_BASE=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA"
if exist "%CUDA_BASE%\v%TORCH_CUDA%\bin\nvcc.exe" set "CUDA_ROOT=%CUDA_BASE%\v%TORCH_CUDA%"
if defined CUDA_ROOT goto :eof
if exist "%CUDA_BASE%" for /d %%d in ("%CUDA_BASE%\v*") do if exist "%%d\bin\nvcc.exe" set "CUDA_ROOT=%%d"
goto :eof

:no_cuda
set "PREFLIGHT_OK=0"
echo.
echo [X] CUDA Toolkit %TORCH_CUDA% not found ^(nvcc is missing^).
echo     Your GPU driver alone cannot COMPILE extensions - you need the toolkit.
echo     Download version %TORCH_CUDA% ^(to match your PyTorch build^) from:
echo       https://developer.nvidia.com/cuda-toolkit-archive
echo     In the installer choose Custom and UNCHECK the display driver so your
echo     current, newer driver is kept.
goto :eof

:ensure_msvc
rem Ensures cl.exe is available, loading VS build tools via vcvars64 if needed.
where cl >nul 2>nul && (echo     [ok] MSVC compiler already on PATH & goto :eof)
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" ( call :no_msvc & goto :eof )
set "VSPATH="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSPATH=%%i"
if not defined VSPATH ( call :no_msvc & goto :eof )
if not exist "%VSPATH%\VC\Auxiliary\Build\vcvars64.bat" ( call :no_msvc & goto :eof )
echo     Loading MSVC build environment from "%VSPATH%"...
call "%VSPATH%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
where cl >nul 2>nul && (echo     [ok] MSVC compiler ready & goto :eof)
call :no_msvc
goto :eof

:no_msvc
set "PREFLIGHT_OK=0"
echo.
echo [X] MSVC C++ compiler ^(cl.exe^) not found.
echo     Open the Visual Studio Installer, click Modify on your VS 2022 install,
echo     and enable the "Desktop development with C++" workload. If you have no
echo     Visual Studio, install "Build Tools for Visual Studio 2022" instead:
echo       https://visualstudio.microsoft.com/downloads/
goto :eof

:error
echo.
echo Setup failed - see the error above.
exit /b 1
