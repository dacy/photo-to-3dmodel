@echo off
rem Start the server. All flags are passed through, e.g.:
rem   run.bat                  — real pipeline (falls back to mock if unavailable)
rem   run.bat --mock           — placeholder pipeline, no GPU needed
rem   run.bat --variant standard
cd /d "%~dp0"

if not exist .venv (
  echo No environment found. Run setup.bat first.
  exit /b 1
)

rem Prefer uv (runs in the project venv without re-syncing, so the compiled
rem texture extensions are never pruned). Fall back to the venv directly.
where uv >nul 2>nul
if %errorlevel%==0 (
  uv run --no-sync python -m server.main %*
  goto :eof
)
call .venv\Scripts\activate.bat
python -m server.main %*
