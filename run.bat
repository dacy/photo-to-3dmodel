@echo off
rem Start the server. All flags are passed through, e.g.:
rem   run.bat                  — real pipeline (falls back to mock if unavailable)
rem   run.bat --mock           — placeholder pipeline, no GPU needed
rem   run.bat --variant standard
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python -m server.main %*
