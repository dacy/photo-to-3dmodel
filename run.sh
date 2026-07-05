#!/usr/bin/env bash
# Start the server. All flags are passed through, e.g.:
#   ./run.sh                  — real pipeline (falls back to mock if unavailable)
#   ./run.sh --mock           — placeholder pipeline, no GPU needed
#   ./run.sh --variant standard
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
exec python -m server.main "$@"
