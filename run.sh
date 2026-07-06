#!/usr/bin/env bash
# Start the server. All flags are passed through, e.g.:
#   ./run.sh                  — real pipeline (falls back to mock if unavailable)
#   ./run.sh --mock           — placeholder pipeline, no GPU needed
#   ./run.sh --variant standard
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -d .venv ]]; then
  echo "No environment found. Run ./setup.sh first." >&2
  exit 1
fi

# Prefer uv (runs in the project venv without re-syncing, so the compiled
# texture extensions are never pruned). Fall back to the venv directly.
if command -v uv >/dev/null 2>&1; then
  exec uv run --no-sync python -m server.main "$@"
fi
# shellcheck disable=SC1091
source .venv/bin/activate
exec python -m server.main "$@"
