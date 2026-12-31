#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

if [ ! -f ".env" ]; then
  echo "No .env found — creating one from .env.example (DRY_RUN=true)."
  cp .env.example .env
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: 'uv' is not installed. Install it on macOS with: brew install uv" >&2
  exit 1
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8088}"

echo "Starting Alts Trading Assistant at http://${HOST}:${PORT}"
exec uv run uvicorn app.main:app --app-dir "$DIR/backend" --host "$HOST" --port "$PORT"
