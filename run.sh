#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

if [ ! -f ".env" ]; then
  echo "No .env found — creating one from .env.example (DRY_RUN=true)."
  cp .env.example .env
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8088}"

echo "Starting Alts Trading Assistant at http://${HOST}:${PORT}"
exec "$DIR/.venv/bin/uvicorn" app.main:app --app-dir "$DIR/backend" --host "$HOST" --port "$PORT"
