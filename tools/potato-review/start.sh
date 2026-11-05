#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
[[ -f data/review_combined.csv ]] || { echo "missing data/review_combined.csv"; exit 1; }
exec uv run --locked potato start tools/potato-review/config.yaml \
    -p "${POTATO_PORT:-8001}" --host "${POTATO_BIND:-127.0.0.1}"