#!/usr/bin/env bash
set -euo pipefail
EXTERNAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$EXTERNAL_DIR"
exec "${PYTHON_BIN:-python}" -m delight_external "$@"
