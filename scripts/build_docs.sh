#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" exec uv run --no-project --python 3.11 --with-requirements docs/requirements-docs.txt portray "$@"
