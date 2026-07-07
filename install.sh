#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SWIFT_DIR="${SWIFT_DIR:-$SCRIPT_DIR/ms-swift}"
VENV_DIR="${VENV_DIR:-${CONDA_PREFIX:-}}"
PYTHON_BIN="${PYTHON_BIN:-$VENV_DIR/bin/python}"

if [ -z "${VENV_DIR:-}" ]; then
  echo "[ERROR] Activate a Python environment first or set PYTHON_BIN=/path/to/python." >&2
  exit 1
fi

if [ ! -d "$SWIFT_DIR" ]; then
  echo "[ERROR] ms-swift source dir not found: $SWIFT_DIR" >&2
  exit 1
fi

if [ ! -x "$PYTHON_BIN" ]; then
  echo "[ERROR] python executable not found: $PYTHON_BIN" >&2
  exit 1
fi

echo "[INFO] Using swift source: $SWIFT_DIR"
echo "[INFO] Using python: $PYTHON_BIN"

cd "$SWIFT_DIR"
"$PYTHON_BIN" -m pip install -e .

SWIFT_FILE="$("$PYTHON_BIN" -c 'import swift; print(swift.__file__)')"

echo "[INFO] swift imported from: $SWIFT_FILE"

echo "$SWIFT_FILE" | grep -q "$SWIFT_DIR/swift/__init__.py" || {
  echo "[ERROR] swift import path does not point to the expected source tree." >&2
  exit 1
}

echo "[INFO] Installation completed successfully."
