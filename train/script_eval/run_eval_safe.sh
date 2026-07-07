#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")"; pwd)"
WRAPPED="$SCRIPT_DIR/run_eval_multi_gpu.sh"
LOG="${EVAL_DIAG_LOG:-/tmp/omniopsd_table2_eval.log}"
SLEEP_AFTER="${SLEEP_AFTER:-10}"

if [ ! -f "$WRAPPED" ]; then
    echo "Error: missing $WRAPPED" >&2
    exit 1
fi

DATASET="unknown"
prev=""
for arg in "$@"; do
    if [ "$prev" = "--dataset" ]; then
        DATASET="$arg"
        break
    fi
    prev="$arg"
done

mkdir -p "$(dirname "$LOG")"

snapshot() {
    local tag="$1"
    {
        echo "==========================================================="
        echo "[$tag] $(date '+%Y-%m-%d %H:%M:%S') dataset=$DATASET"
        free -h 2>/dev/null || true
        nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>/dev/null || true
        nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true
    } >> "$LOG"
}

echo "[run_eval_safe] dataset=$DATASET log=$LOG"
snapshot "BEFORE"

set +e
bash "$WRAPPED" "$@"
RC=$?
set -e

sleep "$SLEEP_AFTER"
snapshot "AFTER rc=$RC"

if [ "$RC" -ne 0 ]; then
    echo "[run_eval_safe] WARN: dataset=$DATASET failed with rc=$RC" >&2
fi

exit "$RC"
