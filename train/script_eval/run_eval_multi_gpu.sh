#!/bin/bash
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "$0")/.."; pwd)

if [ -f "$PROJECT_ROOT/.env" ]; then
    source "$PROJECT_ROOT/.env"
else
    echo "Error: .env file not found at $PROJECT_ROOT/.env"
    exit 1
fi

cd "$PROJECT_ROOT"

usage() {
    echo "Usage:"
    echo "  bash script_eval/run_eval_multi_gpu.sh \\"
    echo "      --dataset MELD \\"
    echo "      --model_path /path/to/base_model \\"
    echo "      --result_root /path/to/results \\"
    echo "      --gpu_ids 0,1,2,3 \\"
    echo "      [--adapter_path /path/to/adapter] \\"
    echo "      [--prompt_mode think|only_label] \\"
    echo "      [--batch_size 1] \\"
    echo "      [--max_pixels 200704] \\"
    echo "      [--fps_max_frames 4] \\"
    echo "      [--fps_min_frames 1] \\"
    echo "      [--use_audio_in_video True]"
    exit 1
}

DATASET=""
MODEL_PATH=""
ADAPTER_PATH=""
RESULT_ROOT=""
GPU_IDS=""
PROMPT_MODE="think"
BATCH_SIZE=1
MAX_PIXELS_VALUE=200704
FPS_MAX_FRAMES_VALUE=4
FPS_MIN_FRAMES_VALUE=1
USE_AUDIO_IN_VIDEO_VALUE=True

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset) DATASET="$2"; shift 2 ;;
        --model_path) MODEL_PATH="$2"; shift 2 ;;
        --adapter_path) ADAPTER_PATH="$2"; shift 2 ;;
        --result_root) RESULT_ROOT="$2"; shift 2 ;;
        --gpu_ids) GPU_IDS="$2"; shift 2 ;;
        --prompt_mode) PROMPT_MODE="$2"; shift 2 ;;
        --batch_size) BATCH_SIZE="$2"; shift 2 ;;
        --max_pixels) MAX_PIXELS_VALUE="$2"; shift 2 ;;
        --fps_max_frames) FPS_MAX_FRAMES_VALUE="$2"; shift 2 ;;
        --fps_min_frames) FPS_MIN_FRAMES_VALUE="$2"; shift 2 ;;
        --use_audio_in_video) USE_AUDIO_IN_VIDEO_VALUE="$2"; shift 2 ;;
        *) echo "Unknown argument: $1"; usage ;;
    esac
done

if [ -z "$DATASET" ] || [ -z "$MODEL_PATH" ] || [ -z "$RESULT_ROOT" ] || [ -z "$GPU_IDS" ]; then
    usage
fi

OUTPUT_DIR="$RESULT_ROOT/raw/$PROMPT_MODE"
mkdir -p "$OUTPUT_DIR"

GPU_COUNT=$(echo "$GPU_IDS" | tr ',' '\n' | sed '/^[[:space:]]*$/d' | wc -l)

echo "==================== Table 2 Evaluation Config ===================="
echo "PROJECT_ROOT        : $PROJECT_ROOT"
echo "DATASET             : $DATASET"
echo "MODEL_PATH          : $MODEL_PATH"
echo "ADAPTER_PATH        : $ADAPTER_PATH"
echo "PROMPT_MODE         : $PROMPT_MODE"
echo "RESULT_ROOT         : $RESULT_ROOT"
echo "OUTPUT_DIR          : $OUTPUT_DIR"
echo "GPU_IDS             : $GPU_IDS"
echo "GPU_COUNT           : $GPU_COUNT"
echo "==================================================================="

export MAX_PIXELS="$MAX_PIXELS_VALUE"
export FPS_MAX_FRAMES="$FPS_MAX_FRAMES_VALUE"
export FPS_MIN_FRAMES="$FPS_MIN_FRAMES_VALUE"
export USE_AUDIO_IN_VIDEO="$USE_AUDIO_IN_VIDEO_VALUE"

CMD=(
    python script_eval/eval_dataset_multi_gpu.py
    --mode launcher
    --model_path "$MODEL_PATH"
    --dataset "$DATASET"
    --output_dir "$OUTPUT_DIR"
    --gpu_ids "$GPU_IDS"
    --prompt_mode "$PROMPT_MODE"
    --batch_size "$BATCH_SIZE"
)

if [ -n "$ADAPTER_PATH" ]; then
    CMD+=(--adapter_path "$ADAPTER_PATH")
fi

printf 'Running command:'
printf ' %q' "${CMD[@]}"
echo

"${CMD[@]}"
