#!/bin/bash
# 8-GPU Omni OPSD + reward hybrid + PT rollout (full-vocab distillation, EMA teacher)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

if [ -f "$PROJECT_DIR/.env" ]; then
    source "$PROJECT_DIR/.env"
fi

export PYTHONWARNINGS="ignore:The video decoding and encoding capabilities of torchvision are deprecated.*:UserWarning,ignore:PySoundFile failed. Trying audioread instead.*:UserWarning,ignore:librosa.core.audio.__audioread_load.*:FutureWarning"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export ENABLE_AUDIO_OUTPUT="${ENABLE_AUDIO_OUTPUT:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export MAX_PIXELS="${MAX_PIXELS:-100352}"
export FPS_MAX_FRAMES="${FPS_MAX_FRAMES:-16}"
export FPS_MIN_FRAMES="${FPS_MIN_FRAMES:-4}"
export USE_AUDIO_IN_VIDEO="${USE_AUDIO_IN_VIDEO:-True}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29532}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export NNODES="${NNODES:-1}"
export NODE_RANK="${NODE_RANK:-0}"

MODEL_PATH="${MODEL_PATH:-${MODEL_BASE_DIR:-}/Qwen2.5-Omni-7B-Merged-cold-200}"
# Table 2 in-domain training datasets: MELD, MIntRec 2.0, and IEMOCAP.
DATASET_NAME="${DATASET_NAME:-MELD MIntRec2.0 IEMOCAP}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-zero2}"
RUN_NAME="${RUN_NAME:-Train_OPSD_Table2_7B_cold_200}"
OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_BASE_DIR:-$PROJECT_DIR/results}/$RUN_NAME}"
REPORT_TO="${REPORT_TO:-none}"
export WANDB_PROJECT="${WANDB_PROJECT:-OPSD-OMNI}"
export WANDB_NAME="${WANDB_NAME:-$RUN_NAME}"
REWARD_TRAINING_WEIGHT="${REWARD_TRAINING_WEIGHT:-0.2}"

CUSTOM_REGISTER_PATH="${CUSTOM_REGISTER_PATH:-$PROJECT_DIR/dataset/dataset_emo_omni_full_grpo.py}"
SYSTEM_PROMPT="${SYSTEM_PROMPT:-$PROJECT_DIR/prompt.txt}"
EXTERNAL_PLUGINS="${EXTERNAL_PLUGINS:-$PROJECT_DIR/examples/train/grpo/plugin/plugin.py}"

LOG_DIR="${LOG_DIR:-$OUTPUT_DIR}"
LOG_FILE="${LOG_FILE:-$LOG_DIR/${RUN_NAME}-$(date +%Y%m%d-%H%M%S).log}"

mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1
echo "[INFO] Logging to $LOG_FILE"

unset SWIFT_SINGLE_DEVICE_MODE RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE

swift rlhf \
    --rlhf_type opsd \
    --model "$MODEL_PATH" \
    --custom_register_path "$CUSTOM_REGISTER_PATH" \
    --external_plugins "$EXTERNAL_PLUGINS" \
    --reward_funcs think_acc think_format \
    --reward_weights 1 0.5 \
    --reward_training_weight "$REWARD_TRAINING_WEIGHT" \
    --load_from_cache_file false \
    --dataset $DATASET_NAME \
    --reason_first false \
    --fixed_teacher false \
    --use_ema_teacher true \
    --ema_decay "${EMA_DECAY:-0.999}" \
    --lmbda 1.0 \
    --beta 0.5 \
    --temperature 1.0 \
    --use_tinker_loss false \
    --train_type lora \
    --lora_rank 16 \
    --lora_alpha 64 \
    --target_modules all-linear \
    --freeze_vit true \
    --torch_dtype bfloat16 \
    --deepspeed "$DEEPSPEED_CONFIG" \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --num_train_epochs 2 \
    --learning_rate 1e-6 \
    --save_strategy steps \
    --save_steps 500 \
    --logging_steps 1 \
    --max_length "${MAX_LENGTH:-24000}" \
    --max_reasoning_length "${MAX_REASONING_LENGTH:-512}" \
    --max_completion_length 512 \
    --output_dir "$OUTPUT_DIR" \
    --run_name "$RUN_NAME" \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 2 \
    --truncation_strategy delete \
    --system "$SYSTEM_PROMPT" \
    --log_completions true \
    --report_to "$REPORT_TO" \
    --use_vllm false \
    --max_model_len "${MAX_MODEL_LEN:-24000}" \
    --reward_baseline_type raw_reward \
    --save_strategy steps
