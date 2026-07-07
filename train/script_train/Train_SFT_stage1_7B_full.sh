#!/bin/bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ENABLE_AUDIO_OUTPUT=0
export ENABLE_TALKER=False
export MAX_PIXELS=200704
export FPS_MAX_FRAMES=16
export FPS_MIN_FRAMES=4
export USE_AUDIO_IN_VIDEO=True
export NPROC_PER_NODE=8
export MASTER_PORT=29502

DATASET_NAME="${DATASET_NAME:-MELD MIntRec2.0 IEMOCAP}"


# 获取当前脚本所在目录，并推导项目根目录
PROJECT_ROOT=$(cd "$(dirname "$0")/.."; pwd)

# 导入当前服务器的环境变量
if [ -f "$PROJECT_ROOT/.env" ]; then
    source "$PROJECT_ROOT/.env"
else
    echo "错误: 未找到 .env 文件，请参考 .env.template 创建"
    exit 1
fi

MODEL_PATH="${MODEL_PATH:-${MODEL_BASE_DIR:-}/Qwen2.5-Omni-7B}"
if [ ! -d "$MODEL_PATH" ]; then
    echo "错误: 模型目录不存在: $MODEL_PATH"
    exit 1
fi

# 确保 OUTPUT_BASE_DIR 存在
if [ -z "$OUTPUT_BASE_DIR" ]; then
    OUTPUT_BASE_DIR="$PROJECT_ROOT/results"
fi

cd "$PROJECT_ROOT"

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun \
    --nproc_per_node=4 \
    --master_port=29502 \
    -m swift.cli.sft \
    --custom_register_path dataset/dataset_emo_omni_full_sft.py \
    --model "$MODEL_PATH" \
    --dataset $DATASET_NAME \
    --output_dir "$OUTPUT_BASE_DIR/Train_SFT_stage1_Table2_7B_full" \
    --load_from_cache_file False \
    --train_type full \
    --torch_dtype bfloat16 \
    --streaming false \
    --dataset_shuffle true \
    --train_dataloader_shuffle true \
    --num_train_epochs 2 \
    --per_device_train_batch_size 1 \
    --learning_rate 1e-4 \
    --freeze_vit true \
    --gradient_checkpointing true \
    --gradient_accumulation_steps 2 \
    --save_steps 10000 \
    --save_total_limit 20 \
    --logging_steps 1 \
    --max_length 24000 \
    --truncation_strategy delete \
    --warmup_ratio 0.05 \
    --attn_impl flash_attn \
    --dataloader_num_workers 2 \
    --dataset_num_proc 8 \
    --deepspeed zero2
