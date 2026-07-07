#!/bin/bash
set -euo pipefail

# 获取当前脚本所在目录，并推导 train 目录
PROJECT_ROOT=$(cd "$(dirname "$0")/.."; pwd)

# 导入当前服务器的环境变量
if [ -f "$PROJECT_ROOT/.env" ]; then
    source "$PROJECT_ROOT/.env"
else
    echo "错误: 未找到 .env 文件，请参考 .env.template 创建"
    exit 1
fi

# 允许直接配置完整模型路径；未配置时兼容旧逻辑
MODEL_PATH="${MODEL_PATH:-${MODEL_BASE_DIR:-}/Qwen2.5-Omni-3B}"
if [ ! -d "$MODEL_PATH" ]; then
    echo "错误: 模型目录不存在: $MODEL_PATH"
    exit 1
fi

# 确保 OUTPUT_BASE_DIR 存在，如果没在 .env 中配，就默认在 train 目录下
if [ -z "$OUTPUT_BASE_DIR" ]; then
    OUTPUT_BASE_DIR="$PROJECT_ROOT/results"
fi

# 切换到工作目录 (通常是 train 目录或项目根目录，这里假设在项目根目录运行)
cd "$PROJECT_ROOT"

CUDA_VISIBLE_DEVICES=1,2,3,0 \
NPROC_PER_NODE=4 \
ENABLE_AUDIO_OUTPUT=0 \
MAX_PIXELS=200704 \
FPS_MAX_FRAMES=16 \
FPS_MIN_FRAMES=4 \
USE_AUDIO_IN_VIDEO=True \
MASTER_PORT=29501 \
MASTER_ADDR=127.0.0.1 \
swift rlhf \
    --rlhf_type grpo \
    --model "$MODEL_PATH" \
    --custom_register_path dataset/dataset_emo_omni_full_grpo.py \
    --external_plugins examples/train/grpo/plugin/plugin.py \
    --reward_funcs think_acc think_format \
    --reward_weights 0.9 0.1 \
    --load_from_cache_file false \
    --dataset MIntRec2.0 \
            MELD \
            IEMOCAP \
    --split_dataset_ratio 0.05 \
    --train_type lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --freeze_vit true \
    --torch_dtype bfloat16 \
    --max_completion_length 512 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 2 \
    --learning_rate 1e-6 \
    --gradient_accumulation_steps 8 \
    --save_strategy steps \
    --eval_steps 100 \
    --save_steps 100 \
    --save_total_limit 10 \
    --logging_steps 1 \
    --output_dir "$OUTPUT_BASE_DIR/GRPO_Table2_Qwen2.5-Omni-3B" \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 2 \
    --truncation_strategy delete \
    --system prompt.txt \
    --num_generations 2 \
    --temperature 1.0 \
    --repetition_penalty 1.1 \
    --log_completions true \
    --num_iterations 1 \
    --async_generate false \
    --beta 0.1 \
    --max_grad_norm 1.0 \
    --use_vllm false \
    --vllm_gpu_memory_utilization 0.45 \
    --vllm_max_model_len 24000 \
    --vllm_tensor_parallel_size 1 \
