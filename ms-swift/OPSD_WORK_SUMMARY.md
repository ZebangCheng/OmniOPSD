# OPSD 集成到 ms-swift 的工作总结

## 完成时间
2025年（基于 OPSD 论文 arXiv:2601.18734）

## 工作概述

成功将 OPSD (On-Policy Self-Distillation) 训练方法集成到 ms-swift 框架中，实现了单模型自蒸馏训练，其中 student 只看问题，teacher 看问题+参考解。

## 已完成的功能

### 1. 核心 Trainer 实现 ✅

**文件**: `$PROJECT_ROOT/ms-swift/swift/trainers/rlhf_trainer/opsd_trainer.py`

- ✅ `OPSDTrainer` 类（继承自 `RolloutTrainerMixin`, `SwiftMixin`, `HFSFTTrainer`）
- ✅ 单模型架构（无需独立 teacher model）
- ✅ 三种 teacher 模式：
  - Dynamic teacher（默认）：同一模型，不同 prompt
  - Fixed teacher：使用 base model（禁用 LoRA adapter）
  - EMA teacher：使用 EMA 权重
- ✅ `reason_first` 模式：teacher 先分析参考解再教学
- ✅ Generalized JSD loss 实现（支持 top_k 过滤）
- ✅ Thinking Machines tinker loss 实现（RL-style policy gradient）
- ✅ EMA 权重管理
- ✅ Teacher context manager（fixed/EMA 模式切换）
- ✅ 独立的 `reasoning_generation_config`（与 student generation_config 分离）

### 2. Data Collator ✅

**文件**: `$PROJECT_ROOT/ms-swift/swift/llm/dataset/data_collator.py`

- ✅ `SelfDistillationDataCollator` 类
- ✅ 构建 student prompt（只有问题）
- ✅ 构建 teacher prompt（问题 + 参考解 + transition）
- ✅ 支持 `reason_first` 模式：
  - `teacher_reasoning_prompts`：让 teacher 分析参考解
  - `teacher_transition_tokens`：过渡文本
- ✅ Batch 内 padding 对齐
- ✅ 保存原始文本 prompts（`student_prompts_text`）用于 vLLM

### 3. 配置和注册 ✅

**修改的文件**:
- `$PROJECT_ROOT/ms-swift/swift/trainers/rlhf_arguments.py`
  - ✅ 添加 `OPSDConfig` 类
  - ✅ OPSD 特有参数：`reason_first`, `fixed_teacher`, `use_ema_teacher`, `ema_decay`, `max_reasoning_length`, `top_k_loss`, `use_tinker_loss`

- `$PROJECT_ROOT/ms-swift/swift/trainers/rlhf_trainer/__init__.py`
  - ✅ 导出 `OPSDTrainer`

- `$PROJECT_ROOT/ms-swift/swift/trainers/__init__.py`
  - ✅ 导出 `OPSDTrainer` 和 `OPSDConfig`

- `$PROJECT_ROOT/ms-swift/swift/trainers/trainer_factory.py`
  - ✅ 注册 `'opsd': 'swift.trainers.OPSDTrainer'`
  - ✅ 注册 `'opsd': 'swift.trainers.OPSDConfig'`

### 4. vLLM 集成 ✅

- ✅ `_generate_with_vllm` 方法（直接传纯文本 prompts，避免重复套模板）
- ✅ 支持 colocate 和 server 模式
- ✅ 分布式同步（gather_object/broadcast_object_list）
- ✅ 自动权重同步

**工作流程**:
1. 使用 `skip_special_tokens=True` 解码干净文本
2. 直接调用 `vllm_client.generate(prompts=...)`
3. 分布式同步生成结果
4. 重新 tokenize 完整序列

### 5. 辅助方法 ✅

- ✅ `_prepare_logging`: 初始化日志组件
- ✅ `_prepare_liger_loss`: 初始化 Liger kernel JSD loss（可选）
- ✅ `generate_teacher_reasoning`: 生成 teacher 的 reasoning（reason_first 模式）
- ✅ `generate_on_policy_outputs`: 生成 student completions
- ✅ `generalized_jsd_loss`: 计算 JSD loss
- ✅ `compute_loss`: 核心 loss 计算（student 和 teacher 不同输入）
- ✅ `training_step`: 完整训练步骤
- ✅ `_update_ema`: 更新 EMA 参数
- ✅ `_ema_teacher_context`: EMA 权重切换 context manager
- ✅ `_get_random_num`: 确定性随机数生成（on-policy 采样）

### 6. 文档 ✅

**文件**: `$PROJECT_ROOT/ms-swift/OPSD_IMPLEMENTATION.md`

- ✅ 完整的实现说明
- ✅ 使用方法（命令行和 Python API）
- ✅ 与 GKD 的对比
- ✅ 参数说明
- ✅ reason_first 模式详解
- ✅ compute_loss 实现细节
- ✅ JSD loss 公式
- ✅ vLLM 集成说明
- ✅ 数据集格式要求

**文件**: `$PROJECT_ROOT/ms-swift/examples/train/opsd_example.py`

- ✅ 基础 OPSD 训练示例
- ✅ reason_first 模式示例
- ✅ EMA teacher 示例

## 核心改动对比

| 特性 | GKD (原方案) | OPSD (新方案) |
|------|-------------|--------------|
| Teacher Model | 独立的 `teacher_model` | 同一个 `model` |
| Student 输入 | `model_inputs` | `student_input_ids`（只有问题） |
| Teacher 输入 | `model_inputs`（相同） | `teacher_input_ids`（问题+参考解） |
| Data Collator | `identity_data_collator` | `SelfDistillationDataCollator` |
| Reasoning Phase | 无 | 可选 `reason_first` 模式 |
| Teacher 权重 | 固定外部模型 | fixed/EMA/dynamic 三种模式 |
| compute_loss | 同样的输入，不同模型 | 不同的输入，同一模型 |

## 使用示例

### 基础 OPSD 训练

```bash
swift rlhf \
  --rlhf_type opsd \
  --model Qwen/Qwen2.5-7B-Instruct \
  --dataset your_math_dataset \
  --train_type lora \
  --lora_rank 64 \
  --lora_alpha 128 \
  --lmbda 1.0 \
  --beta 0.5 \
  --temperature 1.0 \
  --max_completion_length 2048 \
  --output_dir output/opsd
```

### 启用 reason_first + fixed_teacher

```bash
swift rlhf \
  --rlhf_type opsd \
  --reason_first true \
  --fixed_teacher true \
  --model Qwen/Qwen2.5-7B-Instruct \
  --dataset your_math_dataset \
  --train_type lora \
  --output_dir output/opsd_reason_first
```

### 使用 vLLM 加速

```bash
swift rlhf \
  --rlhf_type opsd \
  --use_vllm true \
  --vllm_mode colocate \
  --model Qwen/Qwen2.5-7B-Instruct \
  --dataset your_math_dataset \
  --train_type lora \
  --output_dir output/opsd_vllm
```

## 待完成功能

### 1. Off-policy 模式 ⏳
- 使用 dataset 中预生成的 response
- 需要修改 data collator 支持预生成数据
- 需要在 training_step 中添加 off-policy 分支

### 2. 日志和监控 ⏳
- Completions table 记录
- WandB 集成
- 更详细的 metrics 追踪

### 3. 测试 ⏳
- 单元测试
- 集成测试
- 与 ms-swift 其他组件的兼容性测试
- 不同模型和数据集的测试

## 技术细节

### compute_loss 实现

```python
def compute_loss(self, model, inputs, ...):
    # 1. Student forward: 只看问题
    outputs_student = model(...)
    student_logits = outputs_student.logits[:, student_prompt_len - 1 : -1, :]

    # 2. Teacher forward: 看问题+参考解（同一个 model，no_grad）
    with torch.no_grad(), teacher_context:
        outputs_teacher = model(...)
        teacher_logits = outputs_teacher.logits[:, teacher_prompt_len - 1 : -1, :]

    # 3. 计算 loss（两种模式）
    if use_tinker_loss:
        # RL-style: advantage * log π_student
        advantage = (log π_teacher - log π_student).detach()
        loss = -(advantage * log π_student).mean()
    else:
        # JSD loss（支持 top_k）
        loss = generalized_jsd_loss(student_logits, teacher_logits, ...)
```

### JSD Loss 公式

```
M = β * P_teacher + (1 - β) * P_student
Loss = β * KL(M || P_teacher) + (1 - β) * KL(M || P_student)
```

### reason_first 模式流程

1. **Phase 1: Reasoning**
   - Teacher 生成对参考解的分析
   - 输入：`teacher_reasoning_prompts`（问题 + 参考解 + "请分析这个解法"）
   - 输出：`reasoning_completions`

2. **Phase 2: Teaching**
   - 拼接完整 teacher prompt：`[reasoning_prompt][reasoning][transition]`
   - Student 生成 completion
   - 计算 JSD loss

## 数据集格式

```json
{
  "problem": "Solve for x: 2x + 5 = 13",
  "solution": "Step 1: Subtract 5 from both sides: 2x = 8\nStep 2: Divide by 2: x = 4"
}
```

或使用 ms-swift 标准格式：

```json
{
  "query": "Solve for x: 2x + 5 = 13",
  "response": "Step 1: Subtract 5 from both sides: 2x = 8\nStep 2: Divide by 2: x = 4"
}
```

## 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `rlhf_type` | str | - | 设置为 `'opsd'` |
| `reason_first` | bool | False | 启用 reasoning phase |
| `fixed_teacher` | bool | False | 使用 base model 作为 teacher（需要 LoRA） |
| `use_ema_teacher` | bool | False | 使用 EMA 权重作为 teacher |
| `ema_decay` | float | 0.999 | EMA 衰减系数 |
| `lmbda` | float | 1.0 | On-policy 采样概率 |
| `beta` | float | 0.5 | JSD 的 β 参数 |
| `temperature` | float | 1.0 | Softmax 温度 |
| `max_completion_length` | int | 512 | 最大生成长度 |
| `max_reasoning_length` | int | 4096 | Teacher reasoning 最大生成长度 |
| `top_k_loss` | int | None | Top-k 过滤（仅 JSD loss） |
| `use_tinker_loss` | bool | False | Thinking Machines 风格 RL loss |
| `use_vllm` | bool | False | 启用 vLLM 加速 |
| `vllm_mode` | str | 'colocate' | vLLM 模式（colocate/server） |

## 文件清单

### 新增文件
- `swift/trainers/rlhf_trainer/opsd_trainer.py` (600+ 行)
- `swift/llm/dataset/data_collator.py` (210 行)
- `examples/train/opsd_example.py` (120 行)
- `OPSD_IMPLEMENTATION.md` (完整文档)
- `OPSD_WORK_SUMMARY.md` (本文件)

### 修改文件
- `swift/trainers/rlhf_trainer/__init__.py` (+2 行)
- `swift/trainers/__init__.py` (+3 行)
- `swift/trainers/trainer_factory.py` (+2 行)
- `swift/trainers/rlhf_arguments.py` (+50 行)

## 下一步工作

1. **测试验证**
   - 在实际数据集上测试 OPSD 训练
   - 验证 vLLM 集成是否正常工作
   - 测试不同 teacher 模式的效果

2. **性能优化**
   - 优化 vLLM 内存管理
   - 优化 data collator 性能
   - 添加更多 profiling

3. **功能完善**
   - 实现 off-policy 模式
   - 完善日志和监控
   - 添加更多配置选项

4. **文档完善**
   - 添加更多使用示例
   - 添加故障排查指南
   - 添加性能调优建议

## 参考资料

- OPSD 论文: "Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models" (arXiv:2601.18734)
- 原始实现: `$WORKDIR/OPSD/opsd_trainer.py`
- ms-swift 文档: https://github.com/modelscope/swift
- TRL 文档: https://huggingface.co/docs/trl
