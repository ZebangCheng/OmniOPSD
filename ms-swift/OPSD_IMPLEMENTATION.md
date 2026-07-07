# OPSD Implementation in ms-swift

本文档说明如何将 OPSD (On-Policy Self-Distillation) 方案集成到 ms-swift 框架中。

## 概述

OPSD 是一种自蒸馏方法，单个模型同时充当 student 和 teacher：

- **Student**: 只看问题
- **Teacher**: 看问题 + 参考解答
- **核心思想**: 通过不同的上下文（prompt）而非不同的模型来实现知识蒸馏

## 与 GKD 的核心区别


| 特性            | GKD (原方案)             | OPSD (新方案)                      |
| --------------- | ------------------------ | ---------------------------------- |
| Teacher Model   | 独立的`teacher_model`    | 同一个`model`                      |
| Student 输入    | `model_inputs`           | `student_input_ids`（只有问题）    |
| Teacher 输入    | `model_inputs`（相同）   | `teacher_input_ids`（问题+参考解） |
| Data Collator   | `identity_data_collator` | `SelfDistillationDataCollator`     |
| Reasoning Phase | 无                       | 可选`reason_first` 模式            |
| Teacher 权重    | 固定外部模型             | fixed/EMA/dynamic 三种模式         |

## 创建的新文件

### 1. OPSDTrainer (`swift/trainers/rlhf_trainer/opsd_trainer.py`)

核心 trainer 类，实现 OPSD 训练逻辑。

**关键方法**:

- `__init__`: 初始化，不需要独立的 teacher model
- `generate_teacher_reasoning`: 生成 teacher 对参考解的分析（reason_first 模式）
- `generate_on_policy_outputs`: 生成 student 的 on-policy completions
- `compute_loss`: 计算 JSD loss 或 Tinker loss，student 和 teacher 使用不同的输入
- `training_step`: 完整的训练步骤，包含可选的 reasoning phase

**Loss 模式**:

```python
# 1. JSD loss (默认): 全词表 Jensen-Shannon 散度
loss = generalized_jsd_loss(student_logits, teacher_logits, ...)

# 2. Tinker loss (--use_tinker_loss): RL-style policy gradient，显存高效
# advantage = log π_teacher(x) - log π_student(x)
# loss = -E[advantage * log π_student(x)]
```

**Teacher 模式**:

```python
# 1. Dynamic teacher (默认): 同一套权重，不同 prompt
teacher_context = nullcontext()

# 2. Fixed teacher: 使用 base model（禁用 LoRA adapter）
teacher_context = model.disable_adapter()

# 3. EMA teacher: 使用 EMA 权重
teacher_context = self._ema_teacher_context(model)
```

### 2. SelfDistillationDataCollator (`swift/llm/dataset/data_collator.py`)

数据整理器，构建 student 和 teacher 的不同 prompt。

**输入字段**:

- `problem`: 问题描述
- `solution`: 参考解答

**输出字段**:

- `student_prompts`: Student 输入（只有问题）
- `teacher_prompts`: Teacher 输入（问题+参考解+transition）
- `teacher_reasoning_prompts`: Teacher 分析 prompt（reason_first 模式）
- `teacher_transition_tokens`: 过渡文本（reason_first 模式）

### 3. OPSDConfig (`swift/trainers/rlhf_arguments.py`)

配置类，定义 OPSD 特有的参数。

**新增参数**:

```python
reason_first: bool = False          # 启用 reasoning phase
fixed_teacher: bool = False         # 使用 base model 作为 teacher
use_ema_teacher: bool = False       # 使用 EMA 权重作为 teacher
ema_decay: float = 0.999           # EMA 衰减系数
max_reasoning_length: int = 4096   # teacher reasoning 最大生成长度
top_k_loss: Optional[int] = None   # top-k 过滤（仅 JSD loss）
use_tinker_loss: bool = False      # 使用 Thinking Machines 风格 loss
```

### 4. 使用示例 (`examples/train/opsd_example.py`)

展示三种使用场景的示例脚本。

## 修改的文件

### 1. `swift/trainers/rlhf_trainer/__init__.py`

```python
# 添加导入
from .opsd_trainer import OPSDTrainer

# 添加到 _import_structure
'opsd_trainer': ['OPSDTrainer'],
```

### 2. `swift/trainers/__init__.py`

```python
# TYPE_CHECKING 块中添加
from .rlhf_trainer import (..., OPSDTrainer)
from .rlhf_arguments import (..., OPSDConfig)

# _import_structure 中添加
'rlhf_trainer': [..., 'OPSDTrainer'],
'rlhf_arguments': [..., 'OPSDConfig'],
```

### 3. `swift/trainers/trainer_factory.py`

```python
TRAINER_MAPPING = {
    ...
    'opsd': 'swift.trainers.OPSDTrainer',
}

TRAINING_ARGS_MAPPING = {
    ...
    'opsd': 'swift.trainers.OPSDConfig',
}
```

## 使用方法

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
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --learning_rate 2e-4 \
  --output_dir output/opsd
```

### 启用 reason_first 模式

```bash
swift rlhf \
  --rlhf_type opsd \
  --reason_first true \
  --fixed_teacher true \
  --model Qwen/Qwen2.5-7B-Instruct \
  --dataset your_math_dataset \
  --train_type lora \
  --lora_rank 64 \
  --lora_alpha 128 \
  --output_dir output/opsd_reason_first
```

### 使用 EMA teacher

```bash
swift rlhf \
  --rlhf_type opsd \
  --use_ema_teacher true \
  --ema_decay 0.999 \
  --model Qwen/Qwen2.5-7B-Instruct \
  --dataset your_math_dataset \
  --output_dir output/opsd_ema
```

### 使用 vLLM 加速

```bash
# Colocate 模式（推荐）
swift rlhf \
  --rlhf_type opsd \
  --use_vllm true \
  --vllm_mode colocate \
  --model Qwen/Qwen2.5-7B-Instruct \
  --dataset your_math_dataset \
  --train_type lora \
  --lora_rank 64 \
  --lora_alpha 128 \
  --output_dir output/opsd_vllm

# Server 模式
# 1. 先启动 vLLM server
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000

# 2. 运行训练
swift rlhf \
  --rlhf_type opsd \
  --use_vllm true \
  --vllm_mode server \
  --vllm_server_url http://localhost:8000 \
  --model Qwen/Qwen2.5-7B-Instruct \
  --dataset your_math_dataset \
  --output_dir output/opsd_vllm_server
```

### Python API

```python
from swift.llm import sft_main, RLHFArguments

args = RLHFArguments(
    model='Qwen/Qwen2.5-7B-Instruct',
    dataset='your_math_dataset',

    # OPSD 设置
    rlhf_type='opsd',
    reason_first=True,
    fixed_teacher=True,

    # LoRA 设置
    train_type='lora',
    lora_rank=64,
    lora_alpha=128,

    # 训练参数
    lmbda=1.0,
    beta=0.5,
    temperature=1.0,
    max_completion_length=2048,

    num_train_epochs=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,

    output_dir='output/opsd',
)

sft_main(args)
```

## 数据集格式

数据集需要包含以下字段：

```json
{
  "problem": "Solve for x: 2x + 5 = 13",
  "solution": "Step 1: Subtract 5 from both sides: 2x = 8\nStep 2: Divide by 2: x = 4"
}
```

或者使用 ms-swift 的标准格式：

```json
{
  "query": "Solve for x: 2x + 5 = 13",
  "response": "Step 1: Subtract 5 from both sides: 2x = 8\nStep 2: Divide by 2: x = 4"
}
```

## reason_first 模式详解

当 `reason_first=True` 时，训练分为两个阶段：

### Phase 1: Reasoning Phase

Teacher 生成对参考解的分析：

**输入 prompt**:

```
Problem: {problem}

Here is a correct reasoning to this problem:
=== Reference Reasoning Start ===
{solution}
=== Reference Reasoning End ===

The reference reasoning above arrives at the correct answer.
Please analyze this solution and explain the key reasoning steps
and problem-solving strategies employed. Do NOT use <think> tags.
Do NOT derive your own solution. Simply analyze and explain the
reference solution provided above.
```

**输出**: Teacher 生成的分析文本

### Phase 2: Generation Phase

拼接完整的 teacher prompt：

```
[reasoning_prompt][teacher_reasoning][transition_prompt]
```

其中 `transition_prompt`:

```
After understanding the reference solution and the rationale
behind each step, now articulate your own step-by-step reasoning
that derives the same final answer to the problem below:
```

然后 student 生成 completion，计算 JSD loss。

## compute_loss 详解

```python
def compute_loss(self, model, inputs, ...):
    # 1. Student forward: 只看问题
    outputs_student = model(
        input_ids=inputs["student_input_ids"],
        attention_mask=inputs["student_attention_mask"],
    )
    student_logits = outputs_student.logits[:, student_prompt_len - 1 : -1, :]

    # 2. Teacher forward: 看问题+参考解（同一个 model，no_grad）
    with torch.no_grad(), teacher_context:
        outputs_teacher = model(
            input_ids=inputs["teacher_input_ids"],
            attention_mask=inputs["teacher_attention_mask"],
        )
        teacher_logits = outputs_teacher.logits[:, teacher_prompt_len - 1 : -1, :]

    # 3. 计算 loss（两种模式）
    if use_tinker_loss:
        # Thinking Machines RL-style policy gradient
        advantage = (log π_teacher - log π_student).detach()
        loss = -(advantage * log π_student).mean()
    else:
        # JSD loss（支持 top_k 过滤）
        loss = self.generalized_jsd_loss(
            student_logits, teacher_logits,
            labels=labels, beta=self.beta,
            temperature=self.temperature,
            top_k=self.args.top_k_loss,
        )

    return loss
```

**关键点**:

- Student 和 teacher 使用**同一个 model**
- 但输入的 `input_ids` 不同（不同的 prompt）
- Logits 切片 `[prompt_len - 1 : -1]` 对齐 generation tokens
- Teacher forward 在 `no_grad` 下进行

## JSD Loss 公式

```
M = β * P_teacher + (1 - β) * P_student
Loss = β * KL(M || P_teacher) + (1 - β) * KL(M || P_student)
```

其中：

- `β` (beta): teacher/student 权重平衡参数
- `M`: 混合分布
- `KL`: KL 散度

## 参数说明


| 参数                    | 类型  | 默认值 | 说明                                      |
| ----------------------- | ----- | ------ | ----------------------------------------- |
| `rlhf_type`             | str   | -      | 设置为`'opsd'`                            |
| `reason_first`          | bool  | False  | 启用 reasoning phase                      |
| `fixed_teacher`         | bool  | False  | 使用 base model 作为 teacher（需要 LoRA） |
| `use_ema_teacher`       | bool  | False  | 使用 EMA 权重作为 teacher                 |
| `ema_decay`             | float | 0.999  | EMA 衰减系数                              |
| `lmbda`                 | float | 1.0    | On-policy 采样概率                        |
| `beta`                  | float | 0.5    | JSD 的 β 参数                            |
| `temperature`           | float | 1.0    | Softmax 温度                              |
| `max_completion_length` | int   | 512    | 最大生成长度                              |
| `max_reasoning_length`  | int   | 4096   | Teacher reasoning 最大生成长度            |
| `top_k_loss`            | int   | None   | Top-k 过滤（仅 JSD loss）                |
| `use_tinker_loss`       | bool  | False  | 使用 Thinking Machines 风格 loss          |

## vLLM 集成

OPSD trainer 已支持 vLLM 加速生成（实验性功能）。

### 使用方法

```bash
swift rlhf \
  --rlhf_type opsd \
  --use_vllm true \
  --vllm_mode colocate \
  --model Qwen/Qwen2.5-7B-Instruct \
  --dataset your_math_dataset \
  --output_dir output/opsd_vllm
```

### vLLM 模式

- **colocate 模式** (`--vllm_mode colocate`): vLLM 引擎与训练在同一 GPU 上运行

  - 适合单机多卡训练
  - 自动管理 GPU 内存（训练时 offload vLLM，生成时 offload 训练模型）
- **server 模式** (`--vllm_mode server`): vLLM 作为独立服务运行

  - 适合分布式训练
  - 需要单独启动 vLLM server

### 实现细节

`_generate_with_vllm` 方法的工作流程：

1. **解码 student prompts**: 使用 `skip_special_tokens=True` 得到干净文本
2. **清理 padding**: 移除 padding token 文本
3. **直接调用 vLLM**: 将文本 prompts 直接传给 `vllm_client.generate(prompts=...)`，不包装 messages 格式
4. **分布式同步**: 使用 `gather_object`/`broadcast_object_list` 跨进程同步
5. **重新 tokenize**: 将完整序列（prompt + completion）tokenize 为 tensor

vLLM 会在每个 gradient accumulation 边界自动同步最新的模型权重。

### 注意事项

1. **无 message 包装**: vLLM 路径直接传纯文本 prompts，避免重复套模板
2. **skip_special_tokens=True**: 解码时去除 special tokens，与原始 OPSD 一致
3. **内存管理**: colocate 模式下，训练和推理会交替使用 GPU 内存，需要足够的显存

## 待完成功能

1. **Off-policy 模式**: 使用 dataset 中预生成的 response
2. **完整日志**: completions table 等监控功能
3. **集成测试**: 与 ms-swift 其他组件的兼容性测试

## 集成完成状态 (2026-03-18)

### ✅ 已完成

1. **CLI 参数注册**
   - 在 `swift/llm/argument/rlhf_args.py` 中添加 `'opsd'` 到 `rlhf_type` 的 `Literal` 类型
   - 添加 OPSD 特有参数：`reason_first`, `fixed_teacher`, `use_ema_teacher`, `ema_decay`, `max_reasoning_length`, `top_k_loss`, `use_tinker_loss`
   - 添加 `_check_opsd()` 验证方法

2. **模板 Mode 配置**
   - 在 `swift/llm/train/rlhf.py` 的 `_prepare_template()` 中添加 `'opsd': 'train'` 到 `mode_mapping`
   - 使 OPSD 使用 `'train'` mode，避免检查 `rejected` 字段（与 GKD/GRPO 一致）

3. **数据集注册**
   - 在 `swift/llm/dataset/data/dataset_info.json` 中注册 `open-r1/OpenThoughts-114k-math`
   - 列映射：`"problem": "query", "solution": "response"`
   - 标签：`["gkd", "opsd", "math", "🔥"]`

4. **Data Collator 修复**
   - 修改 `opsd_trainer.py` 的初始化顺序
   - 先调用 `super().__init__()` 获取 `self.processing_class`
   - 再创建 `SelfDistillationDataCollator`，解决 tokenizer 为 None 的问题

5. **训练脚本**
   - 创建三个 reason_first 训练脚本：
     - `run_opsd_reason_first_dynamic.sh` - Dynamic Teacher
     - `run_opsd_reason_first_fixed.sh` - Fixed Teacher
     - `run_opsd_reason_first_ema.sh` - EMA Teacher
   - 统一参数：`beta=0.5`, `lmbda=1.0`, `temperature=1.2`

### 🔧 关键修复

1. **参数识别问题**
   - 问题：`--rlhf_type opsd` 报错 "invalid choice"
   - 解决：在 `rlhf_args.py` 中添加 `'opsd'` 到 `Literal` 类型

2. **数据格式问题**
   - 问题：`ValueError: inputs.rejected is None`
   - 解决：设置 OPSD 使用 `'train'` mode 而非 `'rlhf'` mode

3. **Tokenizer 初始化问题**
   - 问题：`AttributeError: 'NoneType' object has no attribute 'padding_side'`
   - 解决：调整初始化顺序，从父类获取 `processing_class`

4. **transformers 5.x 兼容性**
   - 问题：`AttributeError: 'OPSDTrainer' object has no attribute '_nested_gather'`
   - 解决：在 OPSDTrainer 中添加 `_nested_gather` 兼容方法

### 🔧 逻辑对齐修复 (2026-03-19)

基于与原始 OPSD (`$WORKDIR/OPSD`) 的逐行对比检查，修复以下问题：

1. **P1: reason_first transition 缺少关键指令**
   - 问题：teacher transition 后缺少 `"Please reason step by step, and put your final answer within \boxed{}"`
   - 修复：在 `data_collator.py` 的 transition_text 中补充完整指令

2. **P1: teacher reasoning 复用 student generation_config**
   - 问题：`generate_teacher_reasoning()` 使用 `self.generation_config`，导致 teacher reasoning 和 student completion 共用配置
   - 修复：添加独立的 `self.reasoning_generation_config`，支持 `max_reasoning_length` 参数（默认 4096）

3. **P1: vLLM 路径重复套模板**
   - 问题：已套模板的 prompt 被包装成 messages 结构，导致双重模板化
   - 修复：使用 `skip_special_tokens=True` 解码干净文本，直接传给 `vllm_client.generate(prompts=...)`

4. **P2: 缺少 top_k_loss 功能**
   - 问题：`generalized_jsd_loss` 不支持 top-k 过滤
   - 修复：添加 `top_k` 参数，按 teacher 分布 top-k 过滤后再计算 JSD

5. **P2: 缺少 Thinking Machines tinker loss**
   - 问题：仅支持 JSD loss，缺少 RL-style policy gradient loss
   - 修复：在 `compute_loss` 中添加 tinker loss 分支，通过 `--use_tinker_loss` 启用

6. **P3: teacher prompt 多余 "Problem:" 前缀**
   - 问题：非 reason_first 模式使用 `"Problem: {problem}"` 而非原始的 `"{problem}"`
   - 修复：移除多余前缀，与原始实现对齐

### 📝 文档更新

- 更新 `OPSD_IMPLEMENTATION.md` 记录集成状态
- 更新 `CLAUDE.md` 添加 OPSD 相关说明

### ⏳ 待测试

1. **实际训练运行**: 需要完整运行训练脚本验证所有功能
2. **vLLM 集成**: 需要测试 vLLM 加速是否正常工作
3. **三种 Teacher 模式**: 验证 dynamic/fixed/EMA 三种模式的正确性
4. **reason_first 模式**: 验证两阶段训练流程

## 文件清单

### 新增文件

- `swift/trainers/rlhf_trainer/opsd_trainer.py` (550 行)
- `swift/llm/dataset/data_collator.py` (210 行)
- `examples/train/opsd_example.py` (120 行)

### 修改文件

- `swift/trainers/rlhf_trainer/__init__.py` (+2 行)
- `swift/trainers/__init__.py` (+3 行)
- `swift/trainers/trainer_factory.py` (+2 行)
- `swift/trainers/rlhf_arguments.py` (+45 行)

## 参考

- OPSD 论文: "Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models" (arXiv:2601.18734)
- 原始实现: `$WORKDIR/OPSD/opsd_trainer.py`
