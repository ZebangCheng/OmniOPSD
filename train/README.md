# Training Guide

This directory contains the Table 2 ablation code for OmniOPSD. The default training split uses MELD, MIntRec 2.0, and IEMOCAP. MC-EIU and MAFW are kept for OOD zero-shot evaluation only.

## Local Configuration

Create a local configuration file:

```bash
cp train/.env.template train/.env
```

Set machine-specific paths:

```bash
MODEL_BASE_DIR=/path/to/models
DATASET_BASE_DIR=/path/to/datasets
OUTPUT_BASE_DIR=/path/to/outputs
```

`train/.env` is ignored by Git and must not contain shared secrets.

## Expected Dataset Layout

```text
$DATASET_BASE_DIR/
  MELD/MELD_CC.csv
  MIntRec2.0/MIntRec2.0_CC.csv
  IEMOCAP/IEMOCAP_CC.csv
  MC-EIU/MC-EIU_CC.csv
  MAFW/MAFW_CC.csv
```

Each dataset folder should contain a `video/` subdirectory. If your local data uses different folder names, create symlinks outside the repository.

## Key Files

- `dataset/table2_common.py`: shared Table 2 dataset definitions.
- `dataset/dataset_emo_omni_full_sft.py`: SFT registration.
- `dataset/dataset_emo_omni_full_grpo.py`: GRPO/OPSD registration.
- `examples/train/grpo/plugin/plugin.py`: answer-accuracy and format rewards.
- `prompt.txt` and `prompt_config.json`: prompt assets.
- `script_train/`: SFT, GRPO, and OPSD launchers.
- `script_eval/`: Table 2 inference launchers.

## Training Commands

Install the local `ms-swift` fork from the repository root:

```bash
bash install.sh
```

Run the main Table 2 methods from `train/`:

```bash
bash script_train/Train_SFT.sh
bash script_train/Train_GRPO.sh
bash script_train/Train_OPSD_step2_7B_cold_200.sh
```

Override model, output, GPU, and logging settings with environment variables:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
MODEL_PATH="$MODEL_BASE_DIR/Qwen2.5-Omni-7B-Merged-cold-200" \
OUTPUT_DIR="$OUTPUT_BASE_DIR/opsd_table2_7b" \
REPORT_TO=none \
bash script_train/Train_OPSD_step2_7B_cold_200.sh
```

Use `REPORT_TO=wandb` only after exporting your own `WANDB_API_KEY`.

## Evaluation Commands

```bash
bash script_eval/run_eval_multi_gpu.sh \
  --dataset MELD \
  --model_path "$MODEL_BASE_DIR/Qwen2.5-Omni-3B" \
  --result_root "$OUTPUT_BASE_DIR/eval/table2" \
  --gpu_ids 0,1,2,3
```

Valid dataset names are `MELD`, `MIntRec2.0`, `IEMOCAP`, `MC-EIU-Intent-ZH`, `MC-EIU-Emotion-ZH`, `MAFW-Emotion-SL`, and `MAFW-Emotion-ML`.
