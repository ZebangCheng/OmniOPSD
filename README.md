# OmniOPSD

This repository contains the public training code for **Rationale-Privileged On-Policy Self-Distillation** used in the paper's Table 2 ablation study: in-domain training on MELD, MIntRec 2.0, and IEMOCAP, with OOD zero-shot evaluation on MC-EIU and MAFW.

The release is intentionally scoped to the ablation code. Main benchmark tooling, private evaluation scripts, generated logs, and result files are not included.

## Highlights

- OPSD trainer support through the included `ms-swift` fork.
- SFT, GRPO, and OPSD launchers for Table 2 ablations.
- Dataset registration for MELD, MIntRec 2.0, IEMOCAP, MC-EIU, and MAFW.
- Lightweight multi-GPU inference wrappers for Table 2 evaluation columns.

## Repository Layout

```text
ms-swift/                  # Customized ms-swift fork with OPSD trainer support
train/
  dataset/                 # Table 2 dataset registration and preprocessing
  examples/train/grpo/     # Reward plugin used by GRPO/OPSD
  script_train/            # SFT, GRPO, and OPSD launch scripts
  script_eval/             # Table 2 evaluation wrappers
  .env.template            # Local path configuration template
AGENTS.md                  # Contributor guide
install.sh                 # Editable install helper for ms-swift
```

## Setup

Create a Python environment compatible with Qwen2.5-Omni and install the local framework fork:

```bash
conda activate omniopsd
bash install.sh
cp train/.env.template train/.env
```

Edit `train/.env`:

```bash
MODEL_BASE_DIR=/path/to/models
DATASET_BASE_DIR=/path/to/datasets
OUTPUT_BASE_DIR=/path/to/outputs
```

Expected dataset layout:

```text
$DATASET_BASE_DIR/
  MELD/MELD_CC.csv
  MIntRec2.0/MIntRec2.0_CC.csv
  IEMOCAP/IEMOCAP_CC.csv
  MC-EIU/MC-EIU_CC.csv
  MAFW/MAFW_CC.csv
```

Each dataset folder should contain a `video/` subdirectory.

## Training

Run Table 2 training from `train/`:

```bash
bash script_train/Train_SFT.sh
bash script_train/Train_GRPO.sh
bash script_train/Train_OPSD_step2_7B_cold_200.sh
```

Override paths and logging with environment variables:

```bash
MODEL_PATH="$MODEL_BASE_DIR/Qwen2.5-Omni-7B-Merged-cold-200" \
OUTPUT_DIR="$OUTPUT_BASE_DIR/opsd_table2" \
REPORT_TO=none \
bash script_train/Train_OPSD_step2_7B_cold_200.sh
```

## Evaluation

Evaluate in-domain and OOD columns with:

```bash
for ds in MELD MIntRec2.0 IEMOCAP MC-EIU-Intent-ZH MC-EIU-Emotion-ZH MAFW-Emotion-SL MAFW-Emotion-ML; do
  bash script_eval/run_eval_multi_gpu.sh \
    --dataset "$ds" \
    --model_path "$MODEL_BASE_DIR/Qwen2.5-Omni-3B" \
    --result_root "$OUTPUT_BASE_DIR/eval/table2" \
    --gpu_ids 0,1,2,3
done
```

Generated checkpoints, predictions, logs, W&B runs, and local `.env` files are ignored by Git.

## Citation

If you use this code, please cite the OmniOPSD paper. A BibTeX entry will be added after publication.

## License

This repository includes a customized fork of `ms-swift`; see `ms-swift/LICENSE` for the framework license. Additional project-specific licensing information will be provided with the public release.
