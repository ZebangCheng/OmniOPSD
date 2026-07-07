# Evaluation Scripts

This directory contains inference wrappers for the Table 2 ablation datasets.

## Files

- `eval_dataset_multi_gpu.py`: shards one dataset across GPU workers and merges predictions.
- `run_eval_multi_gpu.sh`: shell wrapper for multi-GPU evaluation.
- `run_eval_safe.sh`: wrapper with memory diagnostics around one evaluation run.

## Dataset Names

Use these names with `--dataset`:

```text
MELD
MIntRec2.0
IEMOCAP
MC-EIU-Intent-ZH
MC-EIU-Emotion-ZH
MAFW-Emotion-SL
MAFW-Emotion-ML
```

## Example

Run from `train/`:

```bash
bash script_eval/run_eval_multi_gpu.sh \
  --dataset MELD \
  --model_path "$MODEL_BASE_DIR/Qwen2.5-Omni-3B" \
  --result_root "$OUTPUT_BASE_DIR/eval/table2" \
  --gpu_ids 0,1,2,3 \
  --prompt_mode think \
  --batch_size 1
```

To evaluate an adapter checkpoint, add:

```bash
--adapter_path "$OUTPUT_BASE_DIR/opsd_table2/checkpoint-3000"
```
