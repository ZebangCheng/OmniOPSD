#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from swift.llm import InferRequest, PtEngine, RequestConfig
from tqdm import tqdm

warnings.filterwarnings(
    "ignore",
    message=r"The video decoding and encoding capabilities of torchvision are deprecated.*",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r"PySoundFile failed. Trying audioread instead.*",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r"librosa\.core\.audio\.__audioread_load.*",
    category=FutureWarning,
)

TRAIN_DIR = Path(__file__).resolve().parents[1]
load_dotenv(TRAIN_DIR / ".env")

DATASET_BASE = os.getenv("DATASET_BASE_DIR")

LABELS = {
    "sentiment": ["Positive", "Negative", "Neutral"],
    "intent": [
        "Acknowledge", "Advise", "Agree", "Apologise", "Arrange",
        "Ask for help", "Asking for opinions", "Care", "Comfort",
        "Complain", "Confirm", "Criticize", "Doubt", "Emphasize",
        "Explain", "Flaunt", "Greet", "Inform", "Introduce",
        "Invite", "Joke", "Leave", "Oppose", "Plan", "Praise",
        "Prevent", "Refuse", "Taunt", "Thankn", "Warn",
    ],
    "iemocap_emotion": [
        "Anger", "Disgust", "Fear", "Happiness", "Excited",
        "Sadness", "Surprise", "Neutral", "Frustration", "Other",
    ],
    "mc_eiu_emotion": ["happy", "sad", "neutral", "anger", "surprise", "fear", "disgust"],
    "mc_eiu_intent": [
        "acknowledging", "agreeing", "consoling", "encouraging",
        "neutral", "questioning", "suggesting", "wishing",
    ],
    "mafw_emotion": [
        "anger", "anxiety", "contempt", "disappointment", "disgust",
        "fear", "happiness", "helplessness", "neutral", "sadness", "surprise",
    ],
}


DATASET_CONFIGS = {
    "MELD": {
        "csv_relpath": "MELD/MELD_CC.csv",
        "video_relroot": "MELD/video",
        "label_col": "Sentiment",
        "text_cols": ["text", "response", "Subtitle"],
        "mode_col": "mode",
        "filter_fn": lambda df: df[df["mode"].isin(["dev", "test"])],
        "task_name": "sentiment",
        "labels": LABELS["sentiment"],
    },
    "MIntRec2.0": {
        "csv_relpath": "MIntRec2.0/MIntRec2.0_CC.csv",
        "video_relroot": "MIntRec2.0/video",
        "label_col": "Label",
        "text_cols": ["Text", "Subtitle", "response"],
        "mode_col": "mode",
        "filter_fn": lambda df: df[df["mode"].isin(["dev", "test"])],
        "task_name": "intent",
        "labels": LABELS["intent"],
    },
    "IEMOCAP": {
        "csv_relpath": "IEMOCAP/IEMOCAP_CC.csv",
        "video_relroot": "IEMOCAP/video",
        "label_col": "official_label",
        "text_cols": ["text", "response", "Subtitle"],
        "mode_col": "session",
        "filter_fn": lambda df: df[df["session"] == "Session5"],
        "task_name": "emotion",
        "labels": LABELS["iemocap_emotion"],
    },
    "MC-EIU-Intent-ZH": {
        "csv_relpath": "MC-EIU/MC-EIU_CC.csv",
        "video_relroot": "MC-EIU/video",
        "label_col": "intent",
        "text_cols": ["Subtitle", "text", "response"],
        "mode_col": "mode",
        "filter_fn": lambda df: df[df["mode"] == "test"],
        "task_name": "intent",
        "labels": LABELS["mc_eiu_intent"],
    },
    "MC-EIU-Emotion-ZH": {
        "csv_relpath": "MC-EIU/MC-EIU_CC.csv",
        "video_relroot": "MC-EIU/video",
        "label_col": "emotion",
        "text_cols": ["Subtitle", "text", "response"],
        "mode_col": "mode",
        "filter_fn": lambda df: df[df["mode"] == "test"],
        "task_name": "emotion",
        "labels": LABELS["mc_eiu_emotion"],
    },
    "MAFW-Emotion-SL": {
        "csv_relpath": "MAFW/MAFW_CC.csv",
        "video_relroot": "MAFW/video",
        "label_col": "single_label",
        "text_cols": ["Subtitle", "text", "response"],
        "mode_col": "mode",
        "filter_fn": lambda df: df[df["mode"] == "test"],
        "task_name": "emotion",
        "labels": LABELS["mafw_emotion"],
    },
    "MAFW-Emotion-ML": {
        "csv_relpath": "MAFW/MAFW_CC.csv",
        "video_relroot": "MAFW/video",
        "label_col": "multi_label",
        "text_cols": ["Subtitle", "text", "response"],
        "mode_col": "mode",
        "filter_fn": lambda df: df[(df["mode"] == "test") & df["multi_label"].notna()],
        "task_name": "multi_emotion",
        "labels": LABELS["mafw_emotion"],
    },
}


def ensure_env_ready() -> None:
    if not DATASET_BASE:
        raise EnvironmentError("DATASET_BASE_DIR is not set in train/.env.")


def first_text(row: pd.Series, text_cols: list[str]) -> str:
    for column in text_cols:
        if column in row and pd.notna(row[column]) and str(row[column]).strip():
            return str(row[column]).strip()
    return ""


def load_test_data(dataset_name: str) -> tuple[pd.DataFrame, dict]:
    ensure_env_ready()
    if dataset_name not in DATASET_CONFIGS:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Choose from: {sorted(DATASET_CONFIGS)}")

    cfg = DATASET_CONFIGS[dataset_name]
    csv_path = Path(DATASET_BASE) / cfg["csv_relpath"]
    df = pd.read_csv(csv_path)
    df = cfg["filter_fn"](df).reset_index(drop=True)
    return df, cfg


def build_prompt(dataset_name: str, text: str, prompt_mode: str) -> str:
    cfg = DATASET_CONFIGS[dataset_name]
    labels = ", ".join(cfg["labels"])
    subtitle = f"The subtitle of this video is: {text}" if text else ""

    if prompt_mode == "only_label":
        prompt = (
            f"Given the visual, auditory, and spoken content in the video, "
            f"choose the most appropriate {cfg['task_name']} label from: {labels}. "
            f"Output only the label."
        )
    elif prompt_mode == "think":
        if cfg["task_name"] == "multi_emotion":
            prompt = (
                f"Choose one or more applicable emotions from: {labels}. "
                f"Explain your reasoning in <think></think> and write the applicable "
                f"emotion label(s) in <answer></answer>. Separate multiple labels with semicolons."
            )
        else:
            prompt = (
                f"Choose from: {labels}. Based on the person's expressions, vocal tone, "
                f"and spoken content, explain your reasoning in <think></think> and provide "
                f"the final {cfg['task_name']} label in <answer></answer>."
            )
    else:
        raise ValueError(f"Unsupported prompt_mode: {prompt_mode}")

    return f"{subtitle} {prompt}".strip()


def resolve_video_path(video_root: Path, row: pd.Series) -> str | None:
    video_name = row.get("video_name")
    if isinstance(video_name, str) and video_name.strip():
        candidate = video_root / video_name.strip()
        if candidate.exists():
            return str(candidate)

    video_id = row.get("video_id")
    if pd.notna(video_id):
        candidate = video_root / f"{video_id}.mp4"
        if candidate.exists():
            return str(candidate)
    return None


def make_engine(model_path: str, adapter_path: str | None, batch_size: int) -> PtEngine:
    kwargs = {
        "model_id_or_path": model_path,
        "max_batch_size": batch_size,
        "torch_dtype": torch.bfloat16,
    }
    if adapter_path:
        kwargs["adapters"] = [adapter_path]
    return PtEngine(**kwargs)


def load_processed_ids(output_path: Path) -> set[str]:
    processed = set()
    if not output_path.exists():
        return processed
    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "video_id" in item:
                processed.add(str(item["video_id"]))
    return processed


def run_worker(args: argparse.Namespace) -> None:
    cfg = DATASET_CONFIGS[args.dataset]
    video_root = Path(DATASET_BASE) / cfg["video_relroot"]
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.shard_csv).reset_index(drop=True)
    processed = load_processed_ids(output_path)
    engine = make_engine(args.model_path, args.adapter_path, args.batch_size)
    request_config = RequestConfig(max_tokens=args.max_tokens, temperature=args.temperature)

    system_prompt = (
        "You are an affective computing expert. Follow the requested output format exactly "
        "and do not infer missing modalities."
    )
    batch_requests = []
    batch_meta = []

    with output_path.open("a", encoding="utf-8") as writer:
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Evaluating {args.dataset}"):
            video_id = str(row["video_id"])
            if video_id in processed:
                continue

            video_path = resolve_video_path(video_root, row)
            if video_path is None:
                print(f"[WARN] Missing video for video_id={video_id}")
                continue

            text = first_text(row, cfg["text_cols"])
            label = row[cfg["label_col"]] if cfg["label_col"] else ""
            mode = row[cfg["mode_col"]] if cfg["mode_col"] else ""
            query = build_prompt(args.dataset, text, args.prompt_mode)

            batch_requests.append(
                InferRequest(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": query},
                    ],
                    videos=[video_path],
                    objects={"task": args.prompt_mode},
                )
            )
            batch_meta.append(
                {
                    "video_id": video_id,
                    "mode": "" if pd.isna(mode) else str(mode),
                    "label": "" if pd.isna(label) else str(label),
                    "video_path": video_path,
                    "query": query,
                }
            )

            if len(batch_requests) >= args.batch_size:
                _flush_batch(engine, request_config, batch_requests, batch_meta, writer)
                batch_requests, batch_meta = [], []

        if batch_requests:
            _flush_batch(engine, request_config, batch_requests, batch_meta, writer)

    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _flush_batch(engine: PtEngine, request_config: RequestConfig, requests: list, metadata: list, writer) -> None:
    responses = engine.infer(requests, request_config)
    for meta, response in zip(metadata, responses):
        item = dict(meta)
        item["response"] = response.choices[0].message.content
        writer.write(json.dumps(item, ensure_ascii=False) + "\n")
    writer.flush()


def run_launcher(args: argparse.Namespace) -> None:
    df, _ = load_test_data(args.dataset)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gpu_ids = [x.strip() for x in args.gpu_ids.split(",") if x.strip()]
    if not gpu_ids:
        raise ValueError("--gpu_ids must contain at least one GPU id.")

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"{args.dataset}_", dir=output_dir))
    try:
        shards = np.array_split(df, len(gpu_ids))
        procs = []
        worker_outputs = []
        for idx, (gpu_id, shard) in enumerate(zip(gpu_ids, shards)):
            shard_csv = tmp_dir / f"shard_{idx}.csv"
            shard_output = tmp_dir / f"worker_{idx}.jsonl"
            shard.to_csv(shard_csv, index=False)
            worker_outputs.append(shard_output)

            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--mode",
                "worker",
                "--dataset",
                args.dataset,
                "--model_path",
                args.model_path,
                "--output_path",
                str(shard_output),
                "--shard_csv",
                str(shard_csv),
                "--prompt_mode",
                args.prompt_mode,
                "--batch_size",
                str(args.batch_size),
                "--max_tokens",
                str(args.max_tokens),
                "--temperature",
                str(args.temperature),
            ]
            if args.adapter_path:
                cmd.extend(["--adapter_path", args.adapter_path])

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu_id
            procs.append(subprocess.Popen(cmd, env=env))

        return_codes = [p.wait() for p in procs]
        if any(code != 0 for code in return_codes):
            raise RuntimeError(f"At least one worker failed: {return_codes}")

        merged = output_dir / f"{args.dataset}_predictions.jsonl"
        with merged.open("w", encoding="utf-8") as out:
            for worker_output in worker_outputs:
                if worker_output.exists():
                    out.write(worker_output.read_text(encoding="utf-8"))
        print(f"[OK] Wrote merged predictions to {merged}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Table 2 affective benchmarks.")
    parser.add_argument("--mode", choices=["launcher", "worker"], default="launcher")
    parser.add_argument("--dataset", required=True, choices=sorted(DATASET_CONFIGS))
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--adapter_path", default="")
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--gpu_ids", default="")
    parser.add_argument("--prompt_mode", choices=["think", "only_label"], default="think")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--shard_csv", default="")
    parser.add_argument("--output_path", default="")
    return parser.parse_args()


def main() -> None:
    ensure_env_ready()
    args = parse_args()
    if args.mode == "worker":
        if not args.shard_csv or not args.output_path:
            raise ValueError("Worker mode requires --shard_csv and --output_path.")
        run_worker(args)
    else:
        if not args.output_dir or not args.gpu_ids:
            raise ValueError("Launcher mode requires --output_dir and --gpu_ids.")
        run_launcher(args)


if __name__ == "__main__":
    main()
