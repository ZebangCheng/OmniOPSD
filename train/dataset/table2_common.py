import json
import os
import random
import warnings
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from swift.llm import DatasetMeta, ResponsePreprocessor, register_dataset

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

TRAIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(TRAIN_DIR, ".env"))

DATASET_BASE = os.getenv("DATASET_BASE_DIR")
if not DATASET_BASE:
    raise ValueError("Set DATASET_BASE_DIR in train/.env before loading Table 2 datasets.")


TABLE2_DATASETS = {
    "MELD": {
        "folder": "MELD",
        "csv": "MELD_CC.csv",
        "train_filter": lambda row: row.get("mode") == "train",
        "task": "think_sentiment",
        "text_cols": ["response", "text", "Subtitle"],
        "label_col": "Sentiment",
        "cot_col": "gpt-4o-mini_Sentiment",
    },
    "MIntRec2.0": {
        "folder": "MIntRec2.0",
        "csv": "MIntRec2.0_CC.csv",
        "train_filter": lambda row: row.get("mode") == "train",
        "task": "think_intent",
        "text_cols": ["response", "Text", "Subtitle"],
        "label_col": "Label",
        "cot_col": "gpt-4o-mini_Intent",
    },
    "IEMOCAP": {
        "folder": "IEMOCAP",
        "csv": "IEMOCAP_CC.csv",
        "train_filter": lambda row: row.get("session") in {"Session1", "Session2", "Session3", "Session4"},
        "task": "think_emotion",
        "text_cols": ["response", "text", "Subtitle"],
        "label_col": "official_label",
        "cot_col": "gpt-4o-mini",
    },
    "MC-EIU": {
        "folder": "MC-EIU",
        "csv": "MC-EIU_CC.csv",
        "train_filter": lambda row: row.get("mode") == "train",
        "tasks": [
            {
                "task": "think_intent",
                "label_col": "intent",
                "cot_col": "gpt-4o-mini_intent",
            },
            {
                "task": "think_emotion",
                "label_col": "emotion",
                "cot_col": "gpt-4o-mini_emotion",
            },
        ],
        "text_cols": ["Subtitle", "text", "response"],
    },
    "MAFW": {
        "folder": "MAFW",
        "csv": "MAFW_CC.csv",
        "train_filter": lambda row: row.get("mode") == "train",
        "text_cols": ["Subtitle", "text", "response"],
        "single_task": {
            "task": "think_emotion",
            "label_col": "single_label",
            "cot_col": "gpt-4o-mini_Single",
        },
        "multi_task": {
            "task": "think_multi_emotion",
            "label_col": "multi_label",
            "cot_col": "gpt-4o-mini_Multi",
        },
    },
}


def _safe_str(value: Any) -> str:
    try:
        import pandas as pd

        if pd.isna(value):
            return ""
    except Exception:
        pass
    return "" if value is None else str(value)


def _first_text(row: Dict[str, Any], columns: list[str]) -> str:
    for column in columns:
        text = _safe_str(row.get(column, "")).strip()
        if text:
            return text
    return ""


def _video_path(vis_root: str, row: Dict[str, Any]) -> str:
    video_name = _safe_str(row.get("video_name", "")).strip()
    if video_name:
        return os.path.join(vis_root, video_name)
    return os.path.join(vis_root, f"{row['video_id']}.mp4")


class Table2Preprocessor(ResponsePreprocessor):
    def __init__(
        self,
        dataset_name: str,
        vis_root: str,
        prompt_config: str,
        output_field: str,
        include_cot: bool = True,
    ):
        super().__init__(columns=None, dataset_sample=None, random_state=42, traceback_limit=10)
        self.dataset_name = dataset_name
        self.vis_root = vis_root
        self.output_field = output_field
        self.include_cot = include_cot

        config_path = prompt_config
        if not os.path.isabs(config_path):
            config_path = os.path.join(TRAIN_DIR, config_path)
        with open(config_path, "r", encoding="utf-8") as f:
            self.prompt_config = json.load(f)

    def _select_task(self, cfg: Dict[str, Any], row: Dict[str, Any]) -> Dict[str, str]:
        if "tasks" in cfg:
            return random.choice(cfg["tasks"])
        if "single_task" in cfg:
            multi_label = _safe_str(row.get("multi_label", "")).strip()
            if multi_label:
                return random.choice([cfg["single_task"], cfg["multi_task"]])
            return cfg["single_task"]
        return {
            "task": cfg["task"],
            "label_col": cfg["label_col"],
            "cot_col": cfg["cot_col"],
        }

    def _generate_prompt(self, task: str, modality_condition: str = "full", n: int = 10) -> str:
        if task not in self.prompt_config:
            raise ValueError(f"Task '{task}' not found in prompt_config.json.")

        candidates = []
        for template_obj in self.prompt_config[task]:
            modality_phrase = template_obj["modalities"].get(modality_condition)
            answers = template_obj["answers"].get(self.dataset_name)
            if modality_phrase is None or answers is None:
                continue

            shuffled_answers = list(answers)
            random.shuffle(shuffled_answers)
            candidates.append(
                template_obj["template"].format(
                    modalities=modality_phrase,
                    answers=", ".join(shuffled_answers),
                )
            )
            if len(candidates) >= n:
                break

        if not candidates:
            raise ValueError(
                f"No prompt template for task='{task}', dataset='{self.dataset_name}', "
                f"modality='full'."
            )
        return random.choice(candidates)

    def preprocess(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        cfg = TABLE2_DATASETS[self.dataset_name]
        if not cfg["train_filter"](row):
            return None

        task_cfg = self._select_task(cfg, row)
        text = _first_text(row, cfg["text_cols"])
        label = _safe_str(row.get(task_cfg["label_col"], "")).strip()
        if not label:
            return None

        if task_cfg["task"] == "think_multi_emotion":
            label = label.replace(",", ";")

        cot = _safe_str(row.get(task_cfg["cot_col"], "")).strip()
        prompt = self._generate_prompt(task_cfg["task"])
        subtitle = f"The subtitle of this video is: {text}" if text else ""
        query = f"{subtitle} {prompt}".strip()

        if self.include_cot:
            target = f"<think>{cot}</think><answer>{label}</answer>"
        else:
            target = f"<answer>{label}</answer>"

        item = {
            "query": query,
            self.output_field: target,
            "task": "think",
            "videos": [_video_path(self.vis_root, row)],
            "video_id": row["video_id"],
        }
        return super().preprocess(item)


def register_table2_datasets(output_field: str, include_cot: bool = True, register_ood: bool = True) -> None:
    dataset_names = ["MELD", "MIntRec2.0", "IEMOCAP"]
    if register_ood:
        dataset_names.extend(["MC-EIU", "MAFW"])

    for name in dataset_names:
        cfg = TABLE2_DATASETS[name]
        register_dataset(
            DatasetMeta(
                dataset_name=name,
                dataset_path=os.path.join(DATASET_BASE, cfg["folder"], cfg["csv"]),
                preprocess_func=Table2Preprocessor(
                    dataset_name=name,
                    vis_root=os.path.join(DATASET_BASE, cfg["folder"], "video"),
                    prompt_config="prompt_config.json",
                    output_field=output_field,
                    include_cot=include_cot,
                ),
            )
        )
