import os
import tarfile
import argparse
from pathlib import Path
import pandas as pd
from huggingface_hub import snapshot_download

from dotenv import load_dotenv

load_dotenv()
def get_token() -> str:
    """
    Prefer HF_TOKEN env var; if not found, prompt user.
    """
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        return token
    # 交互输入（不会回显）
    try:
        import getpass
        return getpass.getpass("Paste Hugging Face token (input hidden): ").strip()
    except Exception:
        return input("Paste Hugging Face token: ").strip()


def download_repo(token: str, repo_id: str, repo_type: str, download_dir: Path) -> Path:
    download_dir.mkdir(parents=True, exist_ok=True)
    local_dir = snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        token=token,
        local_dir=str(download_dir),
        local_dir_use_symlinks=False,  # Windows 上建议 False，避免符号链接权限问题
        resume_download=True,
    )
    return Path(local_dir)


def extract_all_tars(repo_dir: Path, extract_dir: Path, force_reextract: bool) -> None:
    shards_dir = repo_dir / "shards"
    if not shards_dir.exists():
        raise FileNotFoundError(f"Missing shards dir: {shards_dir}")

    tar_files = sorted(shards_dir.glob("*.tar"))
    if not tar_files:
        raise FileNotFoundError(f"No .tar files found in: {shards_dir}")

    if force_reextract and extract_dir.exists():
        # 谨慎：删除之前解压内容
        import shutil
        shutil.rmtree(extract_dir)

    extract_dir.mkdir(parents=True, exist_ok=True)

    # 简单的“已解压标记”：如果视频文件已存在且不强制，就跳过
    marker = extract_dir / ".extracted_ok"
    if marker.exists() and not force_reextract:
        print(f"[SKIP] Already extracted (marker found): {extract_dir}")
        return

    print(f"[INFO] Extracting {len(tar_files)} tar(s) to: {extract_dir}")
    for tf in tar_files:
        print(f"  - Extracting: {tf.name}")
        with tarfile.open(tf, "r") as tar:
            tar.extractall(path=extract_dir)

    marker.write_text("ok", encoding="utf-8")
    print("[OK] Extraction done.")


def find_split_csvs(repo_dir: Path, candidates: list) -> list:
    existing = []
    for name in candidates:
        p = repo_dir / name
        if p.exists():
            existing.append(p)
    return existing


def check_videos(repo_dir: Path, extract_dir: Path, candidates: list) -> None:
    csv_paths = find_split_csvs(repo_dir, candidates)
    if not csv_paths:
        raise FileNotFoundError(f"No split csv found in repo dir: {repo_dir}")

    print(f"[INFO] Found split csv(s): {[p.name for p in csv_paths]}")
    total_missing = 0
    total_rows = 0

    for csv_path in csv_paths:
        df = pd.read_csv(csv_path)
        if "video_name" not in df.columns:
            raise ValueError(f"{csv_path.name} missing required column: video_name")

        # 逐行检查
        missing = []
        for vn in df["video_name"].astype(str):
            vp = extract_dir / vn
            if not vp.exists():
                missing.append(vn)

        total_rows += len(df)
        total_missing += len(missing)

        print(f"\n=== {csv_path.name} ===")
        print(f"Rows: {len(df)}")
        print(f"Missing videos: {len(missing)}")

        if missing:
            print("WARNING examples (first 20):")
            for x in missing[:20]:
                print("  ", x)

    print("\n========== OVERALL ==========")
    print(f"Total rows checked: {total_rows}")
    print(f"Total missing videos: {total_missing}")
    if total_missing == 0:
        print("[PASS] All referenced videos exist.")
    else:
        print("[FAIL] Some referenced videos are missing.")


def parse_args():
    parser = argparse.ArgumentParser(description="Download, extract, and verify a Hugging Face dataset.")
    
    parser.add_argument(
        "--repo_id", 
        type=str, 
        default="your-hf-org/MIntRec2.0", 
        help="Hugging Face dataset repository ID"
    )
    parser.add_argument(
        "--repo_type", 
        type=str, 
        default="dataset", 
        help="Type of the Hugging Face repository"
    )
    parser.add_argument(
        "--download_dir", 
        type=str, 
        default=None, 
        help="Local directory to download the dataset to"
    )
    parser.add_argument(
        "--extract_dir", 
        type=str, 
        default=None, 
        help="Directory to extract videos to. Defaults to <download_dir>/video"
    )
    parser.add_argument(
        "--force_reextract", 
        action="store_true", 
        help="If set, deletes the existing extract_dir and re-extracts the archives"
    )
    parser.add_argument(
        "--split_csv_candidates", 
        nargs="+", 
        default=["train.csv", "dev.csv", "valid.csv", "val.csv", "test.csv"], 
        help="List of possible CSV split files (space-separated)"
    )

    return parser.parse_args()


# def main():
#     args = parse_args()
    
#     # repo_id format: "organization/dataset", for example "your-hf-org/MELD"
#     # 通过 split('/') 取最后一部分作为文件夹名
#     if not args.repo_id:
#         raise ValueError("必须提供 --repo_id 才能确定要下载的数据集！")
        
#     dataset_name = args.repo_id.split('/')[-1] 

#     # 路径决策逻辑
#     if args.download_dir:
#         # 1. 在命令行明确指定了完整路径，优先使用
#         download_dir = Path(args.download_dir)
#     else:
#         # 2. 否则，去 .env 里找基础路径
#         dataset_base = os.getenv("DATASET_BASE_DIR")
#         if not dataset_base:
#             raise ValueError(
#                 "缺少下载路径！请在运行命令时指定 --download_dir，"
#                 "或在项目的 .env 文件中配置 DATASET_BASE_DIR。"
#             )
#         # 将基础路径和动态获取的数据集名称拼接起来
#         download_dir = Path(dataset_base) / dataset_name
#     # ===================================

#     # 处理解压路径
#     # 假设 parse_args 里有 extract_dir。如果没传，默认放到 dataset_name/video 下
#     extract_dir = Path(args.extract_dir) if args.extract_dir else download_dir / "video"

#     token = get_token()
#     if not token:
#         raise RuntimeError("No token provided. Set HF_TOKEN env var or paste token when prompted.")

#     print(f"[STEP 1] Downloading dataset '{args.repo_id}' from Hugging Face to {download_dir}...")
#     repo_dir = download_repo(token, args.repo_id, args.repo_type, download_dir)
#     print(f"[OK] Downloaded to: {repo_dir}")

#     print("[STEP 2] Extracting tar shards...")
#     extract_all_tars(repo_dir, extract_dir, args.force_reextract)

#     print("[STEP 3] Checking videos exist for split csv(s)...")
#     check_videos(repo_dir, extract_dir, args.split_csv_candidates)

def main():
    args = parse_args()

    if args.download_dir:
        download_dir = Path(args.download_dir)
    else:
        dataset_base = os.getenv("DATASET_BASE_DIR")
        if not dataset_base:
            raise ValueError("Set DATASET_BASE_DIR or pass --download_dir.")
        download_dir = Path(dataset_base) / args.repo_id.split("/")[-1]
    extract_dir = Path(args.extract_dir) if args.extract_dir else download_dir / "video"

    repo_dir = download_dir   # 直接把本地已有数据目录当作 repo_dir

    # print("[STEP 2] Extracting tar shards...")
    # extract_all_tars(repo_dir, extract_dir, args.force_reextract)

    print("[STEP 3] Checking videos exist for split csv(s)...")
    check_videos(repo_dir, extract_dir, args.split_csv_candidates)


if __name__ == "__main__":
    main()
    
# source $CONDA_PREFIX/bin/activate
# python verify_hf_dataset_download_and_videos.py --repo_id "your-hf-org/MELD" --download_dir "$DATASET_BASE_DIR/MELD" --split_csv_candidates "MELD_CC.csv"
# python verify_hf_dataset_download_and_videos.py --repo_id "your-hf-org/IEMOCAP" --download_dir "$DATASET_BASE_DIR/IEMOCAP" --split_csv_candidates "IEMOCAP_CC.csv"
# python verify_hf_dataset_download_and_videos.py --repo_id "your-hf-org/MIntRec2.0" --download_dir "$DATASET_BASE_DIR/MIntRec2.0" --split_csv_candidates "MIntRec2.0_CC.csv"
