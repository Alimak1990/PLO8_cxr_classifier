"""
Reproducible Open-Source Dataset Downloader (PLO8)
Downloads Parquet shards from Hugging Face mirrors via standard HTTPS (curl)
with HF_HUB_DISABLE_XET=1 for universal Windows/firewall compatibility:
  1. NIH ChestX-ray14 (Wang et al., CVPR 2017; NIH Clinical Center, via the timm/nih-chest-xray-14 mirror
     - 3 train shards (~8,100 frontal CXRs across >2,000 unique patients, with Patient ID & View Position PA/AP)
  2. Indiana University Open-I Chest X-ray Collection (Demner-Fushman et al., JAMIA 2016; NLM Open Access via ykumards/open-i)
     - 1 shard (~770 frontal CXRs) for cross-dataset external validation.
"""

import os
import shutil
import subprocess
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"

BASE_DIR = Path(__file__).resolve().parent  # repository root (this folder)
RAW_DIR = BASE_DIR / "data_cache" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

SHARDS = [
    ("nih_train_0000.parquet", "https://huggingface.co/datasets/timm/nih-chest-xray-14/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"),
    ("nih_train_0001.parquet", "https://huggingface.co/datasets/timm/nih-chest-xray-14/resolve/refs%2Fconvert%2Fparquet/default/train/0001.parquet"),
    ("nih_train_0002.parquet", "https://huggingface.co/datasets/timm/nih-chest-xray-14/resolve/refs%2Fconvert%2Fparquet/default/train/0002.parquet"),
    ("openi_train_0000.parquet", "https://huggingface.co/datasets/ykumards/open-i/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"),
]


def download_shard(fname: str, url: str):
    dst = RAW_DIR / fname
    if dst.exists() and dst.stat().st_size > 200_000_000:
        print(f"[SKIP] {fname} ready ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
        return
    tmp = RAW_DIR / (fname + ".part")
    print(f"[START] {fname} ...", flush=True)
    curl = shutil.which("curl.exe") or shutil.which("curl") or "curl"  # Windows uses curl.exe; Linux/macOS/Colab use curl
    cmd = [curl, "-L", "--fail", "--retry", "3", "-sS", "-o", str(tmp), url]
    subprocess.run(cmd, check=True)
    tmp.replace(dst)
    print(f"[DONE] {fname} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)


def main():
    for fname, url in SHARDS:
        download_shard(fname, url)
    print("All open-source CXR shards downloaded to:", RAW_DIR, flush=True)


if __name__ == "__main__":
    main()
