"""Data snapshot for the "file" regime (data is never committed to GitHub).

    uv run python -m sma_nse.snapshot make           # -> data/snapshot/sma_nse_snapshot.zip
    uv run python -m sma_nse.snapshot fetch [URL]    # download + unpack into data/

The zip holds data/raw (all source tables), data/models and data/outputs, so a
second machine (or Colab with a private Drive link) can run the file regime
without downloading. Set SMA_NSE_SNAPSHOT_URL to fetch it automatically.

Keep the snapshot private: the raw tables are derived from NSE files via the
Hugging Face dataset tejhq/indian-markets, licensed for personal and research
use only. Anyone else recreates the data with ``uv run sma-nse --regime download``.
"""
from __future__ import annotations

import os
import sys
import zipfile
from pathlib import Path

import requests

from . import config as C

SNAPSHOT_URL = os.environ.get("SMA_NSE_SNAPSHOT_URL", "")
SNAPSHOT_PATH = C.DATA_DIR / "snapshot" / "sma_nse_snapshot.zip"
FOLDERS = ("raw", "models", "outputs")


def make() -> Path:
    SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(SNAPSHOT_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder in FOLDERS:
            for f in sorted((C.DATA_DIR / folder).rglob("*")):
                if f.is_file():
                    zf.write(f, f.relative_to(C.DATA_DIR))
    print(f"snapshot: {SNAPSHOT_PATH} ({SNAPSHOT_PATH.stat().st_size / 1e6:.1f} MB)")
    return SNAPSHOT_PATH


def _drive_id(url: str) -> str | None:
    for marker in ("/d/", "id="):
        if marker in url:
            return url.split(marker, 1)[1].split("/")[0].split("&")[0]
    return None


def fetch(url: str | None = None) -> None:
    url = url or SNAPSHOT_URL
    if not url:
        raise SystemExit("No snapshot URL: pass one or set SMA_NSE_SNAPSHOT_URL (see README)")
    SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    file_id = _drive_id(url) if "drive.google.com" in url else None
    if file_id:  # Google Drive large-file download (skips the virus-scan page)
        url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(SNAPSHOT_PATH, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
    with zipfile.ZipFile(SNAPSHOT_PATH) as zf:
        zf.extractall(C.DATA_DIR)
    print(f"snapshot unpacked into {C.DATA_DIR}")


def ensure_local_data() -> None:
    """Used by the file regime: fetch the snapshot if data/raw is empty."""
    if not any((C.RAW_DIR).glob("*.parquet")) and SNAPSHOT_URL:
        print("data/raw is empty -> downloading the data snapshot")
        fetch()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "make"
    make() if cmd == "make" else fetch(sys.argv[2] if len(sys.argv) > 2 else None)
