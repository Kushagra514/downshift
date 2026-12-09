"""Banking77 loading, checksums and the fixed train / validation / test splits.

The raw parquet files come from the HuggingFace parquet conversion of PolyAI/banking77
(revision pinned below) and are verified by SHA-256 before use.
"""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from downshift.labels import NUM_LABELS

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"

# refs/convert/parquet of PolyAI/banking77 as fetched on 2026-12-10
HF_REVISION = "5724874eb34f7571b611868e14cba91202b9b2a9"
_BASE = f"https://huggingface.co/datasets/PolyAI/banking77/resolve/{HF_REVISION}/default"
FILES = {
    "train": (f"{_BASE}/train/0000.parquet", "8dc89b87a188509c42cce5a086e8f7c1ff4a225bdd9ae3f23e6cdfa5806e363a"),
    "test": (f"{_BASE}/test/0000.parquet", "1f40f777c33f0edfa6c530ff84fe2878db6490838c12d22d036f626948905341"),
}

VAL_SIZE = 1000
SPLIT_SEED = 0


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_path(split: str) -> Path:
    return RAW_DIR / f"banking77_{split}.parquet"


def fetch(force: bool = False) -> None:
    """Download the two parquet files if missing and verify their checksums."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for split, (url, sha) in FILES.items():
        path = raw_path(split)
        if force or not path.exists():
            urllib.request.urlretrieve(url, path)
        got = _sha256(path)
        if got != sha:
            raise ValueError(f"{path.name}: sha256 {got} != expected {sha}")


def _normalise(text: pd.Series) -> pd.Series:
    return text.str.lower().str.strip()


@dataclass(frozen=True)
class Splits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    n_dropped_overlap: int

    def arrays(self, name: str) -> tuple[list[str], np.ndarray]:
        df = getattr(self, name)
        return df["text"].tolist(), df["label"].to_numpy()


def load_splits() -> Splits:
    """Fixed splits used by every milestone.

    - Train rows whose normalised text also appears in test are dropped (6 rows), so no test query
      was seen during training.
    - The remaining official train set is split once, stratified, into train and VAL_SIZE validation
      rows with SPLIT_SEED. Validation is for model selection only.
    - The official test set is returned untouched; M3 re-splits it into calibration / evaluation.
    """
    for split, (_, sha) in FILES.items():
        path = raw_path(split)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run scripts/fetch_data.py")
        if _sha256(path) != sha:
            raise ValueError(f"{path.name} checksum mismatch")

    train = pd.read_parquet(raw_path("train"))
    test = pd.read_parquet(raw_path("test")).reset_index(drop=True)

    overlap = _normalise(train["text"]).isin(set(_normalise(test["text"])))
    n_dropped = int(overlap.sum())
    train = train.loc[~overlap].reset_index(drop=True)

    tr, va = train_test_split(
        train, test_size=VAL_SIZE, stratify=train["label"], random_state=SPLIT_SEED
    )
    for df in (tr, va, test):
        assert df["label"].between(0, NUM_LABELS - 1).all()
    return Splits(tr.reset_index(drop=True), va.reset_index(drop=True), test, n_dropped)
