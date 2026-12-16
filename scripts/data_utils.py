"""Shared helpers for loading BiFed-S embedding CSV splits.

Canonical schema (used by all scripts/readers):
  - identity column: "identity" (int/string)
  - feature columns: "feat_*"
  - optional: "source_file", "is_synthetic", "file_path"

Legacy files in this repo may use column name "61" for identity and may
contain mixed rows (e.g. test_voice.csv has dev rows with NaN identity plus
real test rows). Readers here accept both layouts.
"""

from __future__ import annotations

import os
from typing import Iterable, Tuple, List

import numpy as np
import pandas as pd

IDENTITY_CANDIDATES = ("identity", "person_id", "label", "speaker_id", "id")
LEGACY_ID_COL = "61"
SKIP_NON_FEAT = {"source_file", "is_synthetic", "file_path", "path", "audio_path", "image_path"}


def feature_columns(columns: Iterable[str]) -> List[str]:
    return [c for c in columns if str(c).startswith("feat_")]


def detect_identity_column(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lower = {c.lower(): c for c in cols}
    for name in IDENTITY_CANDIDATES:
        if name in lower:
            return lower[name]
    if LEGACY_ID_COL in cols:
        return LEGACY_ID_COL
    # Fallback: first non-feature, non-metadata column
    for c in cols:
        if c in SKIP_NON_FEAT:
            continue
        if str(c).startswith("feat_"):
            continue
        return c
    raise ValueError(f"Could not detect identity column. Columns: {cols[:10]}...")


def load_split_csv(path: str, *, require_identity: bool = True, dropna_identity: bool = True) -> pd.DataFrame:
    """Load a split/embedding CSV and normalize to canonical column names.

    - Renames legacy identity column ("61") to "identity".
    - Drops rows with missing identity when dropna_identity=True (handles mixed
      files like test_voice.csv which contain dev rows without an id).
    - Casts identity to int when possible, else keeps as string.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    if len(df.columns) == 0:
        raise ValueError(f"Empty CSV (no columns): {path}")

    fcols = feature_columns(df.columns)
    if not fcols:
        raise ValueError(f"No feat_* columns found in {path}")

    id_col = None
    try:
        id_col = detect_identity_column(df)
    except ValueError:
        if require_identity:
            raise
    if id_col is not None:
        if id_col != "identity":
            # avoid overwriting an existing identity column
            if "identity" in df.columns and id_col != "identity":
                df = df.drop(columns=["identity"])
            df = df.rename(columns={id_col: "identity"})
        if dropna_identity:
            df = df[df["identity"].notna()].copy()
        # normalize type
        if df["identity"].dtype == object:
            # keep as-is (string labels)
            pass
        else:
            # try int cast when values are integer-like
            vals = df["identity"].dropna()
            if len(vals) and np.all(np.isclose(vals, np.round(vals))):
                df["identity"] = df["identity"].astype(int)
    elif require_identity:
        raise ValueError(f"No identity column found in {path}")

    # stable column order: identity, metadata, features
    meta = [c for c in ["file_path", "source_file", "is_synthetic"] if c in df.columns]
    ordered = ([ "identity" ] if "identity" in df.columns else []) + meta + fcols
    rest = [c for c in df.columns if c not in ordered]
    df = df[ordered + rest]
    return df


def load_xy(path: str, *, l2_normalize: bool = False, dtype=np.float32) -> Tuple[np.ndarray, np.ndarray, List[str], pd.DataFrame]:
    """Return (X, y, feature_cols, df) from a split CSV."""
    df = load_split_csv(path, require_identity=True, dropna_identity=True)
    fcols = feature_columns(df.columns)
    X = df[fcols].to_numpy(dtype=dtype)
    if l2_normalize:
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        X = X / norms
    y = df["identity"].to_numpy()
    return X, y, fcols, df


def l2_normalize(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return X / norms
