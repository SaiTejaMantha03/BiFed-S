#!/usr/bin/env python3
"""Export precomputed embedding CSVs into per-person .npz files.

The repository stores extracted embeddings as CSVs:
  embeddings/face_embeddings.csv   (feat_* + label, 512-d)
  embeddings/voice_embeddings.csv  (feat_* + label, 192-d)

Several downstream scripts (07_validate_embeddings.py, 08_visualize_embeddings.py)
expect per-person .npz files:
  embeddings/face_embeddings.npz   -> {person_id: ndarray(n_i, D)}
  embeddings/voice_embeddings.npz  -> {person_id: ndarray(n_i, D)}

This script bridges the two using embeddings/label_mapping.json.

Usage:
    python scripts/09_export_embedding_npz.py
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMB_DIR = os.path.join(ROOT, "embeddings")


def _export_one(csv_path: str, mapping: dict, out_path: str, name: str) -> None:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(csv_path)
    df = pd.read_csv(csv_path)
    fcols = [c for c in df.columns if c.startswith("feat_")]
    if not fcols:
        raise ValueError(f"No feat_* columns in {csv_path}")
    if "label" not in df.columns:
        raise ValueError(f"No 'label' column in {csv_path}")

    label_to_pid = {int(v): str(k) for k, v in mapping.items()}
    X = df[fcols].to_numpy(dtype=np.float32)
    labels = df["label"].to_numpy()
    missing = sorted(set(labels.tolist()) - set(label_to_pid.keys()))
    if missing:
        raise ValueError(f"Labels missing from mapping for {name}: {missing[:10]}")

    arrays: dict[str, np.ndarray] = {}
    grouped: dict[int, list[np.ndarray]] = {}
    for lab, vec in zip(labels.tolist(), X):
        grouped.setdefault(int(lab), []).append(vec)
    for lab in sorted(grouped):
        pid = label_to_pid[lab]
        arrays[pid] = np.stack(grouped[lab], axis=0).astype(np.float32)

    np.savez_compressed(out_path, **arrays)
    dim = len(fcols)
    norms = np.linalg.norm(X, axis=1)
    print(
        f"✅ {name}: {len(df):,} vectors, {len(arrays)} persons, dim={dim} -> {out_path} "
        f"(norm mean={norms.mean():.4f}, min={norms.min():.4f}, max={norms.max():.4f})"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", default=EMB_DIR)
    args = ap.parse_args()

    mapping_path = os.path.join(args.emb_dir, "label_mapping.json")
    with open(mapping_path) as f:
        lm = json.load(f)

    _export_one(
        os.path.join(args.emb_dir, "face_embeddings.csv"),
        lm["face_label_mapping"],
        os.path.join(args.emb_dir, "face_embeddings.npz"),
        "Face",
    )
    _export_one(
        os.path.join(args.emb_dir, "voice_embeddings.csv"),
        lm["voice_label_mapping"],
        os.path.join(args.emb_dir, "voice_embeddings.npz"),
        "Voice",
    )


if __name__ == "__main__":
    main()
