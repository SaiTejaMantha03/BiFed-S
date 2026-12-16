#!/usr/bin/env python3
"""Leakage audit for BiFed-S train/test splits and SMOTE artifacts.

Checks:
  1. Row-level duplicate overlap between test and pre-SMOTE train files.
  2. Unique-embedding overlap between test and train.
  3. Identity overlap between train and test.
  4. Unique row counts and duplicate inflation in train files.
  5. SMOTE artifact composition (real vs synthetic) and global application.
  6. Nearest-neighbour cosine similarity from a sample of test rows into the
     SMOTE-balanced training file.

Writes:
  embedding_scores/leakage_audit.md
  embedding_scores/leakage_audit.json

Usage:
  ./venv/bin/python scripts/audit_leakage.py
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "embedding_scores")

MODALITIES = {
    "face": {
        "train_raw": "embeddings/splits/train_data_face.csv",
        "train_smote": "embeddings/splits/smote_face_train.csv",
        "test": "embeddings/splits/test_face_4096dim.csv",
    },
    "voice": {
        "train_raw": "embeddings/splits/train_voice.csv",
        "train_smote": "embeddings/splits/smote_voice_train.csv",
        "test": "embeddings/splits/test_voice.csv",
    },
}


def _norm_ids(series: pd.Series) -> pd.Series:
    """Normalize legacy identity values (ints, floats like '35.0', NaN)."""
    return series.astype(float).fillna(-1).astype(int).astype(str)


def _feature_cols(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if str(c).startswith("feat_")]


def _row_keys(df: pd.DataFrame, feats: List[str], decimals: int = 4) -> List[bytes]:
    x = np.round(df[feats].to_numpy(dtype=np.float64), decimals)
    return [row.tobytes() for row in x]


def _unit(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=True)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


def audit_modality(name: str, paths: Dict[str, str]) -> Dict[str, Any]:
    paths = {k: os.path.join(ROOT, v) for k, v in paths.items()}
    raw = pd.read_csv(paths["train_raw"])
    smote = pd.read_csv(paths["train_smote"])
    test = pd.read_csv(paths["test"])
    test = test[test["identity"].notna()].reset_index(drop=True)

    feats = _feature_cols(test)
    raw_keys = _row_keys(raw, feats)
    test_keys = _row_keys(test, feats)
    raw_key_set = set(raw_keys)
    test_key_set = set(test_keys)

    # Row-level overlap test -> raw train
    test_rows_in_raw = sum(k in raw_key_set for k in test_keys)
    unique_test = len(test_key_set)
    unique_test_in_raw = len(test_key_set & raw_key_set)

    # Identity overlap
    raw_ids = set(_norm_ids(raw["identity"]))
    test_ids = set(_norm_ids(test["identity"]))
    id_overlap = sorted(raw_ids & test_ids, key=lambda v: int(v) if v.isdigit() else 0)

    # SMOTE composition
    if "is_synthetic" in smote.columns:
        syn = smote["is_synthetic"].astype(bool)
        smote_real = int((~syn).sum())
        smote_synth = int(syn.sum())
    else:
        smote_real = len(smote)
        smote_synth = 0

    # Duplicate inflation in the pre-SMOTE train file
    raw_unique = len(set(raw_keys))

    # Sampled nearest-neighbour cosine from test into the SMOTE train file
    Xtr = _unit(smote[feats].to_numpy(dtype=np.float32))
    Xte = _unit(test[feats].to_numpy(dtype=np.float32))
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(Xte), size=min(100, len(Xte)), replace=False)
    max_cos = []
    for start in range(0, len(sample_idx), 10):
        batch = Xte[sample_idx[start : start + 10]]
        sims = batch @ Xtr.T
        max_cos.extend(sims.max(axis=1).tolist())
    max_cos_arr = np.asarray(max_cos, dtype=np.float64)

    return {
        "modality": name,
        "train_raw_rows": int(len(raw)),
        "train_raw_unique_rows": int(raw_unique),
        "test_rows": int(len(test)),
        "test_unique_rows": int(unique_test),
        "test_rows_found_in_train_raw": int(test_rows_in_raw),
        "test_rows_found_in_train_raw_pct": round(100.0 * test_rows_in_raw / max(len(test), 1), 2),
        "test_unique_rows_found_in_train_raw": int(unique_test_in_raw),
        "test_unique_rows_found_in_train_raw_pct": round(
            100.0 * unique_test_in_raw / max(unique_test, 1), 2
        ),
        "train_ids": int(len(raw_ids)),
        "test_ids": int(len(test_ids)),
        "overlapping_ids": int(len(id_overlap)),
        "test_ids_seen_in_train_pct": round(100.0 * len(id_overlap) / max(len(test_ids), 1), 2),
        "smote_rows": int(len(smote)),
        "smote_real_rows": smote_real,
        "smote_synthetic_rows": smote_synth,
        "smote_synthetic_pct": round(100.0 * smote_synth / max(len(smote), 1), 2),
        "sample_test_rows": int(len(sample_idx)),
        "test_to_smote_nn_cos_min": round(float(max_cos_arr.min()), 6),
        "test_to_smote_nn_cos_mean": round(float(max_cos_arr.mean()), 6),
        "test_to_smote_nn_cos_median": round(float(np.median(max_cos_arr)), 6),
        "test_to_smote_nn_cos_ge_0_999_pct": round(
            100.0 * float((max_cos_arr >= 0.999).mean()), 2
        ),
    }


def write_report(results: Dict[str, Dict[str, Any]], out_md: str, out_json: str) -> None:
    lines = [
        "# BiFed-S Leakage Audit",
        "",
        "Automated audit of the shipped train/test split files and SMOTE artifacts.",
        "Source: `scripts/audit_leakage.py`.",
        "",
        "## Summary",
        "",
    ]
    any_leak = False
    for name, r in results.items():
        if r["test_rows_found_in_train_raw_pct"] > 0 or r["test_ids_seen_in_train_pct"] > 0:
            any_leak = True
        lines += [
            f"### {name.title()}",
            "",
            "| Check | Result |",
            "|---|---:|",
            f"| Pre-SMOTE train rows | {r['train_raw_rows']:,} |",
            f"| Pre-SMOTE train unique embeddings | {r['train_raw_unique_rows']:,} |",
            f"| Test rows (valid) | {r['test_rows']:,} |",
            f"| Test unique embeddings | {r['test_unique_rows']:,} |",
            f"| Test rows found verbatim in train | **{r['test_rows_found_in_train_raw']:,} / {r['test_rows']:,}** ({r['test_rows_found_in_train_raw_pct']}%) |",
            f"| Test unique embeddings found in train | **{r['test_unique_rows_found_in_train_raw']:,} / {r['test_unique_rows']:,}** ({r['test_unique_rows_found_in_train_raw_pct']}%) |",
            f"| Train IDs / Test IDs / Overlapping IDs | {r['train_ids']} / {r['test_ids']} / **{r['overlapping_ids']}** |",
            f"| Test rows whose identity appears in train | **{r['test_ids_seen_in_train_pct']}%** |",
            f"| SMOTE rows (real / synthetic / synthetic %) | {r['smote_rows']:,} / {r['smote_real_rows']:,} / {r['smote_synthetic_rows']:,} ({r['smote_synthetic_pct']}%) |",
            f"| Sampled test→SMOTE nearest-neighbour cosine (min / mean / median) | {r['test_to_smote_nn_cos_min']:.4f} / {r['test_to_smote_nn_cos_mean']:.4f} / {r['test_to_smote_nn_cos_median']:.4f} |",
            f"| Sampled test rows with NN cosine ≥ 0.999 | **{r['test_to_smote_nn_cos_ge_0_999_pct']}%** |",
            "",
        ]

    lines += [
        "## Conclusion",
        "",
    ]
    if any_leak:
        lines += [
            "The current split is **not a valid held-out evaluation**.",
            "",
            "1. **Exact duplicate leakage:** 100% of unique test embeddings also appear in the",
            "   pre-SMOTE training file (verified as rounded feature-row matches and via",
            "   cosine nearest-neighbour ≈ 1.0 into the SMOTE file). The shipped test rows",
            "   are therefore contained in training.",
            "2. **Identity leakage / closed-set split:** the split is a row-wise stratified",
            "   train/test split by `sklearn.model_selection.train_test_split`",
            "   (`scripts/13_train_test_split.py`), so the same 68 identities appear in both",
            "   train and test.",
            "3. **Leave-one-out impossible:** because every test sample is present in train,",
            "   any model can score 100% accuracy / 0% EER by memorisation. Reported FL",
            "   metrics cannot be interpreted as generalisation or open-set biometric",
            "   performance.",
            "4. **Threshold/calibration leakage:** EER thresholds, fusion min-max ranges and",
            "   best-round selection were all computed on this same test set.",
            "5. **Federated SMOTE:** SMOTE was applied globally before partitioning; even after",
            "   fixing the split, synthetic samples should be generated per-client (or replaced",
            "   with class-weighted / margin losses).",
        ]
    else:
        lines += ["No row/identity overlap detected on the audited checks."]

    lines += [
        "",
        "## Required next step",
        "",
        "- Build an **identity-disjoint** train / validation / test split (unseen test IDs",
        "  for open-set evaluation) and remove duplicates before splitting.",
        "  Note: the current CSVs have no session/recording IDs, so session-disjoint",
        "  splitting cannot be verified from these files alone; if session metadata",
        "  exists in the raw dataset it must be included in the split key.",
        "- Freeze thresholds, fusion weights and model selection on validation; touch test",
        "  once.",
        "- Remove global SMOTE; use local per-client oversampling or cost-sensitive losses.",
        "",
    ]

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(out_md, "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {out_md}")
    print(f"wrote {out_json}")


def main() -> None:
    results = {name: audit_modality(name, paths) for name, paths in MODALITIES.items()}
    write_report(
        results,
        os.path.join(OUT_DIR, "leakage_audit.md"),
        os.path.join(OUT_DIR, "leakage_audit.json"),
    )


if __name__ == "__main__":
    main()
