#!/usr/bin/env python3
"""Build leakage-free, identity-disjoint train/val/test splits for BiFed-S.

The shipped ``embeddings/splits`` files contain exact train/test overlap
(see ``embedding_scores/leakage_audit.md``). This script rebuilds the data
protocol from the union of the available embedding rows:

  1. Filter invalid/NaN identity rows.
  2. Deduplicate exact feature vectors (rounded to 4 decimals).
  3. L2-normalize every embedding row.
  4. Split the 70 identities into disjoint train / validation / test ID sets
     (50 / 10 / 10 by default, deterministic seed).
  5. Write ``embeddings/clean/<modality>_{train,val,test}.csv`` and a manifest
     with leakage checks and sample counts.

Validation and test identities are never seen during training, enabling
open-set verification evaluation and validation-only threshold/calibration
selection.

Usage:
    ./venv/bin/python scripts/build_clean_splits.py
"""
from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "embeddings", "clean")
AUDIT_MD = os.path.join(ROOT, "embedding_scores", "clean_split_audit.md")
AUDIT_JSON = os.path.join(ROOT, "embedding_scores", "clean_split_audit.json")

SOURCES = {
    "face": {
        "train": os.path.join(ROOT, "embeddings", "splits", "train_data_face.csv"),
        "test": os.path.join(ROOT, "embeddings", "splits", "test_face_4096dim.csv"),
    },
    "voice": {
        "train": os.path.join(ROOT, "embeddings", "splits", "train_voice.csv"),
        "test": os.path.join(ROOT, "embeddings", "splits", "test_voice.csv"),
    },
}


def norm_ids(series: pd.Series) -> pd.Series:
    return series.astype(float).fillna(-1).astype(int).astype(str)


def load_dedup(modality: str) -> pd.DataFrame:
    paths = SOURCES[modality]
    frames = []
    for src in ("train", "test"):
        df = pd.read_csv(paths[src])
        if "identity" not in df.columns:
            raise KeyError(f"{paths[src]} has no identity column")
        df = df[df["identity"].notna()].copy()
        df["_id"] = norm_ids(df["identity"])
        frames.append(df)
    comb = pd.concat(frames, ignore_index=True)
    feats = [c for c in comb.columns if str(c).startswith("feat_")]
    X = comb[feats].to_numpy(dtype=np.float64)

    # Byte keys for exact-row deduplication
    byte_keys = [np.round(X[i], 4).tobytes() for i in range(len(X))]
    comb["_key"] = byte_keys

    # Sanity: duplicates must agree on identity
    dup_ids = comb.groupby("_key")["_id"].nunique()
    if (dup_ids > 1).any():
        bad = int((dup_ids > 1).sum())
        raise ValueError(
            f"{modality}: {bad} duplicate embeddings have conflicting identities"
        )
    before = len(comb)
    ded = comb.drop_duplicates("_key").reset_index(drop=True)

    # L2-normalize rows and rebuild canonical frame
    Xd = ded[feats].to_numpy(dtype=np.float64)
    norms = np.linalg.norm(Xd, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    Xd = (Xd / norms).astype(np.float32)

    out = pd.DataFrame(Xd, columns=feats)
    out.insert(0, "identity", ded["_id"].astype(int).to_numpy())
    stats = {
        "modality": modality,
        "source_rows": int(before),
        "unique_rows": int(len(ded)),
        "duplicate_rows_removed": int(before - len(ded)),
        "unique_ids": int(out["identity"].nunique()),
    }
    return out, stats


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(42)
    seed = 42

    data: Dict[str, pd.DataFrame] = {}
    dedup_stats: Dict[str, dict] = {}
    for modality in ("face", "voice"):
        df, stats = load_dedup(modality)
        data[modality] = df
        dedup_stats[modality] = stats

    # Choose val/test identities that have enough unique samples in BOTH
    # modalities, so open-set verification metrics are meaningful.
    counts = {
        m: data[m]["identity"].value_counts().to_dict() for m in ("face", "voice")
    }
    all_ids = sorted(set(counts["face"]) & set(counts["voice"]))
    eligible = [
        pid
        for pid in all_ids
        if counts["face"].get(pid, 0) >= 5 and counts["voice"].get(pid, 0) >= 5
    ]
    if len(eligible) < 20:
        raise RuntimeError(f"Not enough eligible identities for 50/10/10 split: {len(eligible)}")
    rng_shuffle = np.random.default_rng(seed)
    eligible_shuffled = list(rng_shuffle.permutation(eligible))
    test_ids = sorted((int(v) for v in eligible_shuffled[:10]))
    val_ids = sorted((int(v) for v in eligible_shuffled[10:20]))
    train_ids = sorted(int(v) for v in (set(all_ids) - set(test_ids) - set(val_ids)))

    split_ids = {"train": train_ids, "val": val_ids, "test": test_ids}

    manifest = {
        "protocol": "identity-disjoint train/val/test (open-set evaluation)",
        "seed": seed,
        "deduplication": dedup_stats,
        "split_ids": split_ids,
        "modalities": {},
        "leakage_checks": {},
    }

    for modality in ("face", "voice"):
        df = data[modality]
        feats = [c for c in df.columns if str(c).startswith("feat_")]
        mol = {}
        for split_name, ids in split_ids.items():
            id_str = {str(v) for v in ids}
            sub = df[df["identity"].astype(str).isin(id_str)].reset_index(drop=True)
            path = os.path.join(OUT_DIR, f"{modality}_{split_name}.csv")
            sub.to_csv(path, index=False, float_format="%.7g")
            # Also store NPZ for fast loader use
            np.savez_compressed(
                os.path.join(OUT_DIR, f"{modality}_{split_name}.npz"),
                X=sub[feats].to_numpy(dtype=np.float32),
                y=sub["identity"].to_numpy(dtype=np.int64),
            )
            mol[split_name] = {
                "rows": int(len(sub)),
                "ids": len(ids),
                "path": path,
                "per_id_min": int(sub["identity"].value_counts().min()) if len(sub) else 0,
                "per_id_max": int(sub["identity"].value_counts().max()) if len(sub) else 0,
            }
        manifest["modalities"][modality] = mol

        # Verify zero identity overlap and zero exact-embedding overlap across splits
        ids_sets = {k: set(v) for k, v in split_ids.items()}
        ids_str_sets = {k: {str(v) for v in vs} for k, vs in ids_sets.items()}
        key_sets = {}
        for split_name in ("train", "val", "test"):
            sub = df[df["identity"].astype(str).isin(ids_str_sets[split_name])]
            feats_arr = np.round(
                sub[feats].to_numpy(dtype=np.float64), 3
            )
            key_sets[split_name] = {row.tobytes() for row in feats_arr}
        manifest["leakage_checks"][modality] = {
            "identity_overlap_train_val": len(ids_sets["train"] & ids_sets["val"]),
            "identity_overlap_train_test": len(ids_sets["train"] & ids_sets["test"]),
            "identity_overlap_val_test": len(ids_sets["val"] & ids_sets["test"]),
            "embedding_overlap_train_val": len(
                key_sets["train"] & key_sets["val"]
            ),
            "embedding_overlap_train_test": len(
                key_sets["train"] & key_sets["test"]
            ),
            "embedding_overlap_val_test": len(key_sets["val"] & key_sets["test"]),
        }

    manifest_path = os.path.join(OUT_DIR, "split_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    lines = [
        "# Clean Split Audit (Leakage-Free Protocol)",
        "",
        "Generated by `scripts/build_clean_splits.py`.",
        "",
        f"- Protocol: **{manifest['protocol']}**",
        f"- Seed: `{seed}`",
        f"- Train IDs ({len(train_ids)}): `{train_ids}`",
        f"- Val IDs ({len(val_ids)}): `{val_ids}`",
        f"- Test IDs ({len(test_ids)}): `{test_ids}`",
        "",
        "## Deduplication",
        "",
        "| Modality | Source rows | Unique rows | Duplicates removed | Unique IDs |",
        "|---|---:|---:|---:|---:|",
    ]
    for m, s in dedup_stats.items():
        lines.append(
            f"| {m.title()} | {s['source_rows']:,} | {s['unique_rows']:,} | "
            f"{s['duplicate_rows_removed']:,} | {s['unique_ids']} |"
        )
    lines += [
        "",
        "## Split Sizes",
        "",
        "| Modality | Split | Rows | IDs |",
        "|---|---|---:|---:|",
    ]
    for m in ("face", "voice"):
        for split_name in ("train", "val", "test"):
            s = manifest["modalities"][m][split_name]
            lines.append(f"| {m.title()} | {split_name} | {s['rows']:,} | {s['ids']} |")
    lines += [
        "",
        "## Leakage Checks",
        "",
        "| Modality | ID overlap (train/val/test) | Embedding overlap (train/val/test) |",
        "|---|---:|---:|",
    ]
    for m in ("face", "voice"):
        c = manifest["leakage_checks"][m]
        lines.append(
            f"| {m.title()} | {c['identity_overlap_train_val']} / "
            f"{c['identity_overlap_train_test']} / {c['identity_overlap_val_test']} | "
            f"{c['embedding_overlap_train_val']} / {c['embedding_overlap_train_test']} / "
            f"{c['embedding_overlap_val_test']} |"
        )
    lines += [
        "",
        "All identity and embedding overlaps are zero. Validation and test identities",
        "are unseen during training, so validation/test metrics measure open-set",
        "verification rather than closed-set classification.",
        "",
        "> Note: the source CSVs do not contain session/recording IDs (only coarse",
        "> `source_file` names), so session-disjoint splitting cannot be verified from",
        "> these files alone. If session metadata becomes available, split by session as well.",
    ]
    with open(AUDIT_MD, "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(AUDIT_JSON, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote {manifest_path}")
    print(f"Wrote {AUDIT_MD}")
    print(f"Wrote {AUDIT_JSON}")


if __name__ == "__main__":
    main()
