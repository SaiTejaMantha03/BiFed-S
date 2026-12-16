#!/usr/bin/env python3
"""
Step 14: Repair the scale inconsistency in smote_face_train.csv.

The balancing notebook fitted SMOTE on L2-normalized embeddings, but the
export wrote the real rows back at raw fc7 magnitude (mean norm ~119) while
the synthetic rows stayed at unit length (norm 1.0). Cosine scoring is
unaffected, but any Euclidean, contrastive, or gradient-based consumer sees
two disjoint shells instead of one manifold.

This script L2-normalizes every row in place. Cosine similarities are
unchanged (cos(au, bv) = cos(u, v)), so every published benchmark still
holds; the file simply becomes internally consistent.

An untouched backup is written once as <name>.mixed_scale.bak and is never
overwritten. The script is idempotent: if the rows are already unit length it
exits without touching anything.

Usage:
    python scripts/14_fix_smote_scale.py
    python scripts/14_fix_smote_scale.py --path embeddings/splits/smote_face_train.csv
"""

import argparse
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
DEFAULT_PATH = os.path.join(BASE_DIR, "embeddings", "splits", "smote_face_train.csv")
BACKUP_SUFFIX = ".mixed_scale.bak"


def feature_columns(columns):
    return [c for c in columns if c.startswith("feat_")]


def main():
    parser = argparse.ArgumentParser(description="L2-normalize every row of the SMOTE artifact")
    parser.add_argument("--path", default=DEFAULT_PATH, help="SMOTE CSV to repair")
    parser.add_argument("--chunk", type=int, default=1000, help="Rows per streaming chunk")
    parser.add_argument("--dry-run", action="store_true", help="Report diagnostics without writing")
    args = parser.parse_args()

    path = os.path.abspath(args.path)
    if not os.path.exists(path):
        sys.exit(f"not found: {path}")

    backup = path + BACKUP_SUFFIX
    if not os.path.exists(backup):
        if args.dry_run:
            print(f"(dry run) would create backup: {backup}")
        else:
            print(f"backing up -> {backup}")
            shutil.copy2(path, backup)

    stats = {
        "rows": 0,
        "real": 0,
        "synthetic": 0,
        "norm_real_before": [],
        "norm_synth_before": [],
        "norm_after_min": np.inf,
        "norm_after_max": -np.inf,
        "ids": set(),
    }

    tmp_fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    os.close(tmp_fd)

    try:
        wrote_header = False
        with open(tmp_path, "w", newline="") as out:
            for chunk in pd.read_csv(path, chunksize=args.chunk):
                feats = feature_columns(chunk.columns)
                X = chunk[feats].to_numpy(dtype=np.float64)
                norms = np.linalg.norm(X, axis=1)

                if "is_synthetic" in chunk.columns:
                    syn = chunk["is_synthetic"].to_numpy(dtype=bool)
                else:
                    syn = np.zeros(len(chunk), dtype=bool)

                stats["rows"] += len(chunk)
                stats["real"] += int((~syn).sum())
                stats["synthetic"] += int(syn.sum())
                stats["norm_real_before"].extend(norms[~syn].tolist())
                stats["norm_synth_before"].extend(norms[syn].tolist())
                if "identity" in chunk.columns:
                    stats["ids"].update(chunk["identity"].unique().tolist())

                X /= np.maximum(norms, 1e-12)[:, None]
                chunk[feats] = X

                after = np.linalg.norm(X, axis=1)
                stats["norm_after_min"] = min(stats["norm_after_min"], float(after.min()))
                stats["norm_after_max"] = max(stats["norm_after_max"], float(after.max()))

                chunk.to_csv(out, header=not wrote_header, index=False, float_format="%.6g")
                wrote_header = True

        real = np.array(stats["norm_real_before"])
        synth = np.array(stats["norm_synth_before"])

        print(f"rows          : {stats['rows']:,}  (real {stats['real']:,} / synthetic {stats['synthetic']:,})")
        print(f"identities    : {len(stats['ids'])}")
        print(f"norm before   : real {real.mean():.2f} ± {real.std():.2f}   synthetic {synth.mean():.4f} ± {synth.std():.4f}")
        print(f"norm after    : [{stats['norm_after_min']:.6f}, {stats['norm_after_max']:.6f}]")

        already_unit = abs(real.mean() - 1.0) < 1e-3 and abs(synth.mean() - 1.0) < 1e-3
        if already_unit:
            print("artifact is already unit length — nothing to do")
            os.unlink(tmp_path)
            return

        if args.dry_run:
            print(f"(dry run) would replace {path}")
            os.unlink(tmp_path)
            return

        os.replace(tmp_path, path)
        os.chmod(path, 0o644)
        print(f"rewrote {path}")
        print(f"backup  {backup}")
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


if __name__ == "__main__":
    main()
