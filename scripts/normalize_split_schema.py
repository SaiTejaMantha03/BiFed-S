#!/usr/bin/env python3
"""Normalize split CSV schema to the canonical BiFed-S format.

- Renames legacy identity column name '61' -> 'identity' (header-only rewrite).
- Leaves feature columns and row data untouched.
- Safe for large files: streams bytes after header.

Usage:
    python scripts/normalize_split_schema.py            # known splits
    python scripts/normalize_split_schema.py path1.csv path2.csv
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULTS = [
    os.path.join(ROOT, "embeddings", "splits", "test_face_4096dim.csv"),
    os.path.join(ROOT, "embeddings", "splits", "test_face_512dim.csv"),
    os.path.join(ROOT, "embeddings", "splits", "test_voice.csv"),
    os.path.join(ROOT, "embeddings", "splits", "train_voice.csv"),
    os.path.join(ROOT, "embeddings", "splits", "smote_voice_train.csv"),
    os.path.join(ROOT, "embeddings", "splits", "smote_face_train.csv"),
    os.path.join(ROOT, "embeddings", "splits", "train_data_face.csv"),
]

LEGACY = "61"
CANON = "identity"


def normalize_file(path: str) -> str:
    if not os.path.exists(path):
        return f"skip (missing): {path}"
    with open(path, "r", newline="") as f:
        header = f.readline()
        if not header:
            return f"skip (empty): {path}"
        # detect delimiter/format simply (these are plain CSVs)
        cols = header.rstrip("\n").rstrip("\r").split(",")
        if LEGACY not in cols:
            if CANON in cols:
                return f"ok (already canonical): {os.path.basename(path)}"
            return f"skip (no legacy id col): {os.path.basename(path)} cols0={cols[0]!r}"
        new_cols = [CANON if c == LEGACY else c for c in cols]
        # don't create duplicate identity columns
        if new_cols.count(CANON) > 1:
            # keep first, drop later legacy-named ones (shouldn't happen)
            seen = False
            dedup = []
            for c in new_cols:
                if c == CANON:
                    if seen:
                        dedup.append("_identity_dup")
                        continue
                    seen = True
                dedup.append(c)
            new_cols = dedup
        tmp = path + ".tmp"
        with open(tmp, "w", newline="") as out:
            out.write(",".join(new_cols) + "\n")
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    os.replace(tmp, path)
    return f"normalized: {os.path.basename(path)} ({LEGACY} -> {CANON})"


def main():
    paths = sys.argv[1:] or DEFAULTS
    for p in paths:
        print(normalize_file(p))


if __name__ == "__main__":
    main()
