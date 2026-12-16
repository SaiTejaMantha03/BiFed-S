#!/usr/bin/env python3
"""Local training on BiFed-S biometric embeddings (sklearn, no extra deps).

Trains a classifier on SMOTE-balanced face/voice embeddings and evaluates
identity classification on the held-out test set.

Usage:
    python scripts/train_local_model.py --modality face
    python scripts/train_local_model.py --modality voice
    python scripts/train_local_model.py --modality both
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from data_utils import load_xy  # noqa: E402

SPLITS = {
    "face": {
        "train": os.path.join(ROOT, "embeddings", "splits", "smote_face_train.csv"),
        "test": os.path.join(ROOT, "embeddings", "splits", "test_face_4096dim.csv"),
    },
    "voice": {
        "train": os.path.join(ROOT, "embeddings", "splits", "smote_voice_train.csv"),
        "test": os.path.join(ROOT, "embeddings", "splits", "test_voice.csv"),
    },
}


def train_one(modality: str, model_name: str, max_train: int | None = None) -> dict:
    paths = SPLITS[modality]
    # Face raw/SMOTE may be mixed-scale; normalize for stable training.
    l2 = modality == "face"
    Xtr, ytr, fcols, _ = load_xy(paths["train"], l2_normalize=l2)
    Xte, yte, _, _ = load_xy(paths["test"], l2_normalize=l2)

    # encode labels to contiguous ints (robust across string/int ids)
    le = LabelEncoder()
    le.fit(np.concatenate([ytr.astype(str), yte.astype(str)]))
    ytr_e = le.transform(ytr.astype(str))
    yte_e = le.transform(yte.astype(str))

    if max_train and len(Xtr) > max_train:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(Xtr), size=max_train, replace=False)
        Xtr, ytr_e = Xtr[idx], ytr_e[idx]

    print(f"\n[{modality}] train={Xtr.shape} test={Xte.shape} classes(train)={len(np.unique(ytr_e))} classes(test)={len(np.unique(yte_e))}")

    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xte_s = scaler.transform(Xte)

    if model_name == "hgb":
        clf = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, random_state=42)
    else:
        clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)

    clf.fit(Xtr_s, ytr_e)
    pred = clf.predict(Xte_s)
    acc = accuracy_score(yte_e, pred)
    print(f"Test accuracy: {acc:.4f} ({(pred == yte_e).sum()}/{len(yte_e)})")

    # only report classes present in test to keep output readable
    labels = np.unique(yte_e)
    target_names = le.inverse_transform(labels)
    print(classification_report(yte_e, pred, labels=labels, target_names=[str(x) for x in target_names], zero_division=0)[:1500])
    return {"modality": modality, "accuracy": float(acc), "n_test": int(len(yte_e)), "n_classes_test": int(len(labels))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", choices=["face", "voice", "both"], default="face")
    ap.add_argument("--model", choices=["hgb", "rf"], default="hgb")
    ap.add_argument("--max-train", type=int, default=None, help="Subsample training rows for quick local runs")
    args = ap.parse_args()

    modalities = ["face", "voice"] if args.modality == "both" else [args.modality]
    results = [train_one(m, args.model, args.max_train) for m in modalities]
    print("\nSummary:")
    for r in results:
        print(f"  {r['modality']}: acc={r['accuracy']:.4f} (n={r['n_test']}, classes={r['n_classes_test']})")


if __name__ == "__main__":
    main()
