#!/usr/bin/env python3
"""Assemble and verify the central model produced by Flower federated training.

Loads the best central face/voice checkpoints saved by
``scripts/train_federated_flower.py`` and exports a single central model bundle:

    models/federated_flower/central_biometric_model.pt
    models/federated_flower/central_biometric_model.json

The bundle contains the server-aggregated state_dicts, model configs, class
lists, metrics, and multimodal fusion configuration (0.55 face + 0.45 voice).
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from typing import Dict

import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from data_utils import load_xy  # noqa: E402
from fl_models import BiometricProjectionNet, evaluate_multimodal_fusion  # noqa: E402
from train_federated_central import SPLITS, evaluate_central_model  # noqa: E402

FLOWER_DIR = os.path.join(ROOT, "models", "federated_flower")


def load_central_checkpoint(modality: str) -> Dict:
    path = os.path.join(FLOWER_DIR, f"central_{modality}_flower.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing Flower central checkpoint: {path}")
    return torch.load(path, map_location="cpu", weights_only=False)


def verify_modality(modality: str, ckpt: Dict, device: torch.device):
    cfg = ckpt["config"]
    model = BiometricProjectionNet(
        in_dim=cfg["in_dim"],
        num_classes=cfg["num_classes"],
        hidden_dim=cfg["hidden_dim"],
        emb_dim=cfg["emb_dim"],
        dropout=cfg["dropout"],
        scale=cfg["arcface_scale"],
        margin=cfg["arcface_margin"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)

    Xte, yte_raw, _, _ = load_xy(SPLITS[modality]["test"], l2_normalize=True)
    le = LabelEncoder()
    le.fit(np.asarray(ckpt["classes"], dtype=str))
    yte = le.transform(yte_raw.astype(str))
    metrics, embs = evaluate_central_model(model, Xte, yte, device=device)
    return model, metrics, embs, yte, cfg


def main() -> None:
    device = torch.device("cpu")
    results = {}
    records = {}
    for modality in ("face", "voice"):
        ckpt = load_central_checkpoint(modality)
        model, metrics, embs, yte, cfg = verify_modality(modality, ckpt, device)
        results[modality] = {
            "embs": embs,
            "labels": yte,
            "metrics": metrics,
        }
        records[modality] = {
            "checkpoint": os.path.join(FLOWER_DIR, f"central_{modality}_flower.pt"),
            "model_state_dict": ckpt["model_state_dict"],
            "classes": ckpt["classes"],
            "config": cfg,
            "best_round": ckpt.get("best_round"),
            "metrics": metrics,
        }
        print(
            f"✅ Verified {modality} central model: Acc={metrics['test_accuracy']*100:.2f}% | "
            f"AUC={metrics['roc_auc']*100:.2f}% | EER={metrics['eer']*100:.2f}% | "
            f"TAR@1%FAR={metrics['tar_at_far_1pct']*100:.2f}%"
        )

    fusion = evaluate_multimodal_fusion(
        results["face"]["embs"],
        results["face"]["labels"],
        results["voice"]["embs"],
        results["voice"]["labels"],
        w_face=0.55,
        w_voice=0.45,
    )
    print(
        f"✅ Verified multimodal fusion: AUC={fusion['roc_auc']*100:.2f}% | "
        f"EER={fusion['eer']*100:.2f}% | TAR@1%FAR={fusion['tar_at_far_1pct']*100:.2f}% | "
        f"d'={fusion['d_prime']:.2f}"
    )

    bundle = {
        "framework": "flower",
        "central_model_type": "BiometricProjectionNet + ArcFaceHead",
        "modalities": {
            m: {
                "model_state_dict": r["model_state_dict"],
                "classes": r["classes"],
                "config": r["config"],
                "best_round": r["best_round"],
                "metrics": records[m]["metrics"],
            }
            for m, r in records.items()
        },
        "fusion": {
            "method": "score-level min-max weighted fusion",
            "weights": {"face": 0.55, "voice": 0.45},
            "calibration": {
                "face_min": float(fusion["face_min"]),
                "face_max": float(fusion["face_max"]),
                "voice_min": float(fusion["voice_min"]),
                "voice_max": float(fusion["voice_max"]),
            },
            "thresholds": {
                "face_eer": float(records["face"]["metrics"]["eer_threshold"]),
                "voice_eer": float(records["voice"]["metrics"]["eer_threshold"]),
                "fused_eer": float(fusion["eer_threshold"]),
            },
            "metrics": fusion,
        },
    }
    bundle_path = os.path.join(FLOWER_DIR, "central_biometric_model.pt")
    torch.save(bundle, bundle_path)
    pkl_path = os.path.join(FLOWER_DIR, "central_biometric_model.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    for modality in ("face", "voice"):
        mod_pkl = os.path.join(FLOWER_DIR, f"central_{modality}_model.pkl")
        with open(mod_pkl, "wb") as f:
            pickle.dump(
                {
                    "framework": "flower",
                    "modality": modality,
                    "model_state_dict": records[modality]["model_state_dict"],
                    "classes": records[modality]["classes"],
                    "config": records[modality]["config"],
                    "best_round": records[modality]["best_round"],
                    "metrics": records[modality]["metrics"],
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

    summary = {
        "bundle": bundle_path,
        "central_model_type": bundle["central_model_type"],
        "modalities": {
            m: {
                "source_checkpoint": records[m]["checkpoint"],
                "config": records[m]["config"],
                "best_round": records[m]["best_round"],
                "metrics": records[m]["metrics"],
            }
            for m in ("face", "voice")
        },
        "fusion": bundle["fusion"],
    }
    summary_path = os.path.join(FLOWER_DIR, "central_biometric_model.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n💾 Saved central model bundle -> {bundle_path}")
    print(f"💾 Saved central model pickle -> {pkl_path}")
    print(f"📄 Saved central model summary -> {summary_path}")


if __name__ == "__main__":
    main()
