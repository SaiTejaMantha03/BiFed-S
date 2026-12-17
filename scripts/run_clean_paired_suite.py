#!/usr/bin/env python3
"""Run the complete clean evaluation suite on the 98-ID Real Same-Person Paired Dataset.

Reuses the exact CV, baseline, identity-bootstrap, DP-accountant, MIA/inversion,
and 8-strategy multi-attack Byzantine functions from:
  - scripts/run_clean_cv_and_baselines.py
  - scripts/run_privacy_and_byzantine_suite.py
  - scripts/train_federated_flower_clean.py

Also trains and exports ``models/federated_clean_paired/central_biometric_model_paired.{pt,pkl}``
(512-d FaceNet + 192-d ECAPA-TDNN -> 128-d BiometricProjectionNet) and evaluates
strict cross-session face verification on the unseen test identities.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import sys
import time
from typing import Any, Dict

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import train_federated_flower_clean as tffc  # noqa: E402
import run_clean_cv_and_baselines as cv_mod  # noqa: E402
import run_privacy_and_byzantine_suite as pb_mod  # noqa: E402
from central_multimodal import CentralBiometricModel  # noqa: E402
from fl_models import compute_verification_metrics  # noqa: E402

PAIRED_DIR = os.path.join(ROOT, "embeddings", "clean_paired")
OUT_MODEL_DIR = os.path.join(ROOT, "models", "federated_clean_paired")
CV_JSON = os.path.join(ROOT, "embedding_scores", "clean_paired_cv_baselines.json")
CV_MD = os.path.join(ROOT, "embedding_scores", "clean_paired_cv_baselines.md")
PB_JSON = os.path.join(ROOT, "embedding_scores", "clean_paired_privacy_byzantine.json")
PB_MD = os.path.join(ROOT, "embedding_scores", "clean_paired_privacy_byzantine.md")
PB_PNG = os.path.join(ROOT, "embedding_scores", "clean_paired_privacy_epsilon_vs_eer.png")


def eval_cross_session_face(model: torch.nn.Module, X: np.ndarray, y: np.ndarray, sessions: np.ndarray, seed: int = 42) -> Dict[str, float]:
    """Compute Face verification restricting genuine pairs to DIFFERENT sessions (F_S2/F_S4/F_S6)."""
    rng = np.random.default_rng(seed)
    model.eval()
    with torch.no_grad():
        _, z = model(torch.from_numpy(X).float(), labels=None)
    Z = z.cpu().numpy()
    Z /= np.clip(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12, None)

    gen, imp = [], []
    ids = np.unique(y)
    for pid in ids:
        idx = np.where(y == pid)[0]
        for a_i in range(len(idx)):
            for b_i in range(a_i + 1, len(idx)):
                ia, ib = idx[a_i], idx[b_i]
                if sessions[ia] != sessions[ib]:
                    gen.append(float(Z[ia] @ Z[ib]))
    for _ in range(len(gen) * 3):
        p1, p2 = rng.choice(ids, size=2, replace=False)
        i1 = rng.choice(np.where(y == p1)[0])
        i2 = rng.choice(np.where(y == p2)[0])
        imp.append(float(Z[i1] @ Z[i2]))
    return compute_verification_metrics(np.asarray(gen, dtype=np.float64), np.asarray(imp, dtype=np.float64))


def export_clean_paired_central_model(seed: int = 42) -> Dict[str, Any]:
    """Train & export canonical 512-d Face + 192-d Voice CentralBiometricModel on 68/15/15."""
    os.makedirs(OUT_MODEL_DIR, exist_ok=True)
    device = torch.device("cpu")
    args = argparse.Namespace(batch_size=128, lr=1e-3, weight_decay=1e-4, rounds=15, local_epochs=2, fedprox_mu=0.01)
    mods: Dict[str, Any] = {}
    cross_sess: Dict[str, Any] = {}
    for mod in ("face", "voice"):
        tr = np.load(os.path.join(PAIRED_DIR, f"{mod}_train.npz"))
        va = np.load(os.path.join(PAIRED_DIR, f"{mod}_val.npz"))
        te = np.load(os.path.join(PAIRED_DIR, f"{mod}_test.npz"))
        Xtr, ytr_raw = tr["X"].astype(np.float32), tr["y"].astype(np.int64)
        Xva, yva = va["X"].astype(np.float32), va["y"].astype(np.int64)
        Xte, yte = te["X"].astype(np.float32), te["y"].astype(np.int64)
        classes = np.unique(ytr_raw)
        c2i = {int(c): i for i, c in enumerate(classes)}
        ytr = np.array([c2i[int(v)] for v in ytr_raw], dtype=np.int64)
        meta = {
            "in_dim": int(Xtr.shape[1]),
            "hidden_dim": tffc.MODALITY_CFG[mod]["hidden_dim"],
            "emb_dim": 128,
            "num_classes": len(classes),
            "dropout": 0.2,
            "arcface_scale": 30.0,
            "arcface_margin": 0.20,
        }
        # Train canonical Decoupled-Head Flower FL model (sigma=0) and export
        dec = pb_mod.run_decoupled_ldp_fl(mod, seed=seed, ldp_clip=0.0, ldp_sigma=0.0, clients=10, rounds=15, local_epochs=2, fedprox_mu=0.01)
        mods[mod] = {
            "model_state_dict": dec["model_state"],
            "classes": [int(c) for c in classes],
            "config": meta,
            "val_metrics": dec["val_metrics"],
            "test_metrics": dec["test_metrics"],
            "val_scores": dec["val_scores"],
            "test_scores": dec["test_scores"],
        }
        if mod == "face":
            m = tffc.build_model(meta).to(device)
            m.load_state_dict(dec["model_state"])
            cross_sess["face_fl_cross_session"] = eval_cross_session_face(m, Xte, yte, te["session"], seed=seed)
            # Raw cross-session face
            class _Raw(torch.nn.Module):
                def forward(self, x, labels=None):
                    return None, x
            cross_sess["face_raw_cross_session"] = eval_cross_session_face(_Raw(), Xte, yte, te["session"], seed=seed)

    fusion = tffc.calibrate_and_fuse(
        mods["face"]["val_scores"], mods["voice"]["val_scores"],
        mods["face"]["test_scores"], mods["voice"]["test_scores"],
    )
    bundle = {
        "bundle_type": "bifed_s_central_paired_clean_model",
        "protocol": "real_same_person_paired_98id_68_15_15_decoupled_fedprox",
        "modalities": {
            m: {
                "model_state_dict": mods[m]["model_state_dict"],
                "classes": mods[m]["classes"],
                "config": mods[m]["config"],
                "val_metrics": mods[m]["val_metrics"],
                "test_metrics": mods[m]["test_metrics"],
            }
            for m in ("face", "voice")
        },
        "fusion": {
            "weights": {"face": fusion["w_face"], "voice": fusion["w_voice"]},
            "calibration": {
                "face_min": fusion["face_min"],
                "face_max": fusion["face_max"],
                "voice_min": fusion["voice_min"],
                "voice_max": fusion["voice_max"],
            },
            "thresholds": {
                "fused_eer": fusion["fused_eer_threshold"],
                "face_eer": mods["face"]["val_metrics"]["eer_threshold"],
                "voice_eer": mods["voice"]["val_metrics"]["eer_threshold"],
            },
            "val_metrics": fusion["val_metrics"],
            "test_metrics": fusion["test_metrics"],
        },
    }
    pt_path = os.path.join(OUT_MODEL_DIR, "central_biometric_model_paired.pt")
    pkl_path = os.path.join(OUT_MODEL_DIR, "central_biometric_model_paired.pkl")
    torch.save(bundle, pt_path)
    central_obj = CentralBiometricModel.from_bundle(bundle, device="cpu")
    with open(pkl_path, "wb") as f:
        pickle.dump(central_obj, f)

    return {
        "pt_path": pt_path,
        "pkl_path": pkl_path,
        "face_test": mods["face"]["test_metrics"],
        "voice_test": mods["voice"]["test_metrics"],
        "fusion_test": fusion["test_metrics"],
        "w_face": fusion["w_face"],
        "cross_session": cross_sess,
    }


def main() -> None:
    t0 = time.time()
    # Point shared data loader & output targets to the clean real-paired 98-ID dataset
    tffc.CLEAN_DIR = PAIRED_DIR
    cv_mod.OUT_JSON = CV_JSON
    cv_mod.OUT_MD = CV_MD
    pb_mod.OUT_JSON = PB_JSON
    pb_mod.OUT_MD = PB_MD
    pb_mod.OUT_PNG = PB_PNG

    print("=== [1/3] Running 5-Fold Identity CV, Clean Baselines & Identity Bootstrap on 98 Real Paired IDs ===")
    sys.argv = ["run_clean_cv_and_baselines.py", "--folds", "5", "--seeds", "42", "123", "2024", "--n-boot", "1000"]
    cv_mod.main()

    # Rewrite CV Markdown with accurate 98-ID real-paired headers
    with open(CV_JSON) as f:
        cv_data = json.load(f)
    agg = cv_data["aggregated"]
    def _ms(d):
        return f"{d['mean']*100:.2f}% ± {d['std']*100:.2f}%"
    lines = [
        "# BiFed-S Real Same-Person Paired 5-Fold CV & Baselines Report (98 IDs)",
        "",
        "- **Protocol:** `5` non-overlapping `70 / 14 / 14` identity-disjoint folds (`70` distinct real unseen test subjects total from `98` physical subjects `P001..P100` minus `P063, P071`) × `3` seeds (`42, 123, 2024`), `10` identity-disjoint clients, `15` rounds × `2` local epochs, `FedProx mu=0.01`.",
        "- **True Multimodal Pairing:** Every label `0..97` links the same physical person's Face (`512-d` FaceNet) and Voice (`192-d` ECAPA-TDNN) recordings (`chimeric_pairing = False`).",
        "",
        "## 1. Cross-Fold Open-Set Test Results (Mean ± Std across Folds × Seeds)",
        "",
        "| Method | Face AUC | Face EER | Voice AUC | Voice EER | True Fusion AUC | True Fusion EER |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "raw_frozen": "Raw Frozen Cosine (`512-d` / `192-d`)",
        "local_only": "Local-Only Client MLP (no FL, ~7 IDs/client)",
        "centralized": "Centralized Pooled MLP + ArcFace",
        "federated_fl": "Federated FL (`FedProx` MLP + ArcFace)",
    }
    for m in ("raw_frozen", "local_only", "centralized", "federated_fl"):
        a = agg[m]
        lines.append(
            f"| {labels[m]} | {_ms(a['face_auc'])} | {_ms(a['face_eer'])} | "
            f"{_ms(a['voice_auc'])} | {_ms(a['voice_eer'])} | {_ms(a['fusion_auc'])} | {_ms(a['fusion_eer'])} |"
        )
    lines += [
        "",
        "## 2. Identity-Level Bootstrap 95% CIs (`1,000` Identity Resamples across 70 Unseen Test Subjects)",
        "",
        "| Method | Face EER (95% CI) | Voice EER (95% CI) | Fusion AUC (95% CI) | Fusion EER (95% CI) |",
        "|---|---:|---:|---:|---:|",
    ]
    for m, lbl in (("raw_frozen", "Raw Frozen Cosine"), ("centralized", "Centralized MLP"), ("federated_fl", "Federated FL (`FedProx`)")):
        b = cv_data["identity_bootstrap_95ci_50ids"][m]
        lines.append(
            f"| {lbl} | {b['face_eer']['mean']*100:.2f}% [{b['face_eer']['ci_low']*100:.2f}%, {b['face_eer']['ci_high']*100:.2f}%] | "
            f"{b['voice_eer']['mean']*100:.2f}% [{b['voice_eer']['ci_low']*100:.2f}%, {b['voice_eer']['ci_high']*100:.2f}%] | "
            f"{b['fusion_auc']['mean']*100:.2f}% [{b['fusion_auc']['ci_low']*100:.2f}%, {b['fusion_auc']['ci_high']*100:.2f}%] | "
            f"{b['fusion_eer']['mean']*100:.2f}% [{b['fusion_eer']['ci_low']*100:.2f}%, {b['fusion_eer']['ci_high']*100:.2f}%] |"
        )
    with open(CV_MD, "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n=== [2/3] Exporting Canonical Clean Real-Paired Central Model & Cross-Session Face Check ===")
    export_summary = export_clean_paired_central_model(seed=42)
    with open(os.path.join(OUT_MODEL_DIR, "export_summary.json"), "w") as f:
        json.dump(
            {k: v for k, v in export_summary.items()},
            f, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else x,
        )
    print("Cross-session face EER:", export_summary["cross_session"])

    print("\n=== [3/3] Running Formal DP Sweep, MIA/Inversion & Multi-Attack Byzantine Matrix on 98-ID Paired Split ===")
    sys.argv = ["run_privacy_and_byzantine_suite.py", "--seeds", "42", "123", "2024"]
    pb_mod.main()

    # Patch the split label line & plot path in clean_paired_privacy_byzantine.md
    with open(PB_MD) as f:
        pb_txt = f.read()
    pb_txt = pb_txt.replace(
        "Clean splits: `embeddings/clean/` (50 train / 10 val / 10 test IDs).",
        "Clean real-paired splits: `embeddings/clean_paired/` (68 train / 15 val / 15 test true same-person IDs; 512-d FaceNet + 192-d ECAPA-TDNN).",
    ).replace(
        "privacy_epsilon_vs_eer.png",
        "clean_paired_privacy_epsilon_vs_eer.png",
    )
    with open(PB_MD, "w") as f:
        f.write(pb_txt)

    print(f"\nCompleted full clean paired 98-ID suite in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
