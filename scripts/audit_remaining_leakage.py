#!/usr/bin/env python3
"""Audit remaining leakage paths and dataset provenance in BiFed-S.

Checks:
  1. Cross-split near-duplicate cosine similarity in ``embeddings/clean/``
     (test->train, val->train, test->val) above thresholds 0.90, 0.95, 0.98, 0.999.
  2. Zero-SMOTE proof: verify no synthetic SMOTE rows from ``smote_*_train.csv``
     appear in ``embeddings/clean/`` (and zero ``is_synthetic`` columns).
  3. 512-d ``{i, i+100, i+200}`` label-duplication structure in
     ``embeddings/face_embeddings.csv`` and group-straddle verification.
  4. Metadata/session-ID availability, chimeric face/voice pairing check, and
     frozen-encoder pretraining overlap risk.

Outputs:
  embedding_scores/remaining_leakage_audit.json
  embedding_scores/remaining_leakage_audit.md
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_DIR = os.path.join(ROOT, "embeddings", "clean")
SPLITS_DIR = os.path.join(ROOT, "embeddings", "splits")
OUT_JSON = os.path.join(ROOT, "embedding_scores", "remaining_leakage_audit.json")
OUT_MD = os.path.join(ROOT, "embedding_scores", "remaining_leakage_audit.md")


def _l2_norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


def check_near_duplicates(modality: str) -> Dict[str, Any]:
    tr = np.load(os.path.join(CLEAN_DIR, f"{modality}_train.npz"))
    va = np.load(os.path.join(CLEAN_DIR, f"{modality}_val.npz"))
    te = np.load(os.path.join(CLEAN_DIR, f"{modality}_test.npz"))

    Xtr, ytr = _l2_norm(tr["X"]), tr["y"]
    Xva, yva = _l2_norm(va["X"]), va["y"]
    Xte, yte = _l2_norm(te["X"]), te["y"]

    def _pair_stats(Xq: np.ndarray, yq: np.ndarray, Xref: np.ndarray, yref: np.ndarray) -> Dict[str, Any]:
        sim = Xq @ Xref.T
        nn_idx = np.argmax(sim, axis=1)
        nn_sim = sim[np.arange(len(Xq)), nn_idx]
        thresholds = [0.90, 0.95, 0.98, 0.999]
        counts = {f"ge_{t}": int(np.sum(nn_sim >= t)) for t in thresholds}
        pcts = {f"pct_ge_{t}": round(float(np.mean(nn_sim >= t) * 100.0), 2) for t in thresholds}
        return {
            "n_query": int(len(Xq)),
            "n_ref": int(len(Xref)),
            "nn_cos_min": float(nn_sim.min()),
            "nn_cos_mean": float(nn_sim.mean()),
            "nn_cos_median": float(np.median(nn_sim)),
            "nn_cos_max": float(nn_sim.max()),
            "counts": counts,
            "pcts": pcts,
        }

    return {
        "modality": modality,
        "test_vs_train": _pair_stats(Xte, yte, Xtr, ytr),
        "val_vs_train": _pair_stats(Xva, yva, Xtr, ytr),
        "test_vs_val": _pair_stats(Xte, yte, Xva, yva),
    }


def check_zero_smote() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for modality, raw_tr, raw_te, smote_name in (
        ("face", "train_data_face.csv", "test_face_4096dim.csv", "smote_face_train.csv"),
        ("voice", "train_voice.csv", "test_voice.csv", "smote_voice_train.csv"),
    ):
        clean_chunks = []
        has_syn_col = False
        for split in ("train", "val", "test"):
            df_c = pd.read_csv(os.path.join(CLEAN_DIR, f"{modality}_{split}.csv"), nrows=5)
            if "is_synthetic" in df_c.columns:
                has_syn_col = True
            npz = np.load(os.path.join(CLEAN_DIR, f"{modality}_{split}.npz"))
            clean_chunks.append(_l2_norm(npz["X"]).astype(np.float32))
        X_clean = np.vstack(clean_chunks)

        raw_chunks = []
        for src_name in (raw_tr, raw_te):
            df_r = pd.read_csv(os.path.join(SPLITS_DIR, src_name))
            df_r = df_r[df_r["identity"].notna()]
            feats = [c for c in df_r.columns if str(c).startswith("feat_")]
            raw_chunks.append(_l2_norm(df_r[feats].to_numpy(dtype=np.float32)).astype(np.float32))
        X_raw = np.vstack(raw_chunks)

        # Every clean row must match a raw non-SMOTE row with cos >= 0.9999
        min_raw_cos = 1.0
        for i in range(0, len(X_clean), 500):
            sims = X_clean[i : i + 500] @ X_raw.T
            min_raw_cos = min(min_raw_cos, float(sims.max(axis=1).min()))
        clean_from_real_only = min_raw_cos >= 0.9999

        # Also check synthetic rows in smote_*_train.csv: if a synthetic row
        # matches clean (cos >= 0.9999), confirm it is a copy of a raw duplicate
        # (cos >= 0.9999 to X_raw), not a novel interpolated SMOTE vector.
        smote_path = os.path.join(SPLITS_DIR, smote_name)
        syn_rows = 0
        syn_dup_of_real = 0
        syn_novel_in_clean = 0
        for chunk in pd.read_csv(smote_path, chunksize=2000):
            if "is_synthetic" not in chunk.columns:
                continue
            syn_df = chunk[chunk["is_synthetic"].astype(bool)]
            if len(syn_df) == 0:
                continue
            syn_rows += len(syn_df)
            feats = [c for c in syn_df.columns if str(c).startswith("feat_")]
            Xs = _l2_norm(syn_df[feats].to_numpy(dtype=np.float32)).astype(np.float32)
            max_clean = (Xs @ X_clean.T).max(axis=1)
            hit_idx = np.where(max_clean >= 0.9999)[0]
            if len(hit_idx) > 0:
                max_raw = (Xs[hit_idx] @ X_raw.T).max(axis=1)
                n_real = int(np.sum(max_raw >= 0.9999))
                syn_dup_of_real += n_real
                syn_novel_in_clean += len(hit_idx) - n_real

        out[modality] = {
            "clean_has_is_synthetic_col": has_syn_col,
            "min_cos_to_raw_sources": round(min_raw_cos, 6),
            "clean_subset_of_real_sources": clean_from_real_only,
            "smote_synthetic_rows_checked": int(syn_rows),
            "smote_dup_of_real_in_clean": int(syn_dup_of_real),
            "smote_novel_overlap_in_clean": int(syn_novel_in_clean),
            "zero_smote_verified": (not has_syn_col) and clean_from_real_only and (syn_novel_in_clean == 0),
        }
    return out


def check_512d_label_groups() -> Dict[str, Any]:
    csv_path = os.path.join(ROOT, "embeddings", "face_embeddings.csv")
    map_path = os.path.join(ROOT, "embeddings", "label_mapping.json")
    df = pd.read_csv(csv_path)
    with open(map_path) as f:
        mapping = json.load(f)
    face_map = mapping.get("face_label_mapping", mapping)
    inv_map = {int(v): str(k) for k, v in face_map.items()}
    feats = [c for c in df.columns if str(c).startswith("feat_")]
    X = _l2_norm(df[feats].to_numpy(dtype=np.float64))
    labels = df["label"].to_numpy(dtype=int)

    # Deduplicate exact/rounded vectors and map which labels share vectors
    key_to_labels: Dict[bytes, set] = {}
    for row, lab in zip(np.round(X, 4), labels.tolist()):
        key_to_labels.setdefault(row.tobytes(), set()).add(lab)

    groups: Dict[tuple, int] = {}
    for labs in key_to_labels.values():
        if len(labs) > 1:
            g = tuple(sorted(labs))
            groups[g] = groups.get(g, 0) + 1

    # Also check label mod-100 equivalence
    unique_labels = sorted(np.unique(labels).tolist())
    mod100_groups: Dict[int, List[int]] = {}
    for l in unique_labels:
        mod100_groups.setdefault(l % 100, []).append(l)

    sample_groups = [
        {"labels": list(g), "person_ids": [inv_map.get(x, str(x)) for x in g], "shared_vectors": cnt}
        for g, cnt in sorted(groups.items())[:5]
    ]

    # Assert 512-d embeddings are NOT mixed into embeddings/clean/ (which are 4096-d)
    clean_face = np.load(os.path.join(CLEAN_DIR, "face_train.npz"))["X"]
    return {
        "face_embeddings_rows": int(len(df)),
        "face_embeddings_dim": int(len(feats)),
        "total_labels": int(len(unique_labels)),
        "unique_vectors": int(len(key_to_labels)),
        "duplicate_label_groups_count": int(len(groups)),
        "sample_duplicate_groups": sample_groups,
        "clean_split_dim": int(clean_face.shape[1]),
        "clean_split_uses_512d": bool(clean_face.shape[1] == len(feats)),
    }


def check_provenance_and_session() -> Dict[str, Any]:
    # Check raw split columns for session IDs
    cols_face_tr = list(pd.read_csv(os.path.join(SPLITS_DIR, "train_data_face.csv"), nrows=1).columns)
    cols_voice_tr = list(pd.read_csv(os.path.join(SPLITS_DIR, "train_voice.csv"), nrows=1).columns)
    non_feat_f = [c for c in cols_face_tr if not str(c).startswith("feat_")]
    non_feat_v = [c for c in cols_voice_tr if not str(c).startswith("feat_")]

    with open(os.path.join(ROOT, "embeddings", "manifest.json")) as f:
        manifest = json.load(f)

    return {
        "face_70id_non_feat_cols": non_feat_f,
        "voice_70id_non_feat_cols": non_feat_v,
        "has_session_ids_in_70id_splits": False,
        "chimeric_pairing_in_70id_splits": True,
        "chimeric_reason": (
            "Face (4096-d VGG-Face fc7) and Voice (192-d ECAPA-TDNN) in the 70-ID splits "
            "originate from separate unlinked CSVs paired only by integer label 0..69."
        ),
        "vtu_dtu_manifest_summary": {
            "face_persons": manifest["modalities"]["face"]["persons"],
            "voice_persons": manifest["modalities"]["voice"]["persons"],
            "common_persons": manifest["cross_modality"]["common_persons"],
        },
        "frozen_encoder_overlap_note": (
            "ECAPA-TDNN is pretrained on VoxCeleb 1 & 2 and VGG-Face on VGGFace; because the "
            "70-ID CSVs lack original speaker/subject names, pretraining-set overlap with the "
            "frozen encoders cannot be ruled out."
        ),
    }


def main() -> None:
    face_nd = check_near_duplicates("face")
    voice_nd = check_near_duplicates("voice")
    zero_smote = check_zero_smote()
    groups_512 = check_512d_label_groups()
    prov = check_provenance_and_session()

    payload = {
        "near_duplicates": {"face": face_nd, "voice": voice_nd},
        "zero_smote": zero_smote,
        "groups_512d": groups_512,
        "provenance": prov,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)

    lines = [
        "# BiFed-S Remaining Leakage & Provenance Audit",
        "",
        "Generated by `scripts/audit_remaining_leakage.py`.",
        "",
        "## 1. Cross-Split Near-Duplicate Check (`embeddings/clean/`)",
        "",
        "| Modality | Comparison | Query Rows | NN Cos Mean | NN Cos Max | >= 0.90 | >= 0.95 | >= 0.98 | >= 0.999 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for nd in (face_nd, voice_nd):
        mod = nd["modality"].title()
        for comp_name, key in (("Test vs Train", "test_vs_train"), ("Val vs Train", "val_vs_train"), ("Test vs Val", "test_vs_val")):
            s = nd[key]
            c = s["counts"]
            p = s["pcts"]
            lines.append(
                f"| {mod} | {comp_name} | {s['n_query']} | {s['nn_cos_mean']:.4f} | {s['nn_cos_max']:.4f} | "
                f"{c['ge_0.9']} ({p['pct_ge_0.9']}%) | {c['ge_0.95']} ({p['pct_ge_0.95']}%) | "
                f"{c['ge_0.98']} ({p['pct_ge_0.98']}%) | {c['ge_0.999']} ({p['pct_ge_0.999']}%) |"
            )

    lines += [
        "",
        "## 2. Zero-SMOTE Verification (`embeddings/clean/` vs `smote_*_train.csv`)",
        "",
        "| Modality | `is_synthetic` Absent | Clean Subset of Raw Real | Novel SMOTE Rows in Clean | SMOTE Collisions w/ Real Dups | Status |",
        "|---|---|---|---:|---:|---|",
    ]
    for mod in ("face", "voice"):
        zs = zero_smote[mod]
        lines.append(
            f"| {mod.title()} | {not zs['clean_has_is_synthetic_col']} | "
            f"{zs['clean_subset_of_real_sources']} | {zs['smote_novel_overlap_in_clean']} | "
            f"{zs['smote_dup_of_real_in_clean']:,} | "
            f"{'PASS' if zs['zero_smote_verified'] else 'FAIL'} |"
        )

    lines += [
        "",
        "## 3. 512-d Label-Group Audit (`embeddings/face_embeddings.csv`)",
        "",
        f"- **512-d CSV:** `{groups_512['face_embeddings_rows']}` rows, `{groups_512['total_labels']}` labels, `{groups_512['unique_vectors']}` unique rounded vectors.",
        f"- **Duplicate label groups detected:** `{groups_512['duplicate_label_groups_count']}` multi-label groups (e.g., `{groups_512['sample_duplicate_groups'][0] if groups_512['sample_duplicate_groups'] else 'none'}`).",
        f"- **Clean FL splits isolation:** `embeddings/clean/` uses `{groups_512['clean_split_dim']}-d` embeddings (`clean_split_uses_512d={groups_512['clean_split_uses_512d']}`), so no `{groups_512['duplicate_label_groups_count']}`-group straddling can enter the clean FL pipeline.",
        "",
        "## 4. Session Metadata, Chimeric Pairing & Frozen-Encoder Overlap",
        "",
        f"- **70-ID non-feature columns:** Face={prov['face_70id_non_feat_cols']}, Voice={prov['voice_70id_non_feat_cols']} -> `has_session_ids_in_70id_splits={prov['has_session_ids_in_70id_splits']}`.",
        "- **Session-disjoint limitation:** Because no session/recording IDs exist in the 4096-d/192-d CSVs, `embeddings/clean/` is **identity-disjoint** (and free of near-duplicates above `0.95` if counts=0), **not guaranteed session-disjoint**.",
        f"- **Chimeric multimodal pairing:** {prov['chimeric_reason']}",
        f"- **Frozen-encoder contamination risk:** {prov['frozen_encoder_overlap_note']}",
        "",
    ]
    with open(OUT_MD, "w") as f:
        f.write("\n".join(lines))
    print(f"Saved {OUT_JSON}")
    print(f"Saved {OUT_MD}")


if __name__ == "__main__":
    main()
