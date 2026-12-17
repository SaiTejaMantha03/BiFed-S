#!/usr/bin/env python3
"""5-Fold Identity-Disjoint Cross-Validation, Clean Baselines, and Identity Bootstrap CIs.

Evaluates 4 methods across 5 non-overlapping 10-ID test folds (covering 50 distinct
unseen test identities total) x 3 seeds (42, 123, 2024):
  1. Raw Frozen Cosine Baseline (no projection training)
  2. Local-Only Client MLP (10 isolated clients, no federation)
  3. Centralized Pooled MLP + ArcFace (upper bound)
  4. Federated MLP + ArcFace (FedProx, 10 identity-disjoint clients, 15 rounds)

Model selection, min-max fusion calibration, and fusion weights are fit strictly on
each fold's 10-ID validation split; the 10-ID test split is touched once.
Bootstrap 95% CIs are computed by resampling test IDENTITIES (not pairs).

Outputs:
  embedding_scores/clean_cv_baselines.json
  embedding_scores/clean_cv_baselines.md
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from fl_models import BiometricProjectionNet, compute_verification_metrics  # noqa: E402
from train_federated_flower_clean import (  # noqa: E402
    MODALITY_CFG,
    _l2_norm,
    build_model,
    calibrate_and_fuse,
    eval_embeddings,
    load_clean_split,
    partition_identity_disjoint,
    set_seed,
    train_local_with_weights,
)

OUT_JSON = os.path.join(ROOT, "embedding_scores", "clean_cv_baselines.json")
OUT_MD = os.path.join(ROOT, "embedding_scores", "clean_cv_baselines.md")


def load_full_clean_pool(modality: str) -> Tuple[np.ndarray, np.ndarray]:
    Xs, ys = [], []
    for sp in ("train", "val", "test"):
        X, y = load_clean_split(modality, sp)
        Xs.append(X)
        ys.append(y)
    return np.vstack(Xs).astype(np.float32), np.concatenate(ys).astype(np.int64)


def make_identity_folds(all_ids: np.ndarray, n_folds: int = 5, seed: int = 42) -> List[Dict[str, List[int]]]:
    """Create n_folds non-overlapping 50/10/10 identity-disjoint folds from 70 IDs."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(np.sort(all_ids))
    blocks = np.array_split(perm, 7)  # 7 blocks of 10 IDs each
    folds = []
    for k in range(n_folds):
        test_ids = blocks[k].tolist()
        val_ids = blocks[(k + 1) % 7].tolist()
        train_ids = [int(x) for b_i, b in enumerate(blocks) if b_i not in (k, (k + 1) % 7) for x in b.tolist()]
        assert set(train_ids).isdisjoint(set(val_ids))
        assert set(train_ids).isdisjoint(set(test_ids))
        assert set(val_ids).isdisjoint(set(test_ids))
        folds.append({"fold": k, "train_ids": train_ids, "val_ids": val_ids, "test_ids": test_ids})
    return folds


def _fedavg_states(updates: List[Tuple[Dict[str, torch.Tensor], int]]) -> Dict[str, torch.Tensor]:
    total = sum(n for _, n in updates)
    keys = updates[0][0].keys()
    out = {}
    for k in keys:
        acc = torch.zeros_like(updates[0][0][k], dtype=torch.float32)
        for st, n in updates:
            acc += st[k].float() * (n / total)
        out[k] = acc.to(updates[0][0][k].dtype)
    return out


def run_centralized_fold(
    Xtr: np.ndarray, ytr: np.ndarray,
    Xval: np.ndarray, yval: np.ndarray,
    Xte: np.ndarray, yte: np.ndarray,
    meta: Dict[str, Any], args: argparse.Namespace, seed: int, device: torch.device,
) -> Dict[str, Any]:
    set_seed(seed)
    model = build_model(meta).to(device)
    ds = TensorDataset(torch.from_numpy(Xtr).float(), torch.from_numpy(ytr).long())
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    crit = nn.CrossEntropyLoss()

    best_key, best_state = None, copy.deepcopy(model.state_dict())
    for _ in range(args.rounds * args.local_epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits, _ = model(xb, labels=yb)
            loss = crit(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            _, zv = model(torch.from_numpy(Xval).to(device), labels=None)
        vm = eval_embeddings(zv.cpu().numpy(), yval, seed=seed)
        key = (-vm["eer"], vm["roc_auc"])
        if best_key is None or key > best_key:
            best_key = key
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        _, zv = model(torch.from_numpy(Xval).to(device), labels=None)
        _, zt = model(torch.from_numpy(Xte).to(device), labels=None)
    zv_np, zt_np = zv.cpu().numpy(), zt.cpu().numpy()
    vm, vs = eval_embeddings(zv_np, yval, seed=seed, return_scores=True)
    tm, ts = eval_embeddings(zt_np, yte, seed=seed, return_scores=True)
    return {"val_metrics": vm, "test_metrics": tm, "val_scores": vs, "test_scores": ts, "test_embs": zt_np}


def run_federated_fold(
    Xtr: np.ndarray, ytr: np.ndarray,
    Xval: np.ndarray, yval: np.ndarray,
    Xte: np.ndarray, yte: np.ndarray,
    shards: List[np.ndarray],
    meta: Dict[str, Any], args: argparse.Namespace, seed: int, device: torch.device,
) -> Dict[str, Any]:
    set_seed(seed)
    global_model = build_model(meta).to(device)
    global_state = {k: v.cpu().clone() for k, v in global_model.state_dict().items()}
    best_key, best_state = None, copy.deepcopy(global_state)

    for _rnd in range(1, args.rounds + 1):
        updates = []
        for idx in shards:
            st, _ = train_local_with_weights(
                global_state, Xtr[idx], ytr[idx], meta,
                epochs=args.local_epochs, batch_size=args.batch_size,
                lr=args.lr, weight_decay=args.weight_decay,
                fedprox_mu=args.fedprox_mu, device=device,
            )
            updates.append((st, len(idx)))
        global_state = _fedavg_states(updates)
        global_model.load_state_dict(global_state)
        global_model.eval()
        with torch.no_grad():
            _, zv = global_model(torch.from_numpy(Xval).to(device), labels=None)
        vm = eval_embeddings(zv.cpu().numpy(), yval, seed=seed)
        key = (-vm["eer"], vm["roc_auc"])
        if best_key is None or key > best_key:
            best_key = key
            best_state = copy.deepcopy(global_state)

    global_model.load_state_dict(best_state)
    global_model.eval()
    with torch.no_grad():
        _, zv = global_model(torch.from_numpy(Xval).to(device), labels=None)
        _, zt = global_model(torch.from_numpy(Xte).to(device), labels=None)
    zv_np, zt_np = zv.cpu().numpy(), zt.cpu().numpy()
    vm, vs = eval_embeddings(zv_np, yval, seed=seed, return_scores=True)
    tm, ts = eval_embeddings(zt_np, yte, seed=seed, return_scores=True)
    return {"val_metrics": vm, "test_metrics": tm, "val_scores": vs, "test_scores": ts, "test_embs": zt_np}


def run_local_only_fold(
    Xtr: np.ndarray, ytr: np.ndarray,
    Xval: np.ndarray, yval: np.ndarray,
    Xte: np.ndarray, yte: np.ndarray,
    shards: List[np.ndarray],
    meta: Dict[str, Any], args: argparse.Namespace, seed: int, device: torch.device,
) -> Dict[str, Any]:
    """Train each client in isolation (no federation) and average unseen-test metrics."""
    set_seed(seed)
    init_state = {k: v.cpu().clone() for k, v in build_model(meta).state_dict().items()}
    client_val_metrics, client_test_metrics = [], []
    # Also evaluate average client embeddings (concatenated normalized per-client projections)
    client_val_embs, client_test_embs = [], []
    for idx in shards:
        st, _ = train_local_with_weights(
            init_state, Xtr[idx], ytr[idx], meta,
            epochs=args.rounds * args.local_epochs, batch_size=args.batch_size,
            lr=args.lr, weight_decay=args.weight_decay,
            fedprox_mu=0.0, device=device,
        )
        m = build_model(meta).to(device)
        m.load_state_dict(st)
        m.eval()
        with torch.no_grad():
            _, zv = m(torch.from_numpy(Xval).to(device), labels=None)
            _, zt = m(torch.from_numpy(Xte).to(device), labels=None)
        zv_np, zt_np = zv.cpu().numpy(), zt.cpu().numpy()
        client_val_embs.append(zv_np)
        client_test_embs.append(zt_np)
        client_val_metrics.append(eval_embeddings(zv_np, yval, seed=seed))
        client_test_metrics.append(eval_embeddings(zt_np, yte, seed=seed))

    # Mean single-client performance (what an isolated client actually achieves)
    avg_val = {k: float(np.mean([c[k] for c in client_val_metrics])) for k in client_val_metrics[0]}
    avg_test = {k: float(np.mean([c[k] for c in client_test_metrics])) for k in client_test_metrics[0]}
    # Also build score matrices for client #0 (or mean per-client scores) for fusion proxy
    # Use the best-on-val isolated client for fusion comparison
    best_c = min(range(len(shards)), key=lambda i: client_val_metrics[i]["eer"])
    _, vs = eval_embeddings(client_val_embs[best_c], yval, seed=seed, return_scores=True)
    _, ts = eval_embeddings(client_test_embs[best_c], yte, seed=seed, return_scores=True)
    return {"val_metrics": avg_val, "test_metrics": avg_test, "val_scores": vs, "test_scores": ts}


def identity_bootstrap_ci_folds(
    fold_records: List[Dict[str, Any]],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Bootstrap 95% CIs by resampling TEST IDENTITIES within each fold (zero cross-fold mixing)."""
    rng = np.random.default_rng(seed)
    prepped = []
    for rec in fold_records:
        f_norm = _l2_norm(rec["f_embs"])
        v_norm = _l2_norm(rec["v_embs"])
        yf, yv = rec["yf"], rec["yv"]
        ids = sorted(set(np.unique(yf).tolist()) & set(np.unique(yv).tolist()))
        prepped.append({
            "ids": ids,
            "f_by_id": {int(pid): f_norm[yf == pid] for pid in ids},
            "v_by_id": {int(pid): v_norm[yv == pid] for pid in ids},
            "w_face": float(rec["w_face"]),
        })

    f_aucs, f_eers, v_aucs, v_eers, m_aucs, m_eers = [], [], [], [], [], []
    for _ in range(n_boot):
        all_fg, all_fi, all_vg, all_vi, all_mg, all_mi = [], [], [], [], [], []
        for fd in prepped:
            ids = fd["ids"]
            n_ids = len(ids)
            sampled = rng.choice(ids, size=n_ids, replace=True)
            fg, fi, vg, vi = [], [], [], []
            for pid in sampled:
                ef = fd["f_by_id"][int(pid)]
                ev = fd["v_by_id"][int(pid)]
                if len(ef) >= 2 and len(ev) >= 2:
                    for _t in range(min(20, len(ef) * (len(ef) - 1) // 2)):
                        i_f = rng.choice(len(ef), size=2, replace=False)
                        i_v = rng.choice(len(ev), size=2, replace=False)
                        fg.append(float(np.dot(ef[i_f[0]], ef[i_f[1]])))
                        vg.append(float(np.dot(ev[i_v[0]], ev[i_v[1]])))
            n_imp_target = max(len(fg) * 2, 40)
            attempts = 0
            while len(fi) < n_imp_target and attempts < n_imp_target * 5:
                attempts += 1
                s1, s2 = rng.integers(0, n_ids, size=2)
                p1, p2 = int(sampled[s1]), int(sampled[s2])
                if p1 == p2:
                    continue
                e1f = fd["f_by_id"][p1][rng.integers(len(fd["f_by_id"][p1]))]
                e2f = fd["f_by_id"][p2][rng.integers(len(fd["f_by_id"][p2]))]
                e1v = fd["v_by_id"][p1][rng.integers(len(fd["v_by_id"][p1]))]
                e2v = fd["v_by_id"][p2][rng.integers(len(fd["v_by_id"][p2]))]
                fi.append(float(np.dot(e1f, e2f)))
                vi.append(float(np.dot(e1v, e2v)))

            fg_a, fi_a = np.asarray(fg), np.asarray(fi)
            vg_a, vi_a = np.asarray(vg), np.asarray(vi)
            f_all = np.concatenate([fg_a, fi_a])
            v_all = np.concatenate([vg_a, vi_a])
            wf = fd["w_face"]
            mg_a = wf * ((fg_a - f_all.min()) / max(f_all.max() - f_all.min(), 1e-12)) + (1.0 - wf) * (
                (vg_a - v_all.min()) / max(v_all.max() - v_all.min(), 1e-12)
            )
            mi_a = wf * ((fi_a - f_all.min()) / max(f_all.max() - f_all.min(), 1e-12)) + (1.0 - wf) * (
                (vi_a - v_all.min()) / max(v_all.max() - v_all.min(), 1e-12)
            )
            all_fg.append(fg_a); all_fi.append(fi_a)
            all_vg.append(vg_a); all_vi.append(vi_a)
            all_mg.append(mg_a); all_mi.append(mi_a)

        mf = compute_verification_metrics(np.concatenate(all_fg), np.concatenate(all_fi))
        mv = compute_verification_metrics(np.concatenate(all_vg), np.concatenate(all_vi))
        mm = compute_verification_metrics(np.concatenate(all_mg), np.concatenate(all_mi))
        f_aucs.append(mf["roc_auc"]); f_eers.append(mf["eer"])
        v_aucs.append(mv["roc_auc"]); v_eers.append(mv["eer"])
        m_aucs.append(mm["roc_auc"]); m_eers.append(mm["eer"])

    def _ci(arr: List[float]) -> Dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        return {
            "mean": float(a.mean()),
            "ci_low": float(np.percentile(a, 2.5)),
            "ci_high": float(np.percentile(a, 97.5)),
        }

    return {
        "face_auc": _ci(f_aucs), "face_eer": _ci(f_eers),
        "voice_auc": _ci(v_aucs), "voice_eer": _ci(v_eers),
        "fusion_auc": _ci(m_aucs), "fusion_eer": _ci(m_eers),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--clients", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--local-epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--arcface-scale", type=float, default=30.0)
    ap.add_argument("--arcface-margin", type=float, default=0.20)
    ap.add_argument("--fedprox-mu", type=float, default=0.01)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    device = torch.device("cpu")
    Xf_all, yf_all = load_full_clean_pool("face")
    Xv_all, yv_all = load_full_clean_pool("voice")
    assert set(np.unique(yf_all).tolist()) == set(np.unique(yv_all).tolist())
    folds = make_identity_folds(np.unique(yf_all), n_folds=args.folds, seed=42)

    methods = ("raw_frozen", "local_only", "centralized", "federated_fl")
    summary: Dict[str, Dict[str, List[float]]] = {
        m: {"face_auc": [], "face_eer": [], "voice_auc": [], "voice_eer": [], "fusion_auc": [], "fusion_eer": [], "w_face": []}
        for m in methods
    }

    # Accumulate per-fold out-of-fold unseen test embeddings (50 distinct test IDs!)
    fold_records: Dict[str, List[Dict[str, Any]]] = {
        "raw_frozen": [], "centralized": [], "federated_fl": []
    }

    t0 = time.time()
    for fold_info in folds:
        k = fold_info["fold"]
        tr_ids, va_ids, te_ids = fold_info["train_ids"], fold_info["val_ids"], fold_info["test_ids"]
        print(f"\n--- Fold {k+1}/{args.folds} | Test IDs={te_ids} ---")

        def _slice(X, y, ids):
            mask = np.isin(y, ids)
            return X[mask], y[mask]

        Xf_tr, yf_tr_raw = _slice(Xf_all, yf_all, tr_ids)
        Xf_va, yf_va = _slice(Xf_all, yf_all, va_ids)
        Xf_te, yf_te = _slice(Xf_all, yf_all, te_ids)
        Xv_tr, yv_tr_raw = _slice(Xv_all, yv_all, tr_ids)
        Xv_va, yv_va = _slice(Xv_all, yv_all, va_ids)
        Xv_te, yv_te = _slice(Xv_all, yv_all, te_ids)

        # 1. Raw frozen cosine baseline
        rf_vm, rf_vs = eval_embeddings(Xf_va, yf_va, seed=42, return_scores=True)
        rf_tm, rf_ts = eval_embeddings(Xf_te, yf_te, seed=42, return_scores=True)
        rv_vm, rv_vs = eval_embeddings(Xv_va, yv_va, seed=42, return_scores=True)
        rv_tm, rv_ts = eval_embeddings(Xv_te, yv_te, seed=42, return_scores=True)
        raw_fuse = calibrate_and_fuse(rf_vs, rv_vs, rf_ts, rv_ts)
        summary["raw_frozen"]["face_auc"].append(rf_tm["roc_auc"])
        summary["raw_frozen"]["face_eer"].append(rf_tm["eer"])
        summary["raw_frozen"]["voice_auc"].append(rv_tm["roc_auc"])
        summary["raw_frozen"]["voice_eer"].append(rv_tm["eer"])
        summary["raw_frozen"]["fusion_auc"].append(raw_fuse["test_metrics"]["roc_auc"])
        summary["raw_frozen"]["fusion_eer"].append(raw_fuse["test_metrics"]["eer"])
        summary["raw_frozen"]["w_face"].append(raw_fuse["w_face"])
        fold_records["raw_frozen"].append({
            "f_embs": Xf_te, "yf": yf_te, "v_embs": Xv_te, "yv": yv_te, "w_face": raw_fuse["w_face"],
        })

        # Encode training IDs 0..49
        classes = np.sort(np.unique(yf_tr_raw))
        cls_map = {int(c): i for i, c in enumerate(classes)}
        yf_tr = np.array([cls_map[int(v)] for v in yf_tr_raw], dtype=np.int64)
        yv_tr = np.array([cls_map[int(v)] for v in yv_tr_raw], dtype=np.int64)

        f_shards = partition_identity_disjoint(yf_tr, args.clients)
        v_shards = partition_identity_disjoint(yv_tr, args.clients)
        f_meta = {
            "in_dim": int(Xf_tr.shape[1]), "hidden_dim": MODALITY_CFG["face"]["hidden_dim"],
            "emb_dim": MODALITY_CFG["face"]["emb_dim"], "num_classes": len(classes),
            "dropout": args.dropout, "arcface_scale": args.arcface_scale, "arcface_margin": args.arcface_margin,
        }
        v_meta = {
            "in_dim": int(Xv_tr.shape[1]), "hidden_dim": MODALITY_CFG["voice"]["hidden_dim"],
            "emb_dim": MODALITY_CFG["voice"]["emb_dim"], "num_classes": len(classes),
            "dropout": args.dropout, "arcface_scale": args.arcface_scale, "arcface_margin": args.arcface_margin,
        }

        for seed in args.seeds:
            loc_f = run_local_only_fold(Xf_tr, yf_tr, Xf_va, yf_va, Xf_te, yf_te, f_shards, f_meta, args, seed, device)
            loc_v = run_local_only_fold(Xv_tr, yv_tr, Xv_va, yv_va, Xv_te, yv_te, v_shards, v_meta, args, seed, device)
            loc_fuse = calibrate_and_fuse(loc_f["val_scores"], loc_v["val_scores"], loc_f["test_scores"], loc_v["test_scores"])
            summary["local_only"]["face_auc"].append(loc_f["test_metrics"]["roc_auc"])
            summary["local_only"]["face_eer"].append(loc_f["test_metrics"]["eer"])
            summary["local_only"]["voice_auc"].append(loc_v["test_metrics"]["roc_auc"])
            summary["local_only"]["voice_eer"].append(loc_v["test_metrics"]["eer"])
            summary["local_only"]["fusion_auc"].append(loc_fuse["test_metrics"]["roc_auc"])
            summary["local_only"]["fusion_eer"].append(loc_fuse["test_metrics"]["eer"])
            summary["local_only"]["w_face"].append(loc_fuse["w_face"])

            cent_f = run_centralized_fold(Xf_tr, yf_tr, Xf_va, yf_va, Xf_te, yf_te, f_meta, args, seed, device)
            cent_v = run_centralized_fold(Xv_tr, yv_tr, Xv_va, yv_va, Xv_te, yv_te, v_meta, args, seed, device)
            cent_fuse = calibrate_and_fuse(cent_f["val_scores"], cent_v["val_scores"], cent_f["test_scores"], cent_v["test_scores"])
            summary["centralized"]["face_auc"].append(cent_f["test_metrics"]["roc_auc"])
            summary["centralized"]["face_eer"].append(cent_f["test_metrics"]["eer"])
            summary["centralized"]["voice_auc"].append(cent_v["test_metrics"]["roc_auc"])
            summary["centralized"]["voice_eer"].append(cent_v["test_metrics"]["eer"])
            summary["centralized"]["fusion_auc"].append(cent_fuse["test_metrics"]["roc_auc"])
            summary["centralized"]["fusion_eer"].append(cent_fuse["test_metrics"]["eer"])
            summary["centralized"]["w_face"].append(cent_fuse["w_face"])

            fl_f = run_federated_fold(Xf_tr, yf_tr, Xf_va, yf_va, Xf_te, yf_te, f_shards, f_meta, args, seed, device)
            fl_v = run_federated_fold(Xv_tr, yv_tr, Xv_va, yv_va, Xv_te, yv_te, v_shards, v_meta, args, seed, device)
            fl_fuse = calibrate_and_fuse(fl_f["val_scores"], fl_v["val_scores"], fl_f["test_scores"], fl_v["test_scores"])
            summary["federated_fl"]["face_auc"].append(fl_f["test_metrics"]["roc_auc"])
            summary["federated_fl"]["face_eer"].append(fl_f["test_metrics"]["eer"])
            summary["federated_fl"]["voice_auc"].append(fl_v["test_metrics"]["roc_auc"])
            summary["federated_fl"]["voice_eer"].append(fl_v["test_metrics"]["eer"])
            summary["federated_fl"]["fusion_auc"].append(fl_fuse["test_metrics"]["roc_auc"])
            summary["federated_fl"]["fusion_eer"].append(fl_fuse["test_metrics"]["eer"])
            summary["federated_fl"]["w_face"].append(fl_fuse["w_face"])

            if seed == args.seeds[0]:
                fold_records["centralized"].append({
                    "f_embs": cent_f["test_embs"], "yf": yf_te,
                    "v_embs": cent_v["test_embs"], "yv": yv_te, "w_face": cent_fuse["w_face"],
                })
                fold_records["federated_fl"].append({
                    "f_embs": fl_f["test_embs"], "yf": yf_te,
                    "v_embs": fl_v["test_embs"], "yv": yv_te, "w_face": fl_fuse["w_face"],
                })

        print(
            f"  Raw Fusion EER={raw_fuse['test_metrics']['eer']*100:.2f}% | "
            f"LocalOnly={loc_fuse['test_metrics']['eer']*100:.2f}% | "
            f"Centralized={cent_fuse['test_metrics']['eer']*100:.2f}% | "
            f"FL={fl_fuse['test_metrics']['eer']*100:.2f}%"
        )

    # Identity-level bootstrap 95% CIs within each fold, pooled across 50 unseen test IDs
    boot_raw = identity_bootstrap_ci_folds(fold_records["raw_frozen"], n_boot=args.n_boot)
    boot_cent = identity_bootstrap_ci_folds(fold_records["centralized"], n_boot=args.n_boot)
    boot_fl = identity_bootstrap_ci_folds(fold_records["federated_fl"], n_boot=args.n_boot)

    agg = {}
    for m in methods:
        agg[m] = {
            k: {
                "mean": float(np.mean(v)),
                "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                "n": len(v),
            }
            for k, v in summary[m].items()
        }

    payload = {
        "config": vars(args),
        "elapsed_sec": round(time.time() - t0, 2),
        "folds": folds,
        "aggregated": agg,
        "identity_bootstrap_95ci_50ids": {
            "raw_frozen": boot_raw,
            "centralized": boot_cent,
            "federated_fl": boot_fl,
        },
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)

    def _ms(d):
        return f"{d['mean']*100:.2f}% ± {d['std']*100:.2f}%"

    lines = [
        "# BiFed-S 5-Fold Identity-Disjoint CV & Clean Baselines Report",
        "",
        f"- **Protocol:** {args.folds} non-overlapping 50/10/10 identity folds (50 distinct unseen test IDs total) × {len(args.seeds)} seeds (`{args.seeds}`), {args.clients} identity-disjoint clients, {args.rounds} rounds × {args.local_epochs} local epochs, `FedProx mu={args.fedprox_mu}`.",
        "- **Note:** Multimodal fusion across the 70-ID splits uses chimeric index-paired identities (methodology demo only).",
        "",
        "## 1. Cross-Fold Open-Set Test Results (Mean ± Std across Folds × Seeds)",
        "",
        "| Method | Face AUC | Face EER | Voice AUC | Voice EER | Fusion AUC | Fusion EER |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "raw_frozen": "Raw Frozen Cosine (4096-d / 192-d)",
        "local_only": "Local-Only Client MLP (no FL)",
        "centralized": "Centralized Pooled MLP + ArcFace",
        "federated_fl": "Federated FL (`FedProx` MLP + ArcFace)",
    }
    for m in methods:
        a = agg[m]
        lines.append(
            f"| {labels[m]} | {_ms(a['face_auc'])} | {_ms(a['face_eer'])} | "
            f"{_ms(a['voice_auc'])} | {_ms(a['voice_eer'])} | {_ms(a['fusion_auc'])} | {_ms(a['fusion_eer'])} |"
        )

    lines += [
        "",
        f"## 2. Identity-Level Bootstrap 95% CIs ({args.n_boot} Identity Resamples across 50 Out-of-Fold Test IDs)",
        "",
        "| Method | Face EER (95% CI) | Voice EER (95% CI) | Fusion AUC (95% CI) | Fusion EER (95% CI) |",
        "|---|---:|---:|---:|---:|",
    ]
    for m, lbl in (("raw_frozen", "Raw Frozen Cosine"), ("centralized", "Centralized MLP"), ("federated_fl", "Federated FL (`FedProx`)")):
        b = payload["identity_bootstrap_95ci_50ids"][m]
        lines.append(
            f"| {lbl} | {b['face_eer']['mean']*100:.2f}% [{b['face_eer']['ci_low']*100:.2f}%, {b['face_eer']['ci_high']*100:.2f}%] | "
            f"{b['voice_eer']['mean']*100:.2f}% [{b['voice_eer']['ci_low']*100:.2f}%, {b['voice_eer']['ci_high']*100:.2f}%] | "
            f"{b['fusion_auc']['mean']*100:.2f}% [{b['fusion_auc']['ci_low']*100:.2f}%, {b['fusion_auc']['ci_high']*100:.2f}%] | "
            f"{b['fusion_eer']['mean']*100:.2f}% [{b['fusion_eer']['ci_low']*100:.2f}%, {b['fusion_eer']['ci_high']*100:.2f}%] |"
        )

    lines.append("")
    with open(OUT_MD, "w") as f:
        f.write("\n".join(lines))
    print(f"\nSaved {OUT_JSON} and {OUT_MD} ({payload['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
