#!/usr/bin/env python3
"""Leakage-free Flower federated training + honest evaluation protocol for BiFed-S.

Fixes the issues found by ``scripts/audit_leakage.py``:
  * Uses identity-disjoint train/val/test splits from ``embeddings/clean``
    (val/test identities are unseen during training -> open-set verification).
  * No global SMOTE. Clients use class-weighted cross-entropy on their own
    local shard and (by default) identity-disjoint client partitions.
  * Model selection uses ONLY the validation split. Test is evaluated once
    at the end.
  * Thresholds and fusion calibration/weights are fixed on validation and
    then applied to test.
  * Adds a centralized upper-bound baseline trained on pooled training data.
  * Runs multiple seeds and reports mean +/- std.

Usage:
    ./venv/bin/python scripts/train_federated_flower_clean.py \
        --modality both --clients 10 --rounds 15 --local-epochs 2 \
        --partition identity --strategy fedprox --fedprox-mu 0.01 \
        --seeds 42 123 2024
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import flwr as fl  # noqa: E402
from flwr.common import NDArrays, Scalar, ndarrays_to_parameters  # noqa: E402
from flwr.server import ServerConfig  # noqa: E402
from flwr.server.strategy import FedAvg, FedProx  # noqa: E402
from flwr.simulation import start_simulation  # noqa: E402

from byzantine_aggregation import ByzantineRobustStrategy  # noqa: E402
from fl_models import (  # noqa: E402
    BiometricProjectionNet,
    compute_verification_metrics,
)

CLEAN_DIR = os.path.join(ROOT, "embeddings", "clean")
OUT_DIR = os.path.join(ROOT, "models", "federated_clean")
REPORT_PATH = os.path.join(ROOT, "embedding_scores", "federated_clean_report.md")
BYZ_REPORT_PATH = os.path.join(ROOT, "embedding_scores", "byzantine_aggregation_report.md")
BYZ_HISTORY_PATH = os.path.join(OUT_DIR, "byzantine_benchmark.json")
HISTORY_PATH = os.path.join(OUT_DIR, "federated_clean_history.json")
MANIFEST_PATH = os.path.join(CLEAN_DIR, "split_manifest.json")

MODALITY_CFG = {
    "face": {"hidden_dim": 256, "emb_dim": 128},
    "voice": {"hidden_dim": 192, "emb_dim": 128},
}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Clean split loading
# ---------------------------------------------------------------------------
def load_clean_split(modality: str, split: str):
    path = os.path.join(CLEAN_DIR, f"{modality}_{split}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing {path}; run scripts/build_clean_splits.py first"
        )
    data = np.load(path)
    return data["X"].astype(np.float32), data["y"].astype(np.int64)


def build_model(meta: Dict[str, Any]) -> BiometricProjectionNet:
    return BiometricProjectionNet(
        in_dim=meta["in_dim"],
        num_classes=meta["num_classes"],
        hidden_dim=meta["hidden_dim"],
        emb_dim=meta["emb_dim"],
        dropout=meta["dropout"],
        scale=meta["arcface_scale"],
        margin=meta["arcface_margin"],
    )


def state_to_ndarrays(model: nn.Module, decouple_head: bool = False) -> NDArrays:
    target = model.encoder if decouple_head else model
    return [
        v.detach().cpu().numpy().astype(np.float32, copy=False)
        for v in target.state_dict().values()
    ]


def ndarrays_to_state(
    model: nn.Module, arrays: NDArrays, decouple_head: bool = False
) -> None:
    target = model.encoder if decouple_head else model
    items = list(target.state_dict().items())
    if len(items) != len(arrays):
        raise ValueError(f"Parameter count mismatch: {len(items)} vs {len(arrays)}")
    new_state = {}
    for (key, ref), arr in zip(items, arrays):
        t = torch.from_numpy(np.asarray(arr))
        if tuple(t.shape) != tuple(ref.shape):
            raise ValueError(f"Shape mismatch for {key}: {tuple(ref.shape)} vs {tuple(t.shape)}")
        new_state[key] = t.to(dtype=ref.dtype, device=ref.device)
    target.load_state_dict(new_state, strict=True)


def state_to_cpu_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def apply_ldp_to_encoder_delta(
    local_state: Dict[str, torch.Tensor],
    global_state: Dict[str, torch.Tensor],
    clip_norm: float,
    noise_sigma: float,
) -> Dict[str, torch.Tensor]:
    """Clip L2 norm of encoder parameter delta and add calibrated Gaussian LDP noise."""
    enc_keys = [k for k in local_state if k.startswith("encoder.")]
    deltas = [local_state[k] - global_state[k] for k in enc_keys]
    total_norm = float(
        torch.sqrt(sum(torch.sum(d.float() ** 2) for d in deltas)).item()
    )
    scale = min(1.0, clip_norm / max(total_norm, 1e-12)) if clip_norm > 0 else 1.0
    out = dict(local_state)
    std = noise_sigma * (clip_norm if clip_norm > 0 else total_norm)
    for k, d in zip(enc_keys, deltas):
        clipped = d * scale
        if noise_sigma > 0.0:
            clipped = clipped + torch.randn_like(clipped) * std
        out[k] = global_state[k] + clipped
    return out


def verify_disjoint_splits() -> Dict[str, Any]:
    """Programmatically assert zero identity overlap across train/val/test."""
    checks: Dict[str, Any] = {}
    for modality in ("face", "voice"):
        _, y_tr = load_clean_split(modality, "train")
        _, y_va = load_clean_split(modality, "val")
        _, y_te = load_clean_split(modality, "test")
        tr_ids = {int(v) for v in np.unique(y_tr)}
        va_ids = {int(v) for v in np.unique(y_va)}
        te_ids = {int(v) for v in np.unique(y_te)}
        assert tr_ids.isdisjoint(va_ids), f"{modality}: train/val ID leakage!"
        assert tr_ids.isdisjoint(te_ids), f"{modality}: train/test ID leakage!"
        assert va_ids.isdisjoint(te_ids), f"{modality}: val/test ID leakage!"
        checks[modality] = {
            "train_ids": len(tr_ids),
            "val_ids": len(va_ids),
            "test_ids": len(te_ids),
            "train_val_disjoint": True,
            "train_test_disjoint": True,
            "val_test_disjoint": True,
        }
    return checks


# ---------------------------------------------------------------------------
# Identity-disjoint / Dirichlet partition
# ---------------------------------------------------------------------------
def partition_identity_disjoint(y: np.ndarray, num_clients: int) -> List[np.ndarray]:
    """Assign whole training identities to clients, balanced by sample count."""
    ids = np.unique(y)
    counts = {int(pid): int((y == pid).sum()) for pid in ids}
    # Put largest identities first, assign to currently smallest client.
    order = sorted(ids, key=lambda pid: (-counts[int(pid)], int(pid)))
    client_ids: List[List[int]] = [[] for _ in range(num_clients)]
    client_sizes = [0] * num_clients
    # Round-robin if more clients than IDs; otherwise greedy by size.
    for pid in order:
        k = min(range(num_clients), key=lambda i: (client_sizes[i], len(client_ids[i]), i))
        client_ids[k].append(int(pid))
        client_sizes[k] += counts[int(pid)]
    shards = []
    for k, pids in enumerate(client_ids):
        idx = np.where(np.isin(y, pids))[0]
        shards.append(idx.astype(np.int64))
    return shards


def partition_dirichlet(
    y: np.ndarray, num_clients: int, alpha: float, seed: int
) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    client_indices: List[List[int]] = [[] for _ in range(num_clients)]
    for c in classes:
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        probs = rng.dirichlet(np.repeat(alpha, num_clients))
        cuts = (np.cumsum(probs)[:-1] * len(idx)).astype(int)
        for k, part in enumerate(np.split(idx, cuts)):
            client_indices[k].extend(part.tolist())
    out = []
    for ci in client_indices:
        arr = np.asarray(ci, dtype=np.int64)
        rng.shuffle(arr)
        out.append(arr)
    return out


def partition_iid(y: np.ndarray, num_clients: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    rng.shuffle(idx)
    return [part.astype(np.int64) for part in np.array_split(idx, num_clients)]


# ---------------------------------------------------------------------------
# Verification / pair sampling helpers
# ---------------------------------------------------------------------------
def _l2_norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


def sample_pair_scores(
    embeddings: np.ndarray, labels: np.ndarray, max_genuine: int = 5000, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic genuine/impostor cosine score sampling."""
    rng = np.random.default_rng(seed)
    embs = _l2_norm(embeddings)
    by_id = {int(pid): embs[labels == pid] for pid in np.unique(labels)}
    gen_pool: List[float] = []
    for pid in sorted(by_id):
        vecs = by_id[pid]
        if len(vecs) >= 2:
            sims = vecs @ vecs.T
            iu = np.triu_indices(len(vecs), k=1)
            gen_pool.extend(sims[iu].tolist())
    if not gen_pool:
        raise ValueError("No identity has >= 2 samples; cannot compute genuine scores")
    gen = np.asarray(gen_pool, dtype=np.float64)
    if len(gen) > max_genuine:
        gen = gen[rng.choice(len(gen), size=max_genuine, replace=False)]
    pids = sorted(by_id)
    if len(pids) < 2:
        raise ValueError("Need >= 2 identities for impostor scores")
    imp = []
    for _ in range(len(gen) * 3):
        p1, p2 = rng.choice(pids, size=2, replace=False)
        e1 = by_id[int(p1)][rng.integers(len(by_id[int(p1)]))]
        e2 = by_id[int(p2)][rng.integers(len(by_id[int(p2)]))]
        imp.append(float(np.dot(e1, e2)))
    return gen, np.asarray(imp, dtype=np.float64)


def eval_embeddings(
    embeddings: np.ndarray,
    labels: np.ndarray,
    seed: int = 42,
    return_scores: bool = False,
):
    gen, imp = sample_pair_scores(embeddings, labels, seed=seed)
    metrics = compute_verification_metrics(gen, imp)
    if return_scores:
        return metrics, (gen, imp)
    return metrics


def operating_point(gen: np.ndarray, imp: np.ndarray, threshold: float) -> Dict[str, float]:
    tar = float((gen >= threshold).mean())
    far = float((imp >= threshold).mean())
    return {
        "threshold": float(threshold),
        "tar": tar,
        "frr": 1.0 - tar,
        "far": far,
    }


def calibrate_and_fuse(
    face_val_scores: Tuple[np.ndarray, np.ndarray],
    voice_val_scores: Tuple[np.ndarray, np.ndarray],
    face_test_scores: Tuple[np.ndarray, np.ndarray] | None = None,
    voice_test_scores: Tuple[np.ndarray, np.ndarray] | None = None,
    w_grid: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Learn fusion weight + min-max calibration + threshold on validation only."""
    fg, fi = face_val_scores
    vg, vi = voice_val_scores
    f_all = np.concatenate([fg, fi])
    v_all = np.concatenate([vg, vi])
    f_min, f_max = float(f_all.min()), float(f_all.max())
    v_min, v_max = float(v_all.min()), float(v_all.max())
    f_span = max(f_max - f_min, 1e-12)
    v_span = max(v_max - v_min, 1e-12)
    if w_grid is None:
        w_grid = np.arange(0.05, 0.951, 0.05)

    def _fuse(wf: float, fg_, fi_, vg_, vi_):
        wv = 1.0 - wf
        g = wf * ((fg_ - f_min) / f_span) + wv * ((vg_ - v_min) / v_span)
        i = wf * ((fi_ - f_min) / f_span) + wv * ((vi_ - v_min) / v_span)
        return g, i

    best = None
    for wf in w_grid:
        wf = float(round(float(wf), 4))
        g, i = _fuse(wf, fg, fi, vg, vi)
        m = compute_verification_metrics(g, i)
        key = (-m["eer"], m["roc_auc"])
        if best is None or key > best[0]:
            best = (key, wf, m, g, i)
    assert best is not None
    _, wf, val_metrics, val_g, val_i = best
    config = {
        "w_face": wf,
        "w_voice": float(1.0 - wf),
        "face_min": f_min,
        "face_max": f_max,
        "voice_min": v_min,
        "voice_max": v_max,
        "fused_eer_threshold": float(val_metrics["eer_threshold"]),
        "val_metrics": val_metrics,
    }
    if face_test_scores is not None and voice_test_scores is not None:
        tf_g, tf_i = face_test_scores
        tv_g, tv_i = voice_test_scores
        test_g = wf * ((tf_g - f_min) / f_span) + (1.0 - wf) * ((tv_g - v_min) / v_span)
        test_i = wf * ((tf_i - f_min) / f_span) + (1.0 - wf) * ((tv_i - v_min) / v_span)
        test_metrics = compute_verification_metrics(test_g, test_i)
        test_metrics["at_val_threshold"] = operating_point(
            test_g, test_i, config["fused_eer_threshold"]
        )
        config["test_metrics"] = test_metrics
    return config


# ---------------------------------------------------------------------------
# Client-side training
# ---------------------------------------------------------------------------
def train_local_with_weights(
    global_state: Dict[str, torch.Tensor],
    X_client: np.ndarray,
    y_client: np.ndarray,
    meta: Dict[str, Any],
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    fedprox_mu: float,
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], float]:
    model = build_model(meta).to(device)
    model.load_state_dict({k: v.to(device) for k, v in global_state.items()}, strict=True)
    model.train()
    global_params = (
        [p.detach().clone() for p in model.parameters()] if fedprox_mu > 0 else None
    )
    # Local class-balanced weights; absent classes get weight 0.
    present = np.unique(y_client)
    counts = {int(c): int((y_client == c).sum()) for c in present}
    max_count = max(counts.values()) if counts else 1
    weights = np.zeros(meta["num_classes"], dtype=np.float32)
    for c, n in counts.items():
        if 0 <= c < len(weights):
            weights[c] = max_count / max(n, 1)
    if len(present) > 0:
        weights[weights > 0] /= weights[weights > 0].mean()
    criterion = nn.CrossEntropyLoss(
        weight=torch.from_numpy(weights).to(device)
    )

    ds = TensorDataset(
        torch.from_numpy(X_client).float(), torch.from_numpy(y_client).long()
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    total_loss, steps = 0.0, 0
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits, _ = model(xb, labels=yb)
            loss = criterion(logits, yb)
            if fedprox_mu > 0.0 and global_params is not None:
                prox = sum(torch.sum((p - gp) ** 2) for p, gp in zip(model.parameters(), global_params))
                loss = loss + 0.5 * fedprox_mu * prox
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1

    state = state_to_cpu_dict(model)
    # Clients only own a subset of identities: keep global prototype rows for
    # all absent classes unchanged when sending the local update.
    if "head.weight" in state and "head.weight" in global_state:
        absent = [c for c in range(meta["num_classes"]) if c not in set(int(v) for v in present)]
        if absent:
            idx = torch.tensor(absent, dtype=torch.long)
            state["head.weight"][idx] = global_state["head.weight"][idx].clone()
    return state, total_loss / max(steps, 1)


class CleanFlowerClient(fl.client.NumPyClient):
    def __init__(self, cid: str, shard_path: str, meta: Dict[str, Any]) -> None:
        self.cid = str(cid)
        self.meta = meta
        self.decouple_head = bool(meta.get("decouple_head", False))
        self.ldp_clip = float(meta.get("ldp_clip", 0.0))
        self.ldp_sigma = float(meta.get("ldp_sigma", 0.0))
        self.head_path = os.path.join(os.path.dirname(shard_path), f"head_{self.cid}.pt")
        self.device = torch.device("cpu")
        data = np.load(shard_path)
        self.X = data["X"].astype(np.float32, copy=False)
        self.y = data["y"].astype(np.int64, copy=False)
        self.model = build_model(meta)

    def get_parameters(self, config: Dict[str, Scalar]) -> NDArrays:
        return state_to_ndarrays(self.model, decouple_head=self.decouple_head)

    def fit(self, parameters: NDArrays, config: Dict[str, Scalar]):
        ndarrays_to_state(self.model, parameters, decouple_head=self.decouple_head)
        if self.decouple_head and os.path.exists(self.head_path):
            local_head = torch.load(self.head_path, map_location="cpu", weights_only=True)
            self.model.head.load_state_dict(local_head, strict=True)

        global_state = state_to_cpu_dict(self.model)
        epochs = int(config.get("local_epochs", self.meta.get("local_epochs", 2)))
        batch_size = int(config.get("batch_size", self.meta.get("batch_size", 128)))
        lr = float(config.get("lr", self.meta.get("lr", 1e-3)))
        wd = float(config.get("weight_decay", self.meta.get("weight_decay", 1e-4)))
        mu = float(config.get("proximal_mu", 0.0))

        attack_cids = {int(c) for c in self.meta.get("attack_cids", [])}
        attack_type = str(self.meta.get("attack_type", "none"))
        attack_scale = float(self.meta.get("attack_scale", 5.0))
        is_byz = int(self.cid) in attack_cids and attack_type != "none"

        y_train = (
            (self.y + 1) % int(self.meta["num_classes"])
            if (is_byz and attack_type == "label_flip")
            else self.y
        )
        state, train_loss = train_local_with_weights(
            global_state, self.X, y_train, self.meta, epochs, batch_size, lr, wd, mu, self.device
        )
        if is_byz:
            if attack_type == "sign_flip":
                for k in state:
                    if k.startswith("encoder.") or not self.decouple_head:
                        state[k] = global_state[k] - attack_scale * (state[k] - global_state[k])
            elif attack_type == "gaussian_poison":
                for k in state:
                    if k.startswith("encoder.") or not self.decouple_head:
                        state[k] = global_state[k] + torch.randn_like(state[k]) * attack_scale
            elif attack_type == "label_flip":
                for k in state:
                    if k.startswith("encoder.") or not self.decouple_head:
                        state[k] = global_state[k] + attack_scale * (state[k] - global_state[k])
        if self.decouple_head:
            self.model.load_state_dict({k: v.to("cpu") for k, v in state.items()})
            torch.save(self.model.head.state_dict(), self.head_path)
        if (not is_byz) and (self.ldp_clip > 0.0 or self.ldp_sigma > 0.0):
            state = apply_ldp_to_encoder_delta(
                state, global_state, self.ldp_clip, self.ldp_sigma
            )
        self.model.load_state_dict({k: v.to("cpu") for k, v in state.items()})
        return (
            state_to_ndarrays(self.model, decouple_head=self.decouple_head),
            len(self.X),
            {
                "train_loss": float(train_loss),
                "cid": int(self.cid),
                "is_byzantine": bool(is_byz),
            },
        )

    def evaluate(self, parameters: NDArrays, config: Dict[str, Scalar]):
        ndarrays_to_state(self.model, parameters, decouple_head=self.decouple_head)
        self.model.eval()
        ds = TensorDataset(
            torch.from_numpy(self.X).float(), torch.from_numpy(self.y).long()
        )
        loader = DataLoader(ds, batch_size=128, shuffle=False)
        crit = nn.CrossEntropyLoss()
        total_loss, correct, n = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in loader:
                logits, _ = self.model(xb, labels=None)
                total_loss += float(crit(logits, yb).item()) * len(yb)
                correct += int((logits.argmax(1) == yb).sum().item())
                n += len(yb)
        return total_loss / max(n, 1), n, {"accuracy": correct / max(n, 1)}


# ---------------------------------------------------------------------------
# Centralized baseline
# ---------------------------------------------------------------------------
def train_central_baseline(
    modality: str,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    set_seed(seed)
    cfg = MODALITY_CFG[modality]
    Xtr, ytr_raw = load_clean_split(modality, "train")
    Xval, yval = load_clean_split(modality, "val")
    Xte, yte = load_clean_split(modality, "test")

    classes = np.unique(ytr_raw)
    cls_to_idx = {int(c): i for i, c in enumerate(classes)}
    ytr = np.array([cls_to_idx[int(v)] for v in ytr_raw], dtype=np.int64)
    meta = {
        "in_dim": int(Xtr.shape[1]),
        "hidden_dim": cfg["hidden_dim"],
        "emb_dim": cfg["emb_dim"],
        "num_classes": len(classes),
        "dropout": args.dropout,
        "arcface_scale": args.arcface_scale,
        "arcface_margin": args.arcface_margin,
    }
    model = build_model(meta).to(device)
    ds = TensorDataset(torch.from_numpy(Xtr).float(), torch.from_numpy(ytr).long())
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    crit = nn.CrossEntropyLoss()

    best_key = None
    best_state = copy.deepcopy(model.state_dict())
    best_val_metrics = None
    total_epochs = max(1, args.rounds * args.local_epochs)
    for epoch in range(1, total_epochs + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits, _ = model(xb, labels=yb)
            loss = crit(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            _, zval = model(torch.from_numpy(Xval).to(device), labels=None)
        val_metrics = eval_embeddings(zval.cpu().numpy(), yval, seed=seed)
        key = (-val_metrics["eer"], val_metrics["roc_auc"])
        if best_key is None or key > best_key:
            best_key = key
            best_state = copy.deepcopy(model.state_dict())
            best_val_metrics = dict(val_metrics)

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        _, zval = model(torch.from_numpy(Xval).to(device), labels=None)
        zval = zval.cpu().numpy()
        _, zte = model(torch.from_numpy(Xte).to(device), labels=None)
        zte = zte.cpu().numpy()
    val_metrics, val_scores = eval_embeddings(zval, yval, seed=seed, return_scores=True)
    test_metrics, test_scores = eval_embeddings(zte, yte, seed=seed, return_scores=True)
    # Operating point on test using validation EER threshold (fixed on val).
    test_metrics["at_val_threshold"] = operating_point(
        test_scores[0], test_scores[1], val_metrics["eer_threshold"]
    )
    return {
        "seed": seed,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "val_embs": zval,
        "test_embs": zte,
        "val_scores": val_scores,
        "test_scores": test_scores,
        "state_dict": {k: v.cpu().clone() for k, v in best_state.items()},
        "meta": meta,
        "classes": [int(c) for c in classes],
    }


# ---------------------------------------------------------------------------
# Flower federated run (validation-only selection)
# ---------------------------------------------------------------------------
def run_flower_modality(
    modality: str,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
    work_dir: str,
    decouple_head: bool | None = None,
    ldp_clip: float | None = None,
    ldp_sigma: float | None = None,
    strategy_override: str | None = None,
    attack_cids: List[int] | None = None,
    attack_type: str | None = None,
    attack_scale: float | None = None,
    tag: str = "",
) -> Dict[str, Any]:
    set_seed(seed)
    cfg = MODALITY_CFG[modality]
    Xtr, ytr_raw = load_clean_split(modality, "train")
    Xval, yval = load_clean_split(modality, "val")
    Xte, yte = load_clean_split(modality, "test")

    use_decouple = args.decouple_head if decouple_head is None else decouple_head
    use_clip = args.ldp_clip if ldp_clip is None else ldp_clip
    use_sigma = args.ldp_sigma if ldp_sigma is None else ldp_sigma
    use_attack_type = args.attack_type if attack_type is None else attack_type
    use_attack_scale = args.attack_scale if attack_scale is None else attack_scale
    if attack_cids is None:
        use_attack_cids = (
            list(range(min(int(args.attack_clients), int(args.clients))))
            if args.attack_clients > 0 and use_attack_type != "none"
            else []
        )
    else:
        use_attack_cids = list(attack_cids)

    classes = np.unique(ytr_raw)
    cls_to_idx = {int(c): i for i, c in enumerate(classes)}
    ytr = np.array([cls_to_idx[int(v)] for v in ytr_raw], dtype=np.int64)
    meta: Dict[str, Any] = {
        "modality": modality,
        "in_dim": int(Xtr.shape[1]),
        "hidden_dim": cfg["hidden_dim"],
        "emb_dim": cfg["emb_dim"],
        "num_classes": len(classes),
        "dropout": args.dropout,
        "arcface_scale": args.arcface_scale,
        "arcface_margin": args.arcface_margin,
        "local_epochs": args.local_epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "decouple_head": bool(use_decouple),
        "ldp_clip": float(use_clip),
        "ldp_sigma": float(use_sigma),
        "attack_cids": use_attack_cids,
        "attack_type": use_attack_type,
        "attack_scale": float(use_attack_scale),
    }

    best_key = None
    strategy_name = strategy_override if strategy_override is not None else args.strategy
    if strategy_name == "auto":
        strategy_name = "fedprox" if args.fedprox_mu > 0 else "fedavg"

    # Carve a small clean server root subset ONLY from training data for FLTrust.
    X_root, y_root = None, None
    if strategy_name == "fltrust":
        rng_root = np.random.default_rng(seed)
        root_idx: List[int] = []
        keep_mask = np.ones(len(ytr), dtype=bool)
        for c in np.unique(ytr):
            c_idx = np.where(ytr == c)[0]
            if len(c_idx) >= 3:
                n_take = max(1, int(round(len(c_idx) * float(args.fltrust_root_frac))))
                n_take = min(n_take, len(c_idx) - 1)
                chosen = rng_root.choice(c_idx, size=n_take, replace=False)
                root_idx.extend(chosen.tolist())
                keep_mask[chosen] = False
        X_root = Xtr[root_idx]
        y_root = ytr[root_idx]
        Xtr = Xtr[keep_mask]
        ytr = ytr[keep_mask]

    if args.partition == "identity":
        shards = partition_identity_disjoint(ytr, args.clients)
    elif args.partition == "dirichlet":
        shards = partition_dirichlet(ytr, args.clients, args.alpha, seed)
    else:
        shards = partition_iid(ytr, args.clients, seed)

    suffix = f"_{tag}" if tag else ""
    mod_dir = os.path.join(work_dir, f"{modality}_seed{seed}{suffix}")
    os.makedirs(mod_dir, exist_ok=True)
    client_summary = []
    for cid, idx in enumerate(shards):
        np.savez(
            os.path.join(mod_dir, f"client_{cid}.npz"),
            X=Xtr[idx].astype(np.float32, copy=False),
            y=ytr[idx].astype(np.int64, copy=False),
        )
        client_summary.append(
            {"cid": cid, "n_samples": int(len(idx)), "n_ids": int(len(np.unique(ytr[idx])))}
        )

    init_model = build_model(meta).to(device)
    best: Dict[str, Any] = {
        "state": copy.deepcopy(init_model.state_dict()),
        "val_metrics": None,
        "history": [],
        "best_round": 0,
        "val_embs": None,
        "val_scores": None,
    }

    root_head_state: Dict[str, torch.Tensor] | None = (
        {k: v.cpu().clone() for k, v in init_model.head.state_dict().items()}
        if (strategy_name == "fltrust" and use_decouple)
        else None
    )

    def fltrust_root_update(global_arrays: NDArrays) -> NDArrays:
        nonlocal root_head_state
        assert X_root is not None and y_root is not None
        root_model = build_model(meta).to(device)
        ndarrays_to_state(root_model, global_arrays, decouple_head=use_decouple)
        if use_decouple and root_head_state is not None:
            root_model.head.load_state_dict(root_head_state, strict=True)
        g_state = state_to_cpu_dict(root_model)
        updated_state, _ = train_local_with_weights(
            g_state,
            X_root,
            y_root,
            meta,
            epochs=int(args.fltrust_root_epochs),
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            fedprox_mu=args.fedprox_mu,
            device=device,
        )
        root_model.load_state_dict({k: v.to(device) for k, v in updated_state.items()})
        if use_decouple:
            root_head_state = {
                k: v.detach().cpu().clone()
                for k, v in root_model.head.state_dict().items()
            }
        return state_to_ndarrays(root_model, decouple_head=use_decouple)

    def on_fit_config_fn(server_round: int) -> Dict[str, Scalar]:
        return {
            "local_epochs": int(args.local_epochs),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
        }

    def evaluate_fn(
        server_round: int, parameters: NDArrays, config: Dict[str, Scalar]
    ):
        nonlocal best_key
        model = build_model(meta).to(device)
        ndarrays_to_state(model, parameters, decouple_head=use_decouple)
        model.eval()
        with torch.no_grad():
            _, zval = model(torch.from_numpy(Xval).to(device), labels=None)
        zval_np = zval.cpu().numpy()
        val_metrics = eval_embeddings(zval_np, yval, seed=seed)
        row = {"round": int(server_round), **{k: float(v) for k, v in val_metrics.items()}}
        best["history"].append(row)
        key = (-val_metrics["eer"], val_metrics["roc_auc"])
        if best_key is None or key > best_key:
            best_key = key
            best["state"] = copy.deepcopy(model.state_dict())
            best["val_metrics"] = dict(val_metrics)
            best["best_round"] = int(server_round)
            best["val_embs"] = zval_np.copy()
        return float(1.0 - val_metrics["roc_auc"]), {
            "roc_auc": float(val_metrics["roc_auc"]),
            "eer": float(val_metrics["eer"]),
        }

    def client_fn(context: fl.app.Context):
        torch.set_num_threads(1)
        pid = int(context.node_config.get("partition-id", context.node_id))
        return CleanFlowerClient(str(pid), os.path.join(mod_dir, f"client_{pid}.npz"), meta).to_client()

    min_clients = max(1, int(round(args.clients * 1.0)))
    common_kwargs: Dict[str, Any] = dict(
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=min_clients,
        min_evaluate_clients=1,
        min_available_clients=int(args.clients),
        on_fit_config_fn=on_fit_config_fn,
        initial_parameters=ndarrays_to_parameters(
            state_to_ndarrays(init_model, decouple_head=use_decouple)
        ),
        accept_failures=False,
        evaluate_fn=evaluate_fn,
    )
    if strategy_name in (
        "norm_clip",
        "centered_clipping",
        "rfa",
        "trimmed_mean",
        "krum",
        "multi_krum",
        "fltrust",
    ):
        strategy = ByzantineRobustStrategy(
            agg_method=strategy_name,
            server_clip_norm=float(args.server_clip_norm),
            cc_iters=int(args.cc_iters),
            weiszfeld_iters=int(args.weiszfeld_iters),
            trim_beta=int(args.trim_beta),
            byzantine_f=int(args.byzantine_f),
            krum_m=int(args.krum_m),
            root_update_fn=fltrust_root_update if strategy_name == "fltrust" else None,
            proximal_mu=float(args.fedprox_mu),
            **common_kwargs,
        )
    elif strategy_name == "fedprox":
        strategy = FedProx(proximal_mu=float(args.fedprox_mu), **common_kwargs)
    else:
        strategy = FedAvg(**common_kwargs)

    t0 = time.time()
    start_simulation(
        client_fn=client_fn,
        num_clients=int(args.clients),
        client_resources={"num_cpus": 1.0, "num_gpus": 0.0},
        config=ServerConfig(num_rounds=int(args.rounds)),
        strategy=strategy,
        ray_init_args={"ignore_reinit_error": True, "include_dashboard": False},
        keep_initialised=False,
    )
    elapsed = time.time() - t0

    # Evaluate the selected best-validation checkpoint on validation and test ONCE.
    best_model = build_model(meta).to(device)
    best_model.load_state_dict(best["state"])
    best_model.eval()
    with torch.no_grad():
        _, zval = best_model(torch.from_numpy(Xval).to(device), labels=None)
        zval_np = zval.cpu().numpy()
        _, zte = best_model(torch.from_numpy(Xte).to(device), labels=None)
        zte_np = zte.cpu().numpy()
    val_metrics, val_scores = eval_embeddings(zval_np, yval, seed=seed, return_scores=True)
    test_metrics, test_scores = eval_embeddings(zte_np, yte, seed=seed, return_scores=True)
    test_metrics["at_val_threshold"] = operating_point(
        test_scores[0], test_scores[1], val_metrics["eer_threshold"]
    )
    best_val_metrics = best["val_metrics"] or val_metrics
    return {
        "seed": seed,
        "strategy": strategy_name,
        "client_summary": client_summary,
        "best_round": best["best_round"],
        "history": best["history"],
        "round_stats": getattr(strategy, "round_stats", []),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "val_embs": zval_np,
        "test_embs": zte_np,
        "val_scores": val_scores,
        "test_scores": test_scores,
        "state_dict": {k: v.cpu().clone() for k, v in best["state"].items()},
        "meta": meta,
        "classes": [int(c) for c in classes],
        "total_time_sec": round(elapsed, 2),
    }


# ---------------------------------------------------------------------------
# Aggregation / reporting
# ---------------------------------------------------------------------------
def mean_std(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "values": [float(v) for v in arr],
    }


def aggregate_metrics(metric_dicts: List[Dict[str, Any]], keys: List[str]) -> Dict[str, Any]:
    out = {}
    for k in keys:
        vals = [float(d[k]) for d in metric_dicts if k in d and d[k] is not None]
        if vals:
            out[k] = mean_std(vals)
    return out


def run_seed(
    seed: int, args: argparse.Namespace, device: torch.device, work_dir: str
) -> Dict[str, Any]:
    print(f"\n{'=' * 72}\nSeed {seed} — leakage-free Flower + centralized baseline\n{'=' * 72}")
    fl_results: Dict[str, Any] = {}
    cent_results: Dict[str, Any] = {}
    for modality in ("face", "voice"):
        fl = run_flower_modality(modality, seed, args, device, work_dir)
        fl_results[modality] = fl
        print(
            f"[FL {modality}] best_round={fl['best_round']} val EER={fl['val_metrics']['eer']*100:.3f}% "
            f"AUC={fl['val_metrics']['roc_auc']*100:.3f}% | test EER={fl['test_metrics']['eer']*100:.3f}% "
            f"AUC={fl['test_metrics']['roc_auc']*100:.3f}%"
        )
        cent = train_central_baseline(modality, seed, args, device)
        cent_results[modality] = cent
        print(
            f"[Centralized {modality}] val EER={cent['val_metrics']['eer']*100:.3f}% "
            f"AUC={cent['val_metrics']['roc_auc']*100:.3f}% | test EER={cent['test_metrics']['eer']*100:.3f}% "
            f"AUC={cent['test_metrics']['roc_auc']*100:.3f}%"
        )

    # Fusion with weight/calibration/threshold learned on validation
    fl_fusion = calibrate_and_fuse(
        fl_results["face"]["val_scores"],
        fl_results["voice"]["val_scores"],
        fl_results["face"]["test_scores"],
        fl_results["voice"]["test_scores"],
    )
    cent_fusion = calibrate_and_fuse(
        cent_results["face"]["val_scores"],
        cent_results["voice"]["val_scores"],
        cent_results["face"]["test_scores"],
        cent_results["voice"]["test_scores"],
    )
    print(
        f"[FL fusion] w_face={fl_fusion['w_face']:.2f} val EER={fl_fusion['val_metrics']['eer']*100:.3f}% "
        f"| test EER={fl_fusion['test_metrics']['eer']*100:.3f}% AUC={fl_fusion['test_metrics']['roc_auc']*100:.3f}%"
    )
    print(
        f"[Centralized fusion] w_face={cent_fusion['w_face']:.2f} val EER={cent_fusion['val_metrics']['eer']*100:.3f}% "
        f"| test EER={cent_fusion['test_metrics']['eer']*100:.3f}% AUC={cent_fusion['test_metrics']['roc_auc']*100:.3f}%"
    )
    return {
        "seed": seed,
        "flower": fl_results,
        "centralized": cent_results,
        "flower_fusion": fl_fusion,
        "centralized_fusion": cent_fusion,
    }


def run_privacy_audit(
    modality: str,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    """Audit ArcFace template leakage and DLG-style input inversion on server updates.

    Compares:
      1) Shared ArcFace head (no LDP): server receives `head.weight` directly.
      2) Decoupled local ArcFace head + LDP: `head.weight` stays local; server only
         receives clipped + Gaussian-noised `encoder.*` deltas.
    """
    set_seed(seed)
    cfg = MODALITY_CFG[modality]
    Xtr, ytr_raw = load_clean_split(modality, "train")
    classes = np.unique(ytr_raw)
    cls_to_idx = {int(c): i for i, c in enumerate(classes)}
    ytr = np.array([cls_to_idx[int(v)] for v in ytr_raw], dtype=np.int64)
    meta = {
        "in_dim": int(Xtr.shape[1]),
        "hidden_dim": cfg["hidden_dim"],
        "emb_dim": cfg["emb_dim"],
        "num_classes": len(classes),
        "dropout": args.dropout,
        "arcface_scale": args.arcface_scale,
        "arcface_margin": args.arcface_margin,
    }
    shards = partition_identity_disjoint(ytr, args.clients)
    target_idx = shards[0]
    Xc, yc = Xtr[target_idx], ytr[target_idx]
    present = np.unique(yc)

    base_model = build_model(meta).to(device)
    global_state = state_to_cpu_dict(base_model)

    # 1. Shared head update (unprotected)
    shared_state, _ = train_local_with_weights(
        global_state, Xc, yc, meta, epochs=2, batch_size=args.batch_size,
        lr=args.lr, weight_decay=args.weight_decay, fedprox_mu=args.fedprox_mu, device=device,
    )
    shared_model = build_model(meta).to(device)
    shared_model.load_state_dict(shared_state)
    shared_model.eval()
    with torch.no_grad():
        z_real = shared_model.encode(torch.from_numpy(Xc).to(device)).cpu().numpy()
        w_head = torch.nn.functional.normalize(shared_model.head.weight.detach(), p=2, dim=1).cpu().numpy()

    proto_cosines = []
    for cid_cls in present:
        mask = yc == cid_cls
        centroid = z_real[mask].mean(axis=0)
        centroid /= max(float(np.linalg.norm(centroid)), 1e-12)
        proto_cosines.append(float(np.dot(centroid, w_head[int(cid_cls)])))

    # True client input centroid (normalized)
    x_true_centroid = Xc[yc == present[0]].mean(axis=0)
    x_true_centroid /= max(float(np.linalg.norm(x_true_centroid)), 1e-12)

    # 2. First-layer weight update / DLG-style input reconstruction probe
    # For a linear front y = W x + b, ΔW ≈ -lr * g_y x^T => top right singular vector
    # of ΔW_0 leaks the dominant input direction unless masked by LDP noise.
    def _svd_input_probe(delta_w0: np.ndarray, ref_vec: np.ndarray) -> float:
        _, _, vt = np.linalg.svd(delta_w0, full_matrices=False)
        cand = vt[0]
        return float(abs(np.dot(cand, ref_vec)))

    delta_unprotected = (shared_state["encoder.0.weight"] - global_state["encoder.0.weight"]).numpy()
    unprotected_svd_cos = _svd_input_probe(delta_unprotected, x_true_centroid)

    # Protected: decouple head (0 rows uploaded) + LDP clip & Gaussian noise
    ldp_clip = args.audit_ldp_clip
    ldp_sigma = args.audit_ldp_sigma
    protected_state = apply_ldp_to_encoder_delta(
        shared_state, global_state, clip_norm=ldp_clip, noise_sigma=ldp_sigma
    )
    delta_protected = (protected_state["encoder.0.weight"] - global_state["encoder.0.weight"]).numpy()
    protected_svd_cos = _svd_input_probe(delta_protected, x_true_centroid)

    return {
        "modality": modality,
        "shared_head_prototype_cos_mean": float(np.mean(proto_cosines)),
        "shared_head_prototype_cos_max": float(np.max(proto_cosines)),
        "decoupled_head_prototype_exposed": 0,
        "unprotected_input_svd_cos": unprotected_svd_cos,
        "ldp_protected_input_svd_cos": protected_svd_cos,
        "ldp_clip": ldp_clip,
        "ldp_sigma": ldp_sigma,
    }


def save_clean_bundle(
    seed42: Dict[str, Any], args: argparse.Namespace
) -> None:
    """Save the seed-42 clean central bundle (val-calibrated fusion)."""
    os.makedirs(OUT_DIR, exist_ok=True)
    fl_res = seed42["flower"]
    fl_fusion = seed42["flower_fusion"]
    modalities = {}
    for m in ("face", "voice"):
        r = fl_res[m]
        cfg = dict(r["meta"])
        cfg.update({
            "clients": args.clients,
            "rounds": args.rounds,
            "local_epochs": args.local_epochs,
            "partition": args.partition,
            "alpha": args.alpha,
            "fedprox_mu": args.fedprox_mu,
            "strategy": r["strategy"],
            "flower_version": fl.__version__,
            "seed": 42,
        })
        modalities[m] = {
            "model_state_dict": r["state_dict"],
            "classes": [str(c) for c in r["classes"]],
            "config": cfg,
            "best_round": r["best_round"],
            "val_metrics": r["val_metrics"],
            "test_metrics": r["test_metrics"],
        }
    bundle = {
        "framework": "flower",
        "protocol": "identity-disjoint clean splits; val-only selection; test evaluated once",
        "central_model_type": "BiometricProjectionNet + ArcFaceHead",
        "modalities": modalities,
        "fusion": {
            "method": "validation-learned weighted min-max score fusion",
            "weights": {"face": fl_fusion["w_face"], "voice": fl_fusion["w_voice"]},
            "calibration": {
                "face_min": fl_fusion["face_min"],
                "face_max": fl_fusion["face_max"],
                "voice_min": fl_fusion["voice_min"],
                "voice_max": fl_fusion["voice_max"],
            },
            "thresholds": {
                "fused_eer": fl_fusion["fused_eer_threshold"],
            },
            "val_metrics": fl_fusion["val_metrics"],
            "test_metrics": fl_fusion["test_metrics"],
        },
        "notes": {
            "open_set": True,
            "test_identities_unseen": True,
            "no_global_smote": True,
            "privacy": "No secure aggregation / DP / attack evaluation yet.",
        },
    }
    pt_path = os.path.join(OUT_DIR, "central_biometric_model_clean.pt")
    torch.save(bundle, pt_path)
    import pickle
    pkl_path = os.path.join(OUT_DIR, "central_biometric_model_clean.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    for m in ("face", "voice"):
        torch.save(
            {
                "framework": "flower",
                "modality": m,
                "protocol": bundle["protocol"],
                "model_state_dict": modalities[m]["model_state_dict"],
                "classes": modalities[m]["classes"],
                "config": modalities[m]["config"],
                "best_round": modalities[m]["best_round"],
                "val_metrics": modalities[m]["val_metrics"],
                "test_metrics": modalities[m]["test_metrics"],
            },
            os.path.join(OUT_DIR, f"central_{m}_clean.pt"),
        )


def write_report(
    seed_results: List[Dict[str, Any]],
    raw_baseline: Dict[str, Any],
    disjoint_checks: Dict[str, Any],
    privacy_eval: Dict[str, Any] | None,
    privacy_audits: Dict[str, Any],
    args: argparse.Namespace,
) -> None:
    metric_keys = [
        "roc_auc",
        "eer",
        "tar_at_far_1pct",
        "tar_at_far_01pct",
        "d_prime",
    ]
    agg: Dict[str, Any] = {"flower": {}, "centralized": {}, "raw": {}, "fusion": {}}
    for mod in ("face", "voice"):
        agg["flower"][mod] = {
            "val": aggregate_metrics([r["flower"][mod]["val_metrics"] for r in seed_results], metric_keys),
            "test": aggregate_metrics([r["flower"][mod]["test_metrics"] for r in seed_results], metric_keys),
        }
        agg["centralized"][mod] = {
            "val": aggregate_metrics([r["centralized"][mod]["val_metrics"] for r in seed_results], metric_keys),
            "test": aggregate_metrics([r["centralized"][mod]["test_metrics"] for r in seed_results], metric_keys),
        }
        agg["raw"][mod] = raw_baseline[mod]
    agg["fusion"]["flower"] = {
        "val": aggregate_metrics([r["flower_fusion"]["val_metrics"] for r in seed_results], metric_keys),
        "test": aggregate_metrics([r["flower_fusion"]["test_metrics"] for r in seed_results], metric_keys),
        "weights": [r["flower_fusion"]["w_face"] for r in seed_results],
        "at_val_threshold": [
            r["flower_fusion"]["test_metrics"]["at_val_threshold"] for r in seed_results
        ],
    }
    agg["fusion"]["centralized"] = {
        "val": aggregate_metrics([r["centralized_fusion"]["val_metrics"] for r in seed_results], metric_keys),
        "test": aggregate_metrics([r["centralized_fusion"]["test_metrics"] for r in seed_results], metric_keys),
        "weights": [r["centralized_fusion"]["w_face"] for r in seed_results],
    }

    lines = [
        "# BiFed-S Leakage-Free Flower Federated Learning Report",
        "",
        "> Replaces the earlier leaked-split report (`federated_flower_report.md`, marked invalid).",
        "",
        "## Protocol",
        "",
        "- **Data:** deduplicated unique embeddings; identity-disjoint train/val/test split.",
        "- **Train IDs (50), Val IDs (10, unseen), Test IDs (10, unseen):** see `embedding_scores/clean_split_audit.md`.",
        "- **SMOTE:** removed. Clients use class-weighted cross-entropy on their local shards only.",
        "- **Client partitioning:** identity-disjoint (each client owns whole training identities)`;",
        "  Dirichlet/IID also supported via `--partition`.",
        "- **Model selection:** best round selected on **validation** open-set verification metrics only.",
        "- **Thresholds & fusion:** calibrated on validation only; test evaluated once at the end.",
        f"- **Rounds / local epochs / clients:** {args.rounds} / {args.local_epochs} / {args.clients}",
        f"- **Strategy:** {args.strategy} (FedProx mu={args.fedprox_mu})",
        f"- **Seeds:** {', '.join(str(r['seed']) for r in seed_results)}",
        "",
        "## Validation (used for selection/calibration) and Test (single-touch) Results",
        "",
        "Metrics are open-set verification on unseen identities; values are mean +/- std across seeds.",
        "",
        "| Stream / Method | Split | ROC-AUC | EER | TAR@FAR=1% | TAR@FAR=0.1% | d' |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    def _fmt(entry: Dict[str, Any]) -> str:
        return (
            f"{entry['mean']*100:.2f}% ± {entry['std']*100:.2f}%"
            if entry["mean"] <= 1.05
            else f"{entry['mean']:.2f} ± {entry['std']:.2f}"
        )
    def _fmt_dprime(entry: Dict[str, Any]) -> str:
        return f"{entry['mean']:.2f} ± {entry['std']:.2f}"

    for mod in ("face", "voice"):
        raw_v = raw_baseline[mod]["val"]
        raw_t = raw_baseline[mod]["test"]
        lines.append(
            f"| {mod.title()} Raw Frozen | val | {raw_v['roc_auc']*100:.2f}% | {raw_v['eer']*100:.2f}% | "
            f"{raw_v['tar_at_far_1pct']*100:.2f}% | {raw_v['tar_at_far_01pct']*100:.2f}% | {raw_v['d_prime']:.2f} |"
        )
        lines.append(
            f"| {mod.title()} Raw Frozen | test | {raw_t['roc_auc']*100:.2f}% | {raw_t['eer']*100:.2f}% | "
            f"{raw_t['tar_at_far_1pct']*100:.2f}% | {raw_t['tar_at_far_01pct']*100:.2f}% | {raw_t['d_prime']:.2f} |"
        )
        for method, label in (("centralized", "Centralized Baseline"), ("flower", "Flower FL")):
            for split in ("val", "test"):
                e = agg[method][mod][split]
                lines.append(
                    f"| {mod.title()} {label} | {split} | {_fmt(e['roc_auc'])} | {_fmt(e['eer'])} | "
                    f"{_fmt(e['tar_at_far_1pct'])} | {_fmt(e['tar_at_far_01pct'])} | {_fmt_dprime(e['d_prime'])} |"
                )
    for method, label in (("centralized", "Centralized Fusion"), ("flower", "Flower FL Fusion")):
        for split in ("val", "test"):
            e = agg["fusion"][method][split]
            lines.append(
                f"| Multimodal {label} | {split} | {_fmt(e['roc_auc'])} | {_fmt(e['eer'])} | "
                f"{_fmt(e['tar_at_far_1pct'])} | {_fmt(e['tar_at_far_01pct'])} | {_fmt_dprime(e['d_prime'])} |"
            )

    weights = agg["fusion"]["flower"]["weights"]
    lines += [
        "",
        "## Validation-Learned Fusion Weights",
        "",
        f"- Flower FL learned face weight per seed: `{[round(float(w), 2) for w in weights]}` "
        f"(mean `{np.mean(weights):.3f}`), voice weight = `1 - w_face`.",
        "- Min-max calibration ranges and fused EER thresholds were fit on validation and applied to test.",
        "",
        "## Fixed Operating Points on Test (threshold selected on validation)",
        "",
        "| Stream | Threshold Source | FAR on Test | FRR on Test |",
        "|---|---|---:|---:|",
    ]
    for mod in ("face", "voice"):
        fris = [r["flower"][mod]["test_metrics"]["at_val_threshold"] for r in seed_results]
        lines.append(
            f"| {mod.title()} (Flower FL) | val EER threshold | "
            f"{np.mean([x['far'] for x in fris])*100:.3f}% | {np.mean([x['frr'] for x in fris])*100:.3f}% |"
        )
    fops = agg["fusion"]["flower"]["at_val_threshold"]
    lines.append(
        f"| Multimodal Fusion (Flower FL) | val EER threshold | "
        f"{np.mean([x['far'] for x in fops])*100:.3f}% | {np.mean([x['frr'] for x in fops])*100:.3f}% |"
    )

    lines += [
        "",
        "## Experimental Leakage & Privacy Audits",
        "",
        "### 1. Identity-Disjointness Assertion (`set(train_ids).isdisjoint(set(test_ids))`)",
        "",
        "| Modality | Train IDs | Val IDs | Test IDs | Train∩Val | Train∩Test | Val∩Test |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for mod in ("face", "voice"):
        dc = disjoint_checks[mod]
        lines.append(
            f"| {mod.title()} | {dc['train_ids']} | {dc['val_ids']} | {dc['test_ids']} | "
            f"{'∅ (PASS)' if dc['train_val_disjoint'] else 'FAIL'} | "
            f"{'∅ (PASS)' if dc['train_test_disjoint'] else 'FAIL'} | "
            f"{'∅ (PASS)' if dc['val_test_disjoint'] else 'FAIL'} |"
        )

    if privacy_eval is not None:
        lines += [
            "",
            f"### 2. Decoupled Local ArcFace Head + LDP Flower FL (Seed 42, clip={args.audit_ldp_clip}, sigma={args.audit_ldp_sigma})",
            "",
            "| Stream | Split | ROC-AUC | EER | TAR@FAR=1% | TAR@FAR=0.1% | d' |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for mod in ("face", "voice"):
            for sp, key in (("val", "val_metrics"), ("test", "test_metrics")):
                m = privacy_eval[mod][key]
                lines.append(
                    f"| {mod.title()} (Decoupled + LDP) | {sp} | {m['roc_auc']*100:.2f}% | {m['eer']*100:.2f}% | "
                    f"{m['tar_at_far_1pct']*100:.2f}% | {m['tar_at_far_01pct']*100:.2f}% | {m['d_prime']:.2f} |"
                )
        for sp, key in (("val", "val_metrics"), ("test", "test_metrics")):
            m = privacy_eval["fusion"][key]
            lines.append(
                f"| Multimodal Fusion (Decoupled + LDP) | {sp} | {m['roc_auc']*100:.2f}% | {m['eer']*100:.2f}% | "
                f"{m['tar_at_far_1pct']*100:.2f}% | {m['tar_at_far_01pct']*100:.2f}% | {m['d_prime']:.2f} |"
            )

    if privacy_audits:
        lines += [
            "",
            "### 3. Template / Input Reconstruction Privacy Audit",
            "",
            "| Modality | Shared-Head Prototype Cosine (Mean / Max) | Decoupled-Head Prototypes Exposed | Unprotected ΔW₀ SVD Match | LDP-Protected ΔW₀ SVD Match |",
            "|---|---:|---:|---:|---:|",
        ]
        for mod in ("face", "voice"):
            pa = privacy_audits[mod]
            lines.append(
                f"| {mod.title()} | {pa['shared_head_prototype_cos_mean']:.4f} / {pa['shared_head_prototype_cos_max']:.4f} | "
                f"{pa['decoupled_head_prototype_exposed']} | "
                f"{pa['unprotected_input_svd_cos']:.4f} | {pa['ldp_protected_input_svd_cos']:.4f} |"
            )

    lines += [
        "",
        "## Leakage / Rigor Changes Implemented",
        "",
        "1. Identity-disjoint train/val/test with zero ID or embedding overlap (`scripts/build_clean_splits.py`).",
        "2. Duplicate embeddings removed before splitting.",
        "3. No global SMOTE; per-client class-weighted loss instead.",
        "4. Validation-only best-round selection; test evaluated once.",
        "5. Fusion weight and min-max calibration learned on validation only.",
        "6. Centralized upper bound trained with the same architecture/optimizer for comparison.",
        "7. Multiple seeds reported with mean ± std.",
        "8. Decoupled local ArcFace heads (FedPer style) + LDP gradient clipping/noise + template reconstruction audit.",
        "",
        "## Remaining Limitations (not yet addressed)",
        "",
        "- No session/recording IDs exist in the CSV splits, so session-disjoint splitting",
        "  could not be enforced; if session metadata becomes available, split by session too.",
        "- Dataset has only 70 identities (50 train / 10 val / 10 test), so confidence intervals",
        "  are wide; a public benchmark (e.g., VoxCeleb1 test protocol) is still needed.",
        "- Secure aggregation (cryptographic masking) and Byzantine-robust aggregation (Krum/Median)",
        "  are planned next.",
        "- Only one α/client-count setting was run here (see CLI options for sweeps).",
        "- Raw-input Option A remains a smoke-tested scaffold; no raw data is present.",
        "",
    ]
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        f.write("\n".join(lines) + "\n")


def run_byzantine_benchmark(args: argparse.Namespace, device: torch.device, work_dir: str) -> None:
    """Benchmark FedProx vs all Byzantine-robust aggregators under attack."""
    strategies = [
        "fedprox",
        "norm_clip",
        "centered_clipping",
        "rfa",
        "trimmed_mean",
        "krum",
        "multi_krum",
        "fltrust",
    ]
    attack_type = args.attack_type if args.attack_type != "none" else "sign_flip"
    n_mal = args.attack_clients if args.attack_clients > 0 else 2
    attack_cids = list(range(min(n_mal, args.clients)))

    print(
        f"\n{'=' * 72}\n"
        f"Byzantine Aggregation Benchmark ({n_mal}/{args.clients} malicious clients: "
        f"{attack_type} x{args.attack_scale}, f={args.byzantine_f}, clip={args.server_clip_norm})\n"
        f"{'=' * 72}"
    )

    records: Dict[str, Any] = {}
    for strat in strategies:
        mods: Dict[str, Any] = {}
        for mod in ("face", "voice"):
            res = run_flower_modality(
                mod,
                42,
                args,
                device,
                work_dir,
                decouple_head=args.decouple_head,
                strategy_override=strat,
                attack_cids=attack_cids,
                attack_type=attack_type,
                attack_scale=args.attack_scale,
                tag=f"byz_{strat}",
            )
            rstats = res.get("round_stats", [])
            mal_sel_total = sum(s.get("malicious_selected", 0) for s in rstats)
            mal_possible = sum(s.get("malicious_total", 0) for s in rstats)
            defense_note = "—"
            rejection_rate = None
            if rstats and strat in ("krum", "multi_krum"):
                rejection_rate = 1.0 - (mal_sel_total / max(mal_possible, 1))
                defense_note = f"{rejection_rate*100:.1f}% rejected"
            elif rstats and strat == "fltrust":
                hon_ts = np.mean([s.get("honest_trust_mean", 0.0) for s in rstats])
                mal_ts = np.mean([s.get("malicious_trust_mean", 0.0) for s in rstats])
                defense_note = f"TS hon={hon_ts:.2f}, mal={mal_ts:.2f}"
            elif rstats and strat == "rfa":
                mal_w = np.mean([s.get("malicious_rfa_weight_sum", 0.0) for s in rstats])
                defense_note = f"mal_w={mal_w*100:.1f}%"

            mods[mod] = {
                "best_round": res["best_round"],
                "val_metrics": res["val_metrics"],
                "test_metrics": res["test_metrics"],
                "val_scores": res["val_scores"],
                "test_scores": res["test_scores"],
                "rejection_rate": rejection_rate,
                "defense_note": defense_note,
                "round_stats": rstats,
                "total_time_sec": res["total_time_sec"],
            }
            note_str = f" | {defense_note}" if defense_note != "—" else ""
            print(
                f"  [{strat:17s} | {mod:5s}] best_rnd={res['best_round']:02d} "
                f"val EER={res['val_metrics']['eer']*100:.2f}% | "
                f"test EER={res['test_metrics']['eer']*100:.2f}% "
                f"AUC={res['test_metrics']['roc_auc']*100:.2f}%{note_str}"
            )
        fusion = calibrate_and_fuse(
            mods["face"]["val_scores"],
            mods["voice"]["val_scores"],
            mods["face"]["test_scores"],
            mods["voice"]["test_scores"],
        )
        print(
            f"  [{strat:17s} | FUSED] w_face={fusion['w_face']:.2f} "
            f"val EER={fusion['val_metrics']['eer']*100:.2f}% | "
            f"test EER={fusion['test_metrics']['eer']*100:.2f}% "
            f"AUC={fusion['test_metrics']['roc_auc']*100:.2f}%"
        )
        records[strat] = {
            "face": {k: v for k, v in mods["face"].items() if k not in ("val_scores", "test_scores")},
            "voice": {k: v for k, v in mods["voice"].items() if k not in ("val_scores", "test_scores")},
            "fusion": {
                k: v for k, v in fusion.items()
                if k in ("w_face", "w_voice", "fused_eer_threshold", "val_metrics", "test_metrics")
            },
        }

    lines = [
        "# BiFed-S Byzantine-Robust Aggregation Benchmark Report",
        "",
        "## Attack & Defense Configuration",
        f"- **Dataset:** Clean identity-disjoint open-set splits (`embeddings/clean/`, 50 train / 10 val / 10 test IDs)",
        f"- **Clients / Rounds / Local Epochs:** `{args.clients}` (`{args.partition}` partition) / `{args.rounds}` / `{args.local_epochs}`",
        f"- **Adversary:** `{n_mal}/{args.clients}` malicious clients (`cids={attack_cids}`), attack=`{attack_type}`, scale=`{args.attack_scale}`",
        f"- **Defenses tested:** `fedprox` (undefended), `norm_clip` (`tau={args.server_clip_norm}`), `centered_clipping` (`iters={args.cc_iters}`), `rfa` (Weiszfeld `iters={args.weiszfeld_iters}`), `trimmed_mean` (`beta={args.trim_beta if args.trim_beta > 0 else args.byzantine_f}`), `krum` (`f={args.byzantine_f}`), `multi_krum` (`f={args.byzantine_f}`, `m={'auto (n-f-2)' if args.krum_m <= 0 else args.krum_m}`), `fltrust` (`root_frac={args.fltrust_root_frac}`)",
        "",
        "## Open-Set Test Results Under Attack (Seed 42)",
        "",
        "| Strategy | Stream | Test ROC-AUC | Test EER | TAR@FAR=1% | d' | Defense Signal |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for strat in strategies:
        rec = records[strat]
        for mod in ("face", "voice"):
            tm = rec[mod]["test_metrics"]
            dnote = rec[mod]["defense_note"]
            lines.append(
                f"| `{strat}` | {mod.title()} | {tm['roc_auc']*100:.2f}% | {tm['eer']*100:.2f}% | "
                f"{tm['tar_at_far_1pct']*100:.2f}% | {tm['d_prime']:.2f} | {dnote} |"
            )
        fm = rec["fusion"]["test_metrics"]
        lines.append(
            f"| `{strat}` | **Multimodal Fusion** | **{fm['roc_auc']*100:.2f}%** | **{fm['eer']*100:.2f}%** | "
            f"**{fm['tar_at_far_1pct']*100:.2f}%** | **{fm['d_prime']:.2f}** | — |"
        )
    lines.append("")

    os.makedirs(os.path.dirname(BYZ_REPORT_PATH), exist_ok=True)
    with open(BYZ_REPORT_PATH, "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(BYZ_HISTORY_PATH, "w") as f:
        json.dump(
            {
                "attack": {"clients": attack_cids, "type": attack_type, "scale": args.attack_scale},
                "config": vars(args),
                "results": records,
            },
            f,
            indent=2,
        )
    print(f"\nSaved Byzantine benchmark report -> {BYZ_REPORT_PATH}")
    print(f"Saved Byzantine benchmark JSON   -> {BYZ_HISTORY_PATH}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Leakage-free Flower FL training for BiFed-S")
    ap.add_argument("--modality", choices=["face", "voice", "both"], default="both")
    ap.add_argument("--clients", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--local-epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--arcface-scale", type=float, default=30.0)
    ap.add_argument("--arcface-margin", type=float, default=0.20)
    ap.add_argument(
        "--strategy",
        choices=[
            "auto",
            "fedavg",
            "fedprox",
            "norm_clip",
            "centered_clipping",
            "rfa",
            "trimmed_mean",
            "krum",
            "multi_krum",
            "fltrust",
        ],
        default="auto",
    )
    ap.add_argument("--server-clip-norm", type=float, default=2.0, help="Server delta L2 clip norm (<=0 uses median)")
    ap.add_argument("--cc-iters", type=int, default=3, help="Inner iterations for Centered Clipping")
    ap.add_argument("--weiszfeld-iters", type=int, default=5, help="Weiszfeld iterations for RFA Geometric Median")
    ap.add_argument("--trim-beta", type=int, default=0, help="Trimmed-Mean trim count per tail (0 = uses --byzantine-f)")
    ap.add_argument("--byzantine-f", type=int, default=2, help="Tolerated Byzantine clients f for Krum/Multi-Krum")
    ap.add_argument("--krum-m", type=int, default=0, help="Clients averaged by Multi-Krum (0 = auto n-f-2)")
    ap.add_argument("--fltrust-root-frac", type=float, default=0.08, help="Clean training fraction carved for FLTrust server root")
    ap.add_argument("--fltrust-root-epochs", type=int, default=1, help="Server root epochs per round for FLTrust")
    ap.add_argument("--attack-clients", type=int, default=0, help="Number of simulated Byzantine clients")
    ap.add_argument("--attack-type", choices=["none", "sign_flip", "gaussian_poison", "label_flip"], default="none")
    ap.add_argument("--attack-scale", type=float, default=5.0, help="Attack strength multiplier")
    ap.add_argument("--byzantine-benchmark", action="store_true", help="Benchmark FedProx vs all Byzantine defenses")
    ap.add_argument("--fedprox-mu", type=float, default=0.01)
    ap.add_argument("--partition", choices=["identity", "dirichlet", "iid"], default="identity")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
    ap.add_argument("--decouple-head", action="store_true", help="Keep ArcFace head local on clients (FedPer)")
    ap.add_argument("--ldp-clip", type=float, default=0.0, help="LDP L2 clip norm on encoder delta (0 disables)")
    ap.add_argument("--ldp-sigma", type=float, default=0.0, help="LDP Gaussian noise multiplier")
    ap.add_argument("--audit-ldp-clip", type=float, default=1.0, help="Clip norm for Decoupled+LDP privacy audit")
    ap.add_argument("--audit-ldp-sigma", type=float, default=0.05, help="Noise sigma for Decoupled+LDP privacy audit")
    ap.add_argument("--skip-privacy-eval", action="store_true", help="Skip Decoupled+LDP FL comparison & audit")
    ap.add_argument("--device", choices=["cpu", "auto"], default="cpu")
    args = ap.parse_args()

    if args.modality != "both":
        print("This clean protocol report expects both modalities; set --modality both.")
        sys.exit(1)

    disjoint_checks = verify_disjoint_splits()
    print(f"Verified identity-disjoint clean splits: {disjoint_checks}")

    set_seed(args.seeds[0])
    device = torch.device("cpu")
    print(
        f"Device: {device} | PyTorch: {torch.__version__} | Flower: {fl.__version__} | "
        f"Clean splits: {CLEAN_DIR}"
    )
    os.makedirs(OUT_DIR, exist_ok=True)
    work_dir = tempfile.mkdtemp(prefix="bifed_clean_")

    if args.byzantine_benchmark:
        try:
            run_byzantine_benchmark(args, device, work_dir)
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
        return

    # Deterministic raw frozen baselines (val/test) once.
    raw_baseline: Dict[str, Any] = {}
    for modality in ("face", "voice"):
        Xv, yv = load_clean_split(modality, "val")
        Xt, yt = load_clean_split(modality, "test")
        val_metrics, val_scores = eval_embeddings(Xv, yv, seed=42, return_scores=True)
        test_metrics, test_scores = eval_embeddings(Xt, yt, seed=42, return_scores=True)
        test_metrics["at_val_threshold"] = operating_point(
            test_scores[0], test_scores[1], val_metrics["eer_threshold"]
        )
        raw_baseline[modality] = {
            "val": val_metrics,
            "test": test_metrics,
            "val_scores": val_scores,
            "test_scores": test_scores,
        }
    raw_baseline["fusion"] = calibrate_and_fuse(
        raw_baseline["face"]["val_scores"],
        raw_baseline["voice"]["val_scores"],
        raw_baseline["face"]["test_scores"],
        raw_baseline["voice"]["test_scores"],
    )
    print(
        f"[Raw baseline fusion] w_face={raw_baseline['fusion']['w_face']:.2f} "
        f"val EER={raw_baseline['fusion']['val_metrics']['eer']*100:.2f}% "
        f"test EER={raw_baseline['fusion']['test_metrics']['eer']*100:.2f}%"
    )

    seed_results = []
    privacy_eval = None
    privacy_audits: Dict[str, Any] = {}
    try:
        for seed in args.seeds:
            seed_results.append(run_seed(int(seed), args, device, work_dir))
        if not args.skip_privacy_eval:
            print(f"\n{'=' * 72}\nPrivacy-Preserving Flower FL (Decoupled ArcFace Head + LDP) & Audit\n{'=' * 72}")
            priv_mods: Dict[str, Any] = {}
            for mod in ("face", "voice"):
                priv_mods[mod] = run_flower_modality(
                    mod,
                    42,
                    args,
                    device,
                    work_dir,
                    decouple_head=True,
                    ldp_clip=args.audit_ldp_clip,
                    ldp_sigma=args.audit_ldp_sigma,
                    tag="decoupled_ldp",
                )
                print(
                    f"[Decoupled+LDP FL {mod}] val EER={priv_mods[mod]['val_metrics']['eer']*100:.3f}% "
                    f"| test EER={priv_mods[mod]['test_metrics']['eer']*100:.3f}% AUC={priv_mods[mod]['test_metrics']['roc_auc']*100:.3f}%"
                )
                privacy_audits[mod] = run_privacy_audit(mod, 42, args, device)
                print(
                    f"[Privacy Audit {mod}] shared_proto_cos={privacy_audits[mod]['shared_head_prototype_cos_mean']:.4f} "
                    f"| unprotected_svd={privacy_audits[mod]['unprotected_input_svd_cos']:.4f} "
                    f"-> ldp_svd={privacy_audits[mod]['ldp_protected_input_svd_cos']:.4f}"
                )
            priv_fusion = calibrate_and_fuse(
                priv_mods["face"]["val_scores"],
                priv_mods["voice"]["val_scores"],
                priv_mods["face"]["test_scores"],
                priv_mods["voice"]["test_scores"],
            )
            print(
                f"[Decoupled+LDP FL fusion] w_face={priv_fusion['w_face']:.2f} "
                f"val EER={priv_fusion['val_metrics']['eer']*100:.3f}% "
                f"| test EER={priv_fusion['test_metrics']['eer']*100:.3f}% AUC={priv_fusion['test_metrics']['roc_auc']*100:.3f}%"
            )
            privacy_eval = {
                "face": priv_mods["face"],
                "voice": priv_mods["voice"],
                "fusion": priv_fusion,
            }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    seed42 = next((r for r in seed_results if r["seed"] == 42), seed_results[0])
    save_clean_bundle(seed42, args)
    write_report(seed_results, raw_baseline, disjoint_checks, privacy_eval, privacy_audits, args)

    def _strip_scores(res: Dict[str, Any]) -> Dict[str, Any]:
        out = {}
        for mod in ("face", "voice"):
            out[mod] = {
                "best_round": res["flower"][mod]["best_round"],
                "client_summary": res["flower"][mod]["client_summary"],
                "val_metrics": res["flower"][mod]["val_metrics"],
                "test_metrics": res["flower"][mod]["test_metrics"],
                "history": res["flower"][mod]["history"],
                "centralized_val_metrics": res["centralized"][mod]["val_metrics"],
                "centralized_test_metrics": res["centralized"][mod]["test_metrics"],
            }
        out["flower_fusion"] = {
            k: v for k, v in res["flower_fusion"].items() if k in (
                "w_face", "w_voice", "face_min", "face_max", "voice_min", "voice_max",
                "fused_eer_threshold", "val_metrics", "test_metrics"
            )
        }
        out["centralized_fusion"] = {
            k: v for k, v in res["centralized_fusion"].items() if k in (
                "w_face", "w_voice", "face_min", "face_max", "voice_min", "voice_max",
                "fused_eer_threshold", "val_metrics", "test_metrics"
            )
        }
        out["seed"] = res["seed"]
        return out

    payload = {
        "framework": "flower",
        "protocol": "clean identity-disjoint train/val/test; validation-only selection",
        "config": vars(args),
        "disjoint_checks": disjoint_checks,
        "seed_results": [_strip_scores(r) for r in seed_results],
        "privacy_eval": (
            {
                "face_val": privacy_eval["face"]["val_metrics"],
                "face_test": privacy_eval["face"]["test_metrics"],
                "voice_val": privacy_eval["voice"]["val_metrics"],
                "voice_test": privacy_eval["voice"]["test_metrics"],
                "fusion_val": privacy_eval["fusion"]["val_metrics"],
                "fusion_test": privacy_eval["fusion"]["test_metrics"],
                "w_face": privacy_eval["fusion"]["w_face"],
            }
            if privacy_eval is not None
            else None
        ),
        "privacy_audits": privacy_audits,
        "raw_baseline": {
            "face": {k: raw_baseline["face"][k] for k in ("val", "test")},
            "voice": {k: raw_baseline["voice"][k] for k in ("val", "test")},
            "fusion": raw_baseline["fusion"],
        },
    }
    with open(HISTORY_PATH, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved report -> {REPORT_PATH}")
    print(f"Saved history -> {HISTORY_PATH}")
    print(f"Saved clean central bundle -> {OUT_DIR}")


if __name__ == "__main__":
    main()
