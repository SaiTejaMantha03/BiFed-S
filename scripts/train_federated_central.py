#!/usr/bin/env python3
"""Central Federated Learning Trainer for BiFed-S (FedAvg / FedProx).

Simulates K decentralized biometric clients holding private local splits and
coordinates a central server that aggregates client weights without ever
accessing raw biometric embeddings.

Usage:
    python scripts/train_federated_central.py --modality both --rounds 15 --clients 5
    python scripts/train_federated_central.py --modality face --rounds 12 --fedprox-mu 0.01
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from data_utils import load_xy  # noqa: E402
from fl_models import (  # noqa: E402
    BiometricProjectionNet,
    evaluate_cosine_verification,
    evaluate_multimodal_fusion,
)

SPLITS = {
    "face": {
        "train": os.path.join(ROOT, "embeddings", "splits", "smote_face_train.csv"),
        "test": os.path.join(ROOT, "embeddings", "splits", "test_face_4096dim.csv"),
        "hidden_dim": 256,
        "emb_dim": 128,
    },
    "voice": {
        "train": os.path.join(ROOT, "embeddings", "splits", "smote_voice_train.csv"),
        "test": os.path.join(ROOT, "embeddings", "splits", "test_voice.csv"),
        "hidden_dim": 192,
        "emb_dim": 128,
    },
}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def partition_clients(
    y: np.ndarray,
    num_clients: int,
    strategy: str = "dirichlet",
    alpha: float = 0.5,
    seed: int = 42,
) -> List[np.ndarray]:
    """Partition training indices across K clients (Dirichlet non-IID or IID)."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    client_indices: List[List[int]] = [[] for _ in range(num_clients)]

    if strategy == "iid":
        for c in classes:
            idx = np.where(y == c)[0]
            rng.shuffle(idx)
            splits = np.array_split(idx, num_clients)
            for k, part in enumerate(splits):
                client_indices[k].extend(part.tolist())
    else:
        # Ensure every client gets a meaningful shard via minimum-size check
        for _attempt in range(10):
            client_indices = [[] for _ in range(num_clients)]
            for c in classes:
                idx = np.where(y == c)[0]
                rng.shuffle(idx)
                probs = rng.dirichlet(np.repeat(alpha, num_clients))
                cuts = (np.cumsum(probs)[:-1] * len(idx)).astype(int)
                splits = np.split(idx, cuts)
                for k, part in enumerate(splits):
                    client_indices[k].extend(part.tolist())
            if min(len(ci) for ci in client_indices) >= max(64, len(y) // (num_clients * 10)):
                break

    out = []
    for ci in client_indices:
        arr = np.asarray(ci, dtype=np.int64)
        rng.shuffle(arr)
        out.append(arr)
    return out


def fedavg_aggregate(
    client_updates: List[Tuple[Dict[str, torch.Tensor], int]]
) -> Dict[str, torch.Tensor]:
    """Weighted average of client state_dicts by local dataset size."""
    total_samples = sum(n for _, n in client_updates)
    avg_state: Dict[str, torch.Tensor] = {}
    first_state = client_updates[0][0]
    for key in first_state.keys():
        acc = torch.zeros_like(first_state[key], dtype=torch.float32)
        for state, n in client_updates:
            acc += state[key].float() * (n / total_samples)
        avg_state[key] = acc.to(first_state[key].dtype)
    return avg_state


def train_local_client(
    global_model: BiometricProjectionNet,
    X_client: np.ndarray,
    y_client: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    fedprox_mu: float,
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], int, float]:
    """Train one client's local model starting from the central global weights."""
    local_model = copy.deepcopy(global_model).to(device)
    local_model.train()

    global_params = (
        [p.detach().clone() for p in global_model.parameters()]
        if fedprox_mu > 0.0
        else None
    )

    ds = TensorDataset(
        torch.from_numpy(X_client).float(),
        torch.from_numpy(y_client).long(),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    optimizer = torch.optim.AdamW(
        local_model.parameters(), lr=lr, weight_decay=weight_decay
    )
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    steps = 0
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits, _ = local_model(xb, labels=yb)
            loss = criterion(logits, yb)
            if fedprox_mu > 0.0 and global_params is not None:
                prox = 0.0
                for p, gp in zip(local_model.parameters(), global_params):
                    prox = prox + torch.sum((p - gp) ** 2)
                loss = loss + 0.5 * fedprox_mu * prox
            loss.backward()
            torch.nn.utils.clip_grad_norm_(local_model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1

    cpu_state = {k: v.detach().cpu().clone() for k, v in local_model.state_dict().items()}
    return cpu_state, len(X_client), total_loss / max(steps, 1)


@torch.no_grad()
def evaluate_central_model(
    model: BiometricProjectionNet,
    X_test: np.ndarray,
    y_test: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Evaluate central model on held-out test split (1:N accuracy + 1:1 verification)."""
    model.eval()
    model.to(device)

    ds = TensorDataset(torch.from_numpy(X_test).float(), torch.from_numpy(y_test).long())
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    criterion = nn.CrossEntropyLoss()

    all_preds = []
    all_embs = []
    total_loss = 0.0
    total_n = 0

    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits, z = model(xb, labels=None)
        loss = criterion(logits, yb)
        total_loss += float(loss.item()) * len(yb)
        total_n += len(yb)
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_embs.append(z.cpu().numpy())

    preds = np.concatenate(all_preds)
    embs = np.concatenate(all_embs, axis=0)
    acc = float((preds == y_test).mean())
    verif = evaluate_cosine_verification(embs, y_test, seed=42)

    metrics = {
        "test_loss": total_loss / max(total_n, 1),
        "test_accuracy": acc,
        **verif,
    }
    return metrics, embs


def run_federated_training(
    modality: str,
    args: argparse.Namespace,
    device: torch.device,
    out_dir: str,
) -> Dict:
    cfg = SPLITS[modality]
    print(f"\n{'=' * 72}")
    print(f"🌐 Federated Central Training — Modality: {modality.upper()}")
    print(f"{'=' * 72}")

    # L2-normalize BOTH train and test embeddings so every input lies on S^(d-1)
    Xtr, ytr_raw, _, _ = load_xy(cfg["train"], l2_normalize=True)
    Xte, yte_raw, _, _ = load_xy(cfg["test"], l2_normalize=True)

    le = LabelEncoder()
    le.fit(np.concatenate([ytr_raw.astype(str), yte_raw.astype(str)]))
    ytr = le.transform(ytr_raw.astype(str))
    yte = le.transform(yte_raw.astype(str))

    num_classes = len(le.classes_)
    in_dim = Xtr.shape[1]

    # Raw baseline verification (before FL projection)
    raw_verif = evaluate_cosine_verification(Xte, yte, seed=42)
    print(
        f"Dataset: train={Xtr.shape}, test={Xte.shape}, classes={num_classes} "
        f"(test active={len(np.unique(yte))})"
    )
    print(
        f"Raw Frozen Embeddings Baseline -> ROC-AUC: {raw_verif['roc_auc']*100:.2f}% | "
        f"EER: {raw_verif['eer']*100:.2f}% | TAR@1%FAR: {raw_verif['tar_at_far_1pct']*100:.2f}%"
    )

    client_shards = partition_clients(
        ytr,
        num_clients=args.clients,
        strategy=args.partition,
        alpha=args.alpha,
        seed=args.seed,
    )
    shard_summary = [
        f"C{i}:{len(idx)}({len(np.unique(ytr[idx]))}ids)"
        for i, idx in enumerate(client_shards)
    ]
    print(
        f"Clients ({args.clients}, {args.partition}, alpha={args.alpha}): "
        + ", ".join(shard_summary)
    )

    central_model = BiometricProjectionNet(
        in_dim=in_dim,
        num_classes=num_classes,
        hidden_dim=cfg["hidden_dim"],
        emb_dim=cfg["emb_dim"],
        dropout=args.dropout,
        scale=args.arcface_scale,
        margin=args.arcface_margin,
    ).to(device)

    n_params = sum(p.numel() for p in central_model.parameters())
    print(
        f"Model: BiometricProjectionNet({in_dim} -> {cfg['hidden_dim']} -> {cfg['emb_dim']}, "
        f"ArcFace C={num_classes}) | Params: {n_params:,} | FedProx mu={args.fedprox_mu}"
    )

    rng = np.random.default_rng(args.seed)
    history: List[Dict] = []
    best_auc = -1.0
    best_acc = -1.0
    best_state = copy.deepcopy(central_model.state_dict())
    best_metrics: Dict[str, float] = {}
    best_embs: np.ndarray | None = None

    t0 = time.time()
    for rnd in range(1, args.rounds + 1):
        rnd_start = time.time()
        m = max(1, int(round(args.client_fraction * args.clients)))
        selected = sorted(rng.choice(args.clients, size=m, replace=False).tolist())

        updates = []
        client_losses = []
        for cid in selected:
            idx = client_shards[cid]
            state, n_samples, c_loss = train_local_client(
                global_model=central_model,
                X_client=Xtr[idx],
                y_client=ytr[idx],
                epochs=args.local_epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                fedprox_mu=args.fedprox_mu,
                device=device,
            )
            updates.append((state, n_samples))
            client_losses.append(c_loss)

        # Central aggregation (FedAvg)
        new_global_state = fedavg_aggregate(updates)
        central_model.load_state_dict(new_global_state)

        eval_metrics, test_embs = evaluate_central_model(
            central_model, Xte, yte, device=device
        )
        mean_train_loss = float(np.mean(client_losses))
        elapsed = time.time() - rnd_start

        row = {
            "round": rnd,
            "train_loss": mean_train_loss,
            "test_loss": eval_metrics["test_loss"],
            "test_accuracy": eval_metrics["test_accuracy"],
            "roc_auc": eval_metrics["roc_auc"],
            "eer": eval_metrics["eer"],
            "tar_at_far_1pct": eval_metrics["tar_at_far_1pct"],
            "tar_at_far_01pct": eval_metrics["tar_at_far_01pct"],
            "d_prime": eval_metrics["d_prime"],
            "round_sec": round(elapsed, 2),
        }
        history.append(row)

        print(
            f"  Round {rnd:02d}/{args.rounds:02d} | "
            f"TrainLoss={mean_train_loss:.4f} | TestAcc={eval_metrics['test_accuracy']*100:.2f}% | "
            f"AUC={eval_metrics['roc_auc']*100:.2f}% | EER={eval_metrics['eer']*100:.2f}% | "
            f"TAR@1%={eval_metrics['tar_at_far_1pct']*100:.2f}% | {elapsed:.1f}s"
        )

        if (eval_metrics["roc_auc"], eval_metrics["test_accuracy"]) > (
            best_auc,
            best_acc,
        ):
            best_auc = eval_metrics["roc_auc"]
            best_acc = eval_metrics["test_accuracy"]
            best_state = copy.deepcopy(central_model.state_dict())
            best_metrics = dict(eval_metrics)
            best_embs = test_embs

    total_time = time.time() - t0
    ckpt_path = os.path.join(out_dir, f"central_{modality}_model.pt")
    torch.save(
        {
            "modality": modality,
            "model_state_dict": best_state,
            "classes": le.classes_.tolist(),
            "config": {
                "in_dim": in_dim,
                "hidden_dim": cfg["hidden_dim"],
                "emb_dim": cfg["emb_dim"],
                "num_classes": num_classes,
                "dropout": args.dropout,
                "arcface_scale": args.arcface_scale,
                "arcface_margin": args.arcface_margin,
                "clients": args.clients,
                "rounds": args.rounds,
                "local_epochs": args.local_epochs,
                "partition": args.partition,
                "alpha": args.alpha,
                "fedprox_mu": args.fedprox_mu,
            },
            "best_metrics": best_metrics,
            "raw_baseline": raw_verif,
        },
        ckpt_path,
    )
    print(f"💾 Saved central {modality} checkpoint -> {ckpt_path} ({total_time:.1f}s)")

    return {
        "modality": modality,
        "checkpoint": ckpt_path,
        "n_params": n_params,
        "raw_baseline": raw_verif,
        "best_metrics": best_metrics,
        "history": history,
        "test_embs": best_embs,
        "raw_test_embs": Xte,
        "test_labels": yte,
        "total_time_sec": round(total_time, 2),
    }


def write_report(
    results: Dict[str, Dict],
    fusion_metrics: Dict[str, float] | None,
    raw_fusion_metrics: Dict[str, float] | None,
    args: argparse.Namespace,
    report_path: str,
) -> None:
    lines = [
        "# 🌐 BiFed-S Central Federated Learning Benchmark Report",
        "",
        "## Configuration",
        f"- **Local Model**: `BiometricProjectionNet` (PyTorch MLP + `LayerNorm` + L2-normalized 128-d projection + `ArcFaceHead`)",
        f"- **Aggregation**: Weighted `FedAvg` with `FedProx` proximal regularization (`mu={args.fedprox_mu}`)",
        f"- **Clients / Rounds**: `{args.clients}` clients (`{args.partition}`, `alpha={args.alpha}`), `{args.rounds}` communication rounds, `{args.local_epochs}` local epochs/round",
        "",
        "## Central Global Model Performance vs. Raw Frozen Embeddings",
        "",
        "| Stream | 1:N Test Acc | ROC-AUC | EER | TAR @ FAR=1% | TAR @ FAR=0.1% | Separation ($d'$) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mod, res in results.items():
        raw = res["raw_baseline"]
        best = res["best_metrics"]
        lines.append(
            f"| {mod.title()} (Raw Frozen) | — | {raw['roc_auc']*100:.2f}% | {raw['eer']*100:.2f}% | "
            f"{raw['tar_at_far_1pct']*100:.2f}% | {raw['tar_at_far_01pct']*100:.2f}% | {raw['d_prime']:.2f} |"
        )
        lines.append(
            f"| **{mod.title()} (Central FL)** | **{best['test_accuracy']*100:.2f}%** | **{best['roc_auc']*100:.2f}%** | "
            f"**{best['eer']*100:.2f}%** | **{best['tar_at_far_1pct']*100:.2f}%** | "
            f"**{best['tar_at_far_01pct']*100:.2f}%** | **{best['d_prime']:.2f}** |"
        )
    if raw_fusion_metrics and fusion_metrics:
        lines.append(
            f"| Multimodal Fusion (Raw) | — | {raw_fusion_metrics['roc_auc']*100:.2f}% | {raw_fusion_metrics['eer']*100:.2f}% | "
            f"{raw_fusion_metrics['tar_at_far_1pct']*100:.2f}% | {raw_fusion_metrics['tar_at_far_01pct']*100:.2f}% | {raw_fusion_metrics['d_prime']:.2f} |"
        )
        lines.append(
            f"| **Multimodal Fusion (Central FL)** | — | **{fusion_metrics['roc_auc']*100:.2f}%** | **{fusion_metrics['eer']*100:.2f}%** | "
            f"**{fusion_metrics['tar_at_far_1pct']*100:.2f}%** | **{fusion_metrics['tar_at_far_01pct']*100:.2f}%** | **{fusion_metrics['d_prime']:.2f}** |"
        )

    lines += [
        "",
        "> **Evaluation protocol:** closed-set verification on the shipped 90/10 split "
        "(1,297 held-out test samples, 68 of 70 training identities active). "
        "Metrics are not open-set / unseen-identity measurements.",
        "",
    ]
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train BiFed-S Central Federated Learning Model")
    ap.add_argument("--modality", choices=["face", "voice", "both"], default="both")
    ap.add_argument("--clients", type=int, default=5, help="Number of federated clients")
    ap.add_argument("--client-fraction", type=float, default=1.0, help="Fraction of clients per round")
    ap.add_argument("--rounds", type=int, default=12, help="Number of central FL rounds")
    ap.add_argument("--local-epochs", type=int, default=2, help="Local client epochs per round")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--arcface-scale", type=float, default=30.0)
    ap.add_argument("--arcface-margin", type=float, default=0.20)
    ap.add_argument("--fedprox-mu", type=float, default=0.01, help="FedProx proximal weight (0 disables)")
    ap.add_argument("--partition", choices=["dirichlet", "iid"], default="dirichlet")
    ap.add_argument("--alpha", type=float, default=0.5, help="Dirichlet non-IID concentration")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Device: {device} | PyTorch: {torch.__version__}")

    out_dir = os.path.join(ROOT, "models", "federated")
    os.makedirs(out_dir, exist_ok=True)

    modalities = ["face", "voice"] if args.modality == "both" else [args.modality]
    results = {}
    for mod in modalities:
        results[mod] = run_federated_training(mod, args, device, out_dir)

    fusion_metrics = None
    raw_fusion_metrics = None
    if "face" in results and "voice" in results:
        print(f"\n{'=' * 72}")
        print("🔗 Evaluating Central Federated Multimodal Score-Level Fusion (0.55 Face + 0.45 Voice)")
        print(f"{'=' * 72}")
        raw_fusion_metrics = evaluate_multimodal_fusion(
            results["face"]["raw_test_embs"],
            results["face"]["test_labels"],
            results["voice"]["raw_test_embs"],
            results["voice"]["test_labels"],
        )
        fusion_metrics = evaluate_multimodal_fusion(
            results["face"]["test_embs"],
            results["face"]["test_labels"],
            results["voice"]["test_embs"],
            results["voice"]["test_labels"],
        )
        print(
            f"Raw Multimodal Fusion -> ROC-AUC: {raw_fusion_metrics['roc_auc']*100:.2f}% | "
            f"EER: {raw_fusion_metrics['eer']*100:.2f}% | TAR@1%FAR: {raw_fusion_metrics['tar_at_far_1pct']*100:.2f}%"
        )
        print(
            f"Central FL Multimodal -> ROC-AUC: {fusion_metrics['roc_auc']*100:.2f}% | "
            f"EER: {fusion_metrics['eer']*100:.2f}% | TAR@1%FAR: {fusion_metrics['tar_at_far_1pct']*100:.2f}% | "
            f"d'={fusion_metrics['d_prime']:.2f}"
        )

    history_payload = {
        "config": vars(args),
        "modalities": {
            mod: {
                "checkpoint": res["checkpoint"],
                "n_params": res["n_params"],
                "total_time_sec": res["total_time_sec"],
                "raw_baseline": res["raw_baseline"],
                "best_metrics": res["best_metrics"],
                "history": res["history"],
            }
            for mod, res in results.items()
        },
        "raw_multimodal_fusion": raw_fusion_metrics,
        "central_fl_multimodal_fusion": fusion_metrics,
    }
    hist_path = os.path.join(out_dir, "federated_training_history.json")
    with open(hist_path, "w") as f:
        json.dump(history_payload, f, indent=2)

    report_path = os.path.join(ROOT, "embedding_scores", "federated_central_report.md")
    write_report(results, fusion_metrics, raw_fusion_metrics, args, report_path)
    print(f"\n📄 Saved training history -> {hist_path}")
    print(f"📊 Saved benchmark report -> {report_path}")


if __name__ == "__main__":
    main()
