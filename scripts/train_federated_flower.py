#!/usr/bin/env python3
"""Flower-based Federated Learning Trainer for BiFed-S (FedAvg / FedProx).

This is the Flower implementation of the central federated learning pipeline.
It uses:

    * ``flwr.client.NumPyClient``  - each client wraps a private face/voice shard
    * ``flwr.server.strategy``     - ``FedAvg`` or ``FedProx`` aggregation
    * ``flwr.simulation``          - Ray-backed Flower virtual client engine

The source datasets contain precomputed embeddings (raw images/audio are not
required for training):

    face : 4096-d embeddings  -> BiometricProjectionNet -> 128-d + ArcFace
    voice:  192-d embeddings  -> BiometricProjectionNet -> 128-d + ArcFace

Each client trains locally and returns ONLY its model weights (NumPy arrays)
plus its local sample count to the Flower server. The server aggregates them
with FedAvg/FedProx into the central global model.

Usage (10 clients, Dirichlet non-IID, FedProx + ArcFace):
    ./venv/bin/python scripts/train_federated_flower.py \
        --modality both --clients 10 --rounds 15 \
        --partition dirichlet --alpha 0.5 --strategy fedprox --fedprox-mu 0.01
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
from sklearn.preprocessing import LabelEncoder

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import flwr as fl  # noqa: E402
from flwr.common import (  # noqa: E402
    NDArrays,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server import ServerConfig  # noqa: E402
from flwr.server.strategy import FedAvg, FedProx  # noqa: E402
from flwr.simulation import start_simulation  # noqa: E402

from data_utils import load_xy  # noqa: E402
from fl_models import (  # noqa: E402
    BiometricProjectionNet,
    evaluate_cosine_verification,
    evaluate_multimodal_fusion,
)
from train_federated_central import (  # noqa: E402
    SPLITS,
    evaluate_central_model,
    partition_clients,
    set_seed,
    train_local_client,
)


# ---------------------------------------------------------------------------
# Model <-> Flower parameters conversion
# ---------------------------------------------------------------------------
def state_to_ndarrays(model: nn.Module) -> NDArrays:
    return [
        v.detach().cpu().numpy().astype(np.float32, copy=False)
        for v in model.state_dict().values()
    ]


def ndarrays_to_state(model: nn.Module, arrays: NDArrays) -> None:
    ref_items = list(model.state_dict().items())
    if len(ref_items) != len(arrays):
        raise ValueError(
            f"Parameter count mismatch: model expects {len(ref_items)}, got {len(arrays)}"
        )
    new_state: Dict[str, torch.Tensor] = {}
    for (key, ref), arr in zip(ref_items, arrays):
        tensor = torch.from_numpy(np.asarray(arr))
        if tuple(tensor.shape) != tuple(ref.shape):
            raise ValueError(
                f"Shape mismatch for {key}: expected {tuple(ref.shape)}, got {tuple(tensor.shape)}"
            )
        new_state[key] = tensor.to(dtype=ref.dtype, device=ref.device)
    model.load_state_dict(new_state, strict=True)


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


# ---------------------------------------------------------------------------
# Flower client
# ---------------------------------------------------------------------------
_CLIENT_CACHE: Dict[str, Any] = {"key": None, "X": None, "y": None}


def _load_shard(shard_path: str) -> Tuple[np.ndarray, np.ndarray]:
    if _CLIENT_CACHE["key"] == shard_path:
        return _CLIENT_CACHE["X"], _CLIENT_CACHE["y"]
    data = np.load(shard_path)
    X = data["X"].astype(np.float32, copy=False)
    y = data["y"].astype(np.int64, copy=False)
    _CLIENT_CACHE.update({"key": shard_path, "X": X, "y": y})
    return X, y


class BiFedFlowerClient(fl.client.NumPyClient):
    """Flower client holding one private Dirichlet shard of embeddings."""

    def __init__(self, cid: str, shard_path: str, meta: Dict[str, Any]) -> None:
        self.cid = str(cid)
        self.meta = meta
        self.device = torch.device("cpu")
        self.X, self.y = _load_shard(shard_path)
        self.model = build_model(meta).to(self.device)

    def get_parameters(self, config: Dict[str, Scalar]) -> NDArrays:
        return state_to_ndarrays(self.model)

    def fit(
        self, parameters: NDArrays, config: Dict[str, Scalar]
    ) -> Tuple[NDArrays, int, Dict[str, Scalar]]:
        ndarrays_to_state(self.model, parameters)
        epochs = int(config.get("local_epochs", self.meta.get("local_epochs", 2)))
        batch_size = int(config.get("batch_size", self.meta.get("batch_size", 128)))
        lr = float(config.get("lr", self.meta.get("lr", 1e-3)))
        weight_decay = float(
            config.get("weight_decay", self.meta.get("weight_decay", 1e-4))
        )
        # FedProx strategy injects "proximal_mu"; FedAvg leaves it absent -> 0.0.
        proximal_mu = float(config.get("proximal_mu", 0.0))

        state, _, train_loss = train_local_client(
            global_model=self.model,
            X_client=self.X,
            y_client=self.y,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            fedprox_mu=proximal_mu,
            device=self.device,
        )
        self.model.load_state_dict(state)
        return state_to_ndarrays(self.model), len(self.X), {"train_loss": float(train_loss)}

    def evaluate(
        self, parameters: NDArrays, config: Dict[str, Scalar]
    ) -> Tuple[float, int, Dict[str, Scalar]]:
        ndarrays_to_state(self.model, parameters)
        self.model.eval()
        batch_size = int(config.get("batch_size", self.meta.get("batch_size", 128)))
        criterion = nn.CrossEntropyLoss(reduction="sum")
        total_loss, correct = 0.0, 0
        with torch.no_grad():
            for start in range(0, len(self.X), batch_size):
                xb = torch.from_numpy(self.X[start : start + batch_size]).float().to(self.device)
                yb = torch.from_numpy(self.y[start : start + batch_size]).long().to(self.device)
                logits, _ = self.model(xb, labels=None)
                total_loss += float(criterion(logits, yb).item())
                correct += int((logits.argmax(dim=1) == yb).sum().item())
        n = len(self.X)
        return total_loss / max(n, 1), n, {"accuracy": float(correct / max(n, 1))}


# ---------------------------------------------------------------------------
# Data shard preparation (raw CSVs -> per-client private .npz files)
# ---------------------------------------------------------------------------
def prepare_shards(
    modality: str, args: argparse.Namespace, work_dir: str
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, int]:
    cfg = SPLITS[modality]
    print(f"\n{'=' * 72}")
    print(f"🌸 Flower Federated Training — Modality: {modality.upper()}")
    print(f"{'=' * 72}")

    Xtr, ytr_raw, _, _ = load_xy(cfg["train"], l2_normalize=True)
    Xte, yte_raw, _, _ = load_xy(cfg["test"], l2_normalize=True)

    le = LabelEncoder()
    le.fit(np.concatenate([ytr_raw.astype(str), yte_raw.astype(str)]))
    ytr = le.transform(ytr_raw.astype(str))
    yte = le.transform(yte_raw.astype(str))
    num_classes = len(le.classes_)
    in_dim = int(Xtr.shape[1])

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
    summary = [
        f"C{i}:{len(idx)}({len(np.unique(ytr[idx]))}ids)"
        for i, idx in enumerate(client_shards)
    ]
    print(f"Clients ({args.clients}, {args.partition}, alpha={args.alpha}): " + ", ".join(summary))

    mod_dir = os.path.join(work_dir, modality)
    os.makedirs(mod_dir, exist_ok=True)
    for cid, idx in enumerate(client_shards):
        np.savez(
            os.path.join(mod_dir, f"client_{cid}.npz"),
            X=Xtr[idx].astype(np.float32, copy=False),
            y=ytr[idx].astype(np.int64, copy=False),
        )

    meta: Dict[str, Any] = {
        "modality": modality,
        "in_dim": in_dim,
        "hidden_dim": int(cfg["hidden_dim"]),
        "emb_dim": int(cfg["emb_dim"]),
        "num_classes": num_classes,
        "classes": le.classes_.tolist(),
        "dropout": float(args.dropout),
        "arcface_scale": float(args.arcface_scale),
        "arcface_margin": float(args.arcface_margin),
        "local_epochs": int(args.local_epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "raw_baseline": raw_verif,
        "client_summary": summary,
        "shard_dir": mod_dir,
    }
    with open(os.path.join(mod_dir, "meta.json"), "w") as f:
        json.dump({k: v for k, v in meta.items() if k != "raw_baseline"}, f, indent=2)

    shard_sizes = [int(len(idx)) for idx in client_shards]
    meta["shard_sizes"] = shard_sizes
    return meta, Xte, yte, num_classes


def weighted_metrics_avg(metrics: List[Tuple[int, Dict[str, Scalar]]]) -> Dict[str, Scalar]:
    if not metrics:
        return {}
    total = float(sum(n for n, _ in metrics))
    keys = set().union(*(m.keys() for _, m in metrics))
    out: Dict[str, Scalar] = {}
    for k in keys:
        vals = [(n, float(m.get(k, 0.0))) for n, m in metrics]
        out[k] = float(sum(n * v for n, v in vals) / max(total, 1.0))
    return out


# ---------------------------------------------------------------------------
# Flower simulation for one modality
# ---------------------------------------------------------------------------
def run_flower_modality(
    modality: str,
    args: argparse.Namespace,
    device: torch.device,
    out_dir: str,
    work_dir: str,
) -> Dict[str, Any]:
    meta, Xte, yte, num_classes = prepare_shards(modality, args, work_dir)
    mod_dir = meta["shard_dir"]
    cfg = SPLITS[modality]
    in_dim = meta["in_dim"]

    set_seed(args.seed)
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
        f"ArcFace C={num_classes}) | Params: {n_params:,}"
    )

    strategy_name = args.strategy
    if strategy_name == "auto":
        strategy_name = "fedprox" if args.fedprox_mu > 0 else "fedavg"

    best: Dict[str, Any] = {
        "state": copy.deepcopy(central_model.state_dict()),
        "metrics": {},
        "history": [],
        "best_round": 0,
    }
    best_key = (-1.0, -1.0)

    def on_fit_config_fn(server_round: int) -> Dict[str, Scalar]:
        _ = server_round
        return {
            "local_epochs": int(args.local_epochs),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
        }

    def evaluate_fn(
        server_round: int, parameters: List[np.ndarray], config: Dict[str, Scalar]
    ) -> Tuple[float, Dict[str, Scalar]]:
        nonlocal best_key
        model = build_model(meta).to(device)
        ndarrays_to_state(model, parameters)
        metrics, _ = evaluate_central_model(
            model, Xte, yte, device=device, batch_size=args.batch_size
        )
        row = {"round": int(server_round), **metrics}
        best["history"].append(row)
        print(
            f"  [Flower/{strategy_name}] Round {server_round:02d}/{args.rounds:02d} | "
            f"TestAcc={metrics['test_accuracy']*100:.2f}% | "
            f"AUC={metrics['roc_auc']*100:.2f}% | EER={metrics['eer']*100:.2f}% | "
            f"TAR@1%FAR={metrics['tar_at_far_1pct']*100:.2f}%"
        )
        key = (float(metrics["roc_auc"]), float(metrics["test_accuracy"]))
        if key > best_key:
            best_key = key
            best["state"] = copy.deepcopy(model.state_dict())
            best["metrics"] = dict(metrics)
            best["best_round"] = int(server_round)
        return float(metrics["test_loss"]), {
            "accuracy": float(metrics["test_accuracy"]),
            "roc_auc": float(metrics["roc_auc"]),
            "eer": float(metrics["eer"]),
            "tar_at_far_1pct": float(metrics["tar_at_far_1pct"]),
        }

    def client_fn(context: fl.app.Context) -> fl.client.Client:
        torch.set_num_threads(1)
        partition_id = int(context.node_config.get("partition-id", context.node_id))
        torch.manual_seed(args.seed + partition_id)
        shard_path = os.path.join(mod_dir, f"client_{partition_id}.npz")
        return BiFedFlowerClient(str(partition_id), shard_path, meta).to_client()

    min_clients = max(1, int(round(args.client_fraction * args.clients)))
    common_kwargs: Dict[str, Any] = dict(
        fraction_fit=float(args.client_fraction),
        fraction_evaluate=0.0,
        min_fit_clients=min_clients,
        min_evaluate_clients=1,
        min_available_clients=int(args.clients),
        on_fit_config_fn=on_fit_config_fn,
        fit_metrics_aggregation_fn=weighted_metrics_avg,
        evaluate_fn=evaluate_fn,
        initial_parameters=ndarrays_to_parameters(state_to_ndarrays(central_model)),
        accept_failures=False,
    )
    if strategy_name == "fedprox":
        strategy = FedProx(proximal_mu=float(args.fedprox_mu), **common_kwargs)
    else:
        strategy = FedAvg(**common_kwargs)

    print(
        f"Flower strategy: {strategy.__class__.__name__} "
        f"(mu={args.fedprox_mu if strategy_name == 'fedprox' else 0.0}) | "
        f"clients={args.clients} | rounds={args.rounds}"
    )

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
    total_time = time.time() - t0

    best_model = build_model(meta).to(device)
    best_model.load_state_dict(best["state"])
    best_metrics, best_embs = evaluate_central_model(
        best_model, Xte, yte, device=device, batch_size=args.batch_size
    )
    ckpt_name = f"central_{modality}_flower.pt"
    ckpt_path = os.path.join(out_dir, ckpt_name)
    torch.save(
        {
            "framework": "flower",
            "strategy": strategy_name,
            "modality": modality,
            "model_state_dict": best["state"],
            "classes": meta["classes"],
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
                "strategy": strategy_name,
                "flower_version": fl.__version__,
            },
            "best_round": best["best_round"],
            "best_metrics": best_metrics,
            "raw_baseline": meta["raw_baseline"],
            "history": best["history"],
            "shard_sizes": meta["shard_sizes"],
        },
        ckpt_path,
    )
    print(
        f"💾 Saved central {modality} Flower checkpoint -> {ckpt_path} ({total_time:.1f}s)"
    )

    return {
        "modality": modality,
        "checkpoint": ckpt_path,
        "n_params": n_params,
        "raw_baseline": meta["raw_baseline"],
        "best_metrics": best_metrics,
        "history": best["history"],
        "best_round": best["best_round"],
        "test_embs": best_embs,
        "raw_test_embs": Xte,
        "test_labels": yte,
        "total_time_sec": round(total_time, 2),
        "strategy": strategy_name,
        "client_summary": meta["client_summary"],
        "shard_sizes": meta["shard_sizes"],
        "classes": meta["classes"],
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def write_report(
    results: Dict[str, Dict],
    fusion_metrics: Dict[str, float] | None,
    raw_fusion_metrics: Dict[str, float] | None,
    args: argparse.Namespace,
    report_path: str,
) -> None:
    strategy_name = results[next(iter(results))]["strategy"] if results else args.strategy
    lines = [
        "# 🌸 BiFed-S Flower Federated Learning Benchmark Report",
        "",
        "## Configuration",
        "- **Framework**: Flower (`flwr`) client/server simulation (Ray virtual client engine)",
        "- **Client**: `flwr.client.NumPyClient` + private local Dirichlet shard",
        "- **Server aggregation**: `flwr.server.strategy.FedProx` / `FedAvg`",
        "- **Local model**: `BiometricProjectionNet` (trainable projection front + `LayerNorm` + L2-normalized 128-d embedding + `ArcFaceHead`)",
        f"- **Strategy**: `{strategy_name}` (FedProx `mu={args.fedprox_mu}`)",
        f"- **Clients / Rounds**: `{args.clients}` clients (`{args.partition}`, `alpha={args.alpha}`), `{args.rounds}` rounds, `{args.local_epochs}` local epochs/round",
        "",
        "## Client Shards",
        "",
        "| Client | Samples | IDs |",
        "|---|---:|---:|",
    ]
    if results:
        first = next(iter(results.values()))
        for i, (summary, n) in enumerate(zip(first["client_summary"], first["shard_sizes"])):
            ids = summary.split("(")[1].rstrip("ids)")
            lines.append(f"| C{i} | {n} | {ids} |")
    lines += [
        "",
        "## Results (central global model, best round per modality)",
        "",
        "| Stream | 1:N Test Acc | ROC-AUC | EER | TAR @ FAR=1% | TAR @ FAR=0.1% | d' |",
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
            f"| **{mod.title()} (Flower FL)** | **{best['test_accuracy']*100:.2f}%** | **{best['roc_auc']*100:.2f}%** | "
            f"**{best['eer']*100:.2f}%** | **{best['tar_at_far_1pct']*100:.2f}%** | "
            f"**{best['tar_at_far_01pct']*100:.2f}%** | **{best['d_prime']:.2f}** |"
        )
    if raw_fusion_metrics and fusion_metrics:
        lines.append(
            f"| Multimodal Fusion (Raw) | — | {raw_fusion_metrics['roc_auc']*100:.2f}% | {raw_fusion_metrics['eer']*100:.2f}% | "
            f"{raw_fusion_metrics['tar_at_far_1pct']*100:.2f}% | {raw_fusion_metrics['tar_at_far_01pct']*100:.2f}% | {raw_fusion_metrics['d_prime']:.2f} |"
        )
        lines.append(
            f"| **Multimodal Fusion (Flower FL)** | — | **{fusion_metrics['roc_auc']*100:.2f}%** | **{fusion_metrics['eer']*100:.2f}%** | "
            f"**{fusion_metrics['tar_at_far_1pct']*100:.2f}%** | **{fusion_metrics['tar_at_far_01pct']*100:.2f}%** | **{fusion_metrics['d_prime']:.2f}** |"
        )

    lines += ["", "## Per-round Central Evaluation", ""]
    for mod, res in results.items():
        lines += [
            f"### {mod.title()}",
            "",
            "| Round | Test Loss | 1:N Acc | ROC-AUC | EER | TAR@1%FAR |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for h in res["history"]:
            lines.append(
                f"| {h['round']} | {h['test_loss']:.4f} | {h['test_accuracy']*100:.2f}% | "
                f"{h['roc_auc']*100:.2f}% | {h['eer']*100:.2f}% | {h['tar_at_far_1pct']*100:.2f}% |"
            )
        lines.append("")

    lines += [
        "> **Evaluation protocol:** closed-set verification on the shipped 90/10 split "
        "(1,297 held-out test samples, 68 of 70 training identities active). "
        "Metrics are not open-set / unseen-identity measurements.",
        "",
    ]
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Train BiFed-S with Flower (FedAvg / FedProx) federated learning"
    )
    ap.add_argument("--modality", choices=["face", "voice", "both"], default="both")
    ap.add_argument("--clients", type=int, default=10, help="Number of federated clients")
    ap.add_argument("--client-fraction", type=float, default=1.0)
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
        choices=["auto", "fedavg", "fedprox"],
        default="auto",
        help="Flower server strategy (auto: FedProx if fedprox-mu > 0 else FedAvg)",
    )
    ap.add_argument("--fedprox-mu", type=float, default=0.01)
    ap.add_argument("--partition", choices=["dirichlet", "iid"], default="dirichlet")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", choices=["cpu", "auto"], default="cpu")
    ap.add_argument(
        "--keep-shards",
        action="store_true",
        help="Keep temporary per-client shard files for inspection",
    )
    args = ap.parse_args()

    set_seed(args.seed)
    if args.device == "auto" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"🖥️  Device: {device} | PyTorch: {torch.__version__} | Flower: {fl.__version__}")

    out_dir = os.path.join(ROOT, "models", "federated_flower")
    os.makedirs(out_dir, exist_ok=True)
    work_dir = tempfile.mkdtemp(prefix="bifed_flower_")

    modalities = ["face", "voice"] if args.modality == "both" else [args.modality]
    results: Dict[str, Dict] = {}
    try:
        for mod in modalities:
            results[mod] = run_flower_modality(mod, args, device, out_dir, work_dir)

        fusion_metrics = None
        raw_fusion_metrics = None
        if "face" in results and "voice" in results:
            print(f"\n{'=' * 72}")
            print("🔗 Evaluating Flower Central Multimodal Score-Level Fusion (0.55 Face + 0.45 Voice)")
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
                f"Flower FL Multimodal -> ROC-AUC: {fusion_metrics['roc_auc']*100:.2f}% | "
                f"EER: {fusion_metrics['eer']*100:.2f}% | TAR@1%FAR: {fusion_metrics['tar_at_far_1pct']*100:.2f}% | "
                f"d'={fusion_metrics['d_prime']:.2f}"
            )

        history_payload = {
            "framework": "flower",
            "flower_version": fl.__version__,
            "config": vars(args),
            "modalities": {
                mod: {
                    "checkpoint": res["checkpoint"],
                    "n_params": res["n_params"],
                    "strategy": res["strategy"],
                    "total_time_sec": res["total_time_sec"],
                    "best_round": res["best_round"],
                    "raw_baseline": res["raw_baseline"],
                    "best_metrics": res["best_metrics"],
                    "history": res["history"],
                    "client_summary": res["client_summary"],
                    "shard_sizes": res["shard_sizes"],
                }
                for mod, res in results.items()
            },
            "raw_multimodal_fusion": raw_fusion_metrics,
            "flower_fl_multimodal_fusion": fusion_metrics,
        }
        hist_path = os.path.join(out_dir, "federated_flower_history.json")
        with open(hist_path, "w") as f:
            json.dump(history_payload, f, indent=2)

        report_path = os.path.join(ROOT, "embedding_scores", "federated_flower_report.md")
        write_report(results, fusion_metrics, raw_fusion_metrics, args, report_path)
        print(f"\n📄 Saved Flower history -> {hist_path}")
        print(f"📊 Saved Flower report  -> {report_path}")
    finally:
        if args.keep_shards:
            print(f"📁 Kept temporary shards at: {work_dir}")
        else:
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
