#!/usr/bin/env python3
"""Option A Federated Learning Trainer for BiFed-S (trainable deep client models).

Unlike ``train_federated_central.py`` (Option B, frozen precomputed embeddings +
MLP head), here every client model is a full deep network:

    raw face image / raw voice waveform
        -> trainable embedding front  (CNN / ECAPA-TDNN)
        -> projection MLP + L2-normalize
        -> ArcFace head

Clients train locally on their private raw data shards; only weights are sent to
the central server, which aggregates them with FedAvg (+ optional FedProx) into
a global/central model. Raw data never leaves the client.

Usage (real data):
    ./venv/bin/python scripts/train_federated_option_a.py --modality both \
        --face-backbone facenet --voice-backbone ecapa --clients 5 --rounds 12

Usage (synthetic smoke test, no raw data needed):
    ./venv/bin/python scripts/train_federated_option_a.py --smoke --modality both \
        --clients 2 --rounds 2 --local-epochs 1

Expected raw layout (same as embedding extraction scripts):
    data/FaceDB/<session>/<id>.jpg   e.g. 2P001M101.jpg
    data/VoiceDB/English/<session>/<id>.WAV  e.g. 1P001E100.WAV
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from fl_a_models import ClientModelA, build_client_model  # noqa: E402
from fl_models import evaluate_cosine_verification  # noqa: E402
from fl_raw_data import (  # noqa: E402
    RawFaceDataset,
    RawVoiceDataset,
    SyntheticFaceDataset,
    SyntheticVoiceDataset,
    build_label_map,
    index_face_files,
    index_voice_files,
    partition_indices,
    stratified_split,
)
from train_federated_central import set_seed  # noqa: E402


# ---------------------------------------------------------------------------
# Aggregation / local training / evaluation
# ---------------------------------------------------------------------------
def fedavg_aggregate_safe(
    client_updates: List[Tuple[Dict[str, torch.Tensor], int]],
) -> Dict[str, torch.Tensor]:
    """Size-weighted FedAvg; floating tensors averaged, integer buffers kept from client 0."""
    total = float(sum(n for _, n in client_updates))
    first = client_updates[0][0]
    avg: Dict[str, torch.Tensor] = {}
    for key, ref in first.items():
        if not torch.is_floating_point(ref):
            avg[key] = ref.clone()
            continue
        acc = torch.zeros_like(ref, dtype=torch.float32)
        for state, n in client_updates:
            acc += state[key].float().to(acc.device) * (n / total)
        avg[key] = acc.to(ref.dtype)
    return avg


def train_local_client_a(
    global_model: ClientModelA,
    dataset: Dataset,
    indices: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    fedprox_mu: float,
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], int, float]:
    local_model = copy.deepcopy(global_model).to(device)
    local_model.train()

    trainable = [p for p in local_model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("Model has no trainable parameters (is the whole model frozen?)")
    global_trainable = (
        [p.detach().clone() for p in trainable] if fedprox_mu > 0.0 else None
    )

    subset = Subset(dataset, indices.tolist())
    loader = DataLoader(subset, batch_size=batch_size, shuffle=True, drop_last=False)
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    steps = 0
    for _ in range(epochs):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device).long()
            optimizer.zero_grad()
            logits, _ = local_model(xb, labels=yb)
            loss = criterion(logits, yb)
            if fedprox_mu > 0.0 and global_trainable is not None:
                prox = torch.zeros((), device=device)
                for p, gp in zip(trainable, global_trainable):
                    prox = prox + torch.sum((p - gp) ** 2)
                loss = loss + 0.5 * fedprox_mu * prox
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=5.0)
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1

    cpu_state = {k: v.detach().cpu().clone() for k, v in local_model.state_dict().items()}
    return cpu_state, len(subset), total_loss / max(steps, 1)


@torch.no_grad()
def evaluate_model_a(
    model: ClientModelA,
    dataset: Dataset,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    model.eval().to(device)
    subset = Subset(dataset, indices.tolist())
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False)
    criterion = nn.CrossEntropyLoss()

    all_preds, all_embs, all_labels = [], [], []
    total_loss, total_n = 0.0, 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb_t = yb.to(device).long()
        logits, z = model(xb, labels=None)
        loss = criterion(logits, yb_t)
        total_loss += float(loss.item()) * len(yb)
        total_n += len(yb)
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_embs.append(z.cpu().numpy())
        all_labels.append(yb.numpy())

    preds = np.concatenate(all_preds)
    embs = np.concatenate(all_embs, axis=0)
    labels = np.concatenate(all_labels)
    acc = float((preds == labels).mean())
    verif = evaluate_cosine_verification(embs, labels, seed=42)
    metrics = {
        "test_loss": total_loss / max(total_n, 1),
        "test_accuracy": acc,
        **verif,
    }
    return metrics, embs, labels


# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------
def _cap_per_class(samples: List[Tuple[str, str]], max_per_class: int) -> List[Tuple[str, str]]:
    counts: Dict[str, int] = {}
    out = []
    for s in samples:
        pid = s[1]
        if counts.get(pid, 0) < max_per_class:
            counts[pid] = counts.get(pid, 0) + 1
            out.append(s)
    return out


def build_datasets(
    modality: str,
    args: argparse.Namespace,
) -> Tuple[Dataset, Dataset, np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    """Return (train_ds, test_ds, train_idx, test_idx, num_classes, train_labels, test_labels)."""
    if args.smoke:
        num_classes = args.smoke_classes
        per_class = args.smoke_per_class
        if modality == "face":
            train_ds = SyntheticFaceDataset(num_classes, per_class, seed=11)
            test_ds = SyntheticFaceDataset(num_classes, max(2, per_class // 2), seed=29)
        else:
            train_ds = SyntheticVoiceDataset(num_classes, per_class, seed=13)
            test_ds = SyntheticVoiceDataset(num_classes, max(2, per_class // 2), seed=31)
        tr_labels = np.array([i // per_class for i in range(len(train_ds))])
        te_labels = np.array([i // max(2, per_class // 2) for i in range(len(test_ds))])
        train_indices = np.arange(len(train_ds))
        test_indices = np.arange(len(test_ds))
        return train_ds, test_ds, train_indices, test_indices, num_classes, tr_labels, te_labels

    if modality == "face":
        root = args.data_dir or os.path.join(ROOT, "data", "FaceDB")
        samples = index_face_files(root)
    else:
        root = args.data_dir or os.path.join(ROOT, "data", "VoiceDB", "English")
        if not os.path.isdir(root):
            alt = os.path.join(ROOT, "data", "VoiceDB")
            if os.path.isdir(alt):
                root = alt
        samples = index_voice_files(root)

    if args.max_per_class:
        samples = _cap_per_class(samples, args.max_per_class)

    train_samples, test_samples = stratified_split(samples, test_size=args.test_size, seed=args.seed)
    label_map = build_label_map(train_samples, test_samples)
    num_classes = len(label_map)

    if modality == "face":
        train_ds = RawFaceDataset(train_samples, label_map, augment=True)
        test_ds = RawFaceDataset(test_samples, label_map, augment=False)
    else:
        train_ds = RawVoiceDataset(train_samples, label_map)
        test_ds = RawVoiceDataset(test_samples, label_map)

    tr_labels = np.array([label_map[pid] for _, pid in train_samples])
    te_labels = np.array([label_map[pid] for _, pid in test_samples])
    return (
        train_ds,
        test_ds,
        np.arange(len(train_samples)),
        np.arange(len(test_samples)),
        num_classes,
        tr_labels,
        te_labels,
    )


# ---------------------------------------------------------------------------
# Federated training
# ---------------------------------------------------------------------------
def run_option_a(
    modality: str,
    args: argparse.Namespace,
    device: torch.device,
    out_dir: str,
) -> Optional[Dict]:
    print(f"\n{'=' * 72}")
    print(f"🌐 Option A Federated Training (end-to-end) — Modality: {modality.upper()}")
    print(f"{'=' * 72}")

    try:
        (
            train_ds,
            test_ds,
            train_idx,
            test_idx,
            num_classes,
            tr_labels,
            te_labels,
        ) = build_datasets(modality, args)
    except FileNotFoundError as e:
        print(f"⚠️  Skipping {modality}: {e}")
        print("    Provide raw data or run with --smoke to validate the pipeline.")
        return None

    print(
        f"Dataset: train={len(train_ds)} samples, test={len(test_ds)} samples, "
        f"classes={num_classes} | smoke={args.smoke}"
    )

    backbone = args.face_backbone if modality == "face" else args.voice_backbone
    front_trainable = not args.freeze_front
    print(
        f"Client model: front={backbone} ({'trainable' if front_trainable else 'FROZEN'}), "
        f"projection -> {args.emb_dim}-d embedding -> ArcFace"
    )

    central_model = build_client_model(
        modality=modality,
        num_classes=num_classes,
        face_backbone=args.face_backbone,
        voice_backbone=args.voice_backbone,
        trainable_front=front_trainable,
        pretrained_face=not args.no_pretrained_face,
        pretrained_dir=args.ecapa_dir,
        hidden_dim=args.hidden_dim,
        emb_dim=args.emb_dim,
        dropout=args.dropout,
        arcface_scale=args.arcface_scale,
        arcface_margin=args.arcface_margin,
        device=str(device),
    )
    n_params = sum(p.numel() for p in central_model.parameters())
    n_trainable = sum(p.numel() for p in central_model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params:,} total | {n_trainable:,} trainable")

    client_shards = partition_indices(
        tr_labels,
        num_clients=args.clients,
        strategy=args.partition,
        alpha=args.alpha,
        seed=args.seed,
    )
    summary = [
        f"C{i}:{len(idx)}({len(np.unique(tr_labels[idx]))}ids)"
        for i, idx in enumerate(client_shards)
    ]
    print(f"Clients ({args.clients}, {args.partition}, alpha={args.alpha}): " + ", ".join(summary))

    rng = np.random.default_rng(args.seed)
    history: List[Dict] = []
    best_eer = float("inf")
    best_state = copy.deepcopy(central_model.state_dict())
    best_metrics: Dict[str, float] = {}
    best_embs: Optional[np.ndarray] = None

    t0 = time.time()
    for rnd in range(1, args.rounds + 1):
        rnd_start = time.time()
        m = max(1, int(round(args.client_fraction * args.clients)))
        selected = sorted(rng.choice(args.clients, size=m, replace=False).tolist())

        updates = []
        client_losses = []
        for cid in selected:
            idx = client_shards[cid]
            if len(idx) == 0:
                continue
            state, n_samples, c_loss = train_local_client_a(
                global_model=central_model,
                dataset=train_ds,
                indices=idx,
                epochs=args.local_epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                fedprox_mu=args.fedprox_mu,
                device=device,
            )
            updates.append((state, n_samples))
            client_losses.append(c_loss)

        if not updates:
            raise RuntimeError("No client had training samples in this round.")

        central_model.load_state_dict(fedavg_aggregate_safe(updates))
        eval_metrics, test_embs, _ = evaluate_model_a(
            central_model, test_ds, test_idx, device=device, batch_size=args.batch_size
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
            f"  Round {rnd:02d}/{args.rounds:02d} | TrainLoss={mean_train_loss:.4f} | "
            f"TestAcc={eval_metrics['test_accuracy']*100:.2f}% | "
            f"AUC={eval_metrics['roc_auc']*100:.2f}% | EER={eval_metrics['eer']*100:.2f}% | "
            f"TAR@1%={eval_metrics['tar_at_far_1pct']*100:.2f}% | {elapsed:.1f}s"
        )

        if eval_metrics["eer"] < best_eer:
            best_eer = eval_metrics["eer"]
            best_state = copy.deepcopy(central_model.state_dict())
            best_metrics = dict(eval_metrics)
            best_embs = test_embs

    total_time = time.time() - t0
    ckpt_path = os.path.join(out_dir, f"central_{modality}_option_a.pt")
    torch.save(
        {
            "option": "A",
            "modality": modality,
            "model_state_dict": best_state,
            "config": {
                "num_classes": num_classes,
                "front_backbone": backbone,
                "front_trainable": front_trainable,
                "in_front_dim": central_model.front_dim,
                "hidden_dim": args.hidden_dim,
                "emb_dim": args.emb_dim,
                "dropout": args.dropout,
                "arcface_scale": args.arcface_scale,
                "arcface_margin": args.arcface_margin,
                "clients": args.clients,
                "rounds": args.rounds,
                "local_epochs": args.local_epochs,
                "partition": args.partition,
                "alpha": args.alpha,
                "fedprox_mu": args.fedprox_mu,
                "smoke": args.smoke,
            },
            "best_metrics": best_metrics,
            "history": history,
        },
        ckpt_path,
    )
    print(f"💾 Saved central {modality} Option-A checkpoint -> {ckpt_path} ({total_time:.1f}s)")

    return {
        "modality": modality,
        "checkpoint": ckpt_path,
        "n_params": n_params,
        "n_trainable": n_trainable,
        "best_metrics": best_metrics,
        "history": history,
        "total_time_sec": round(total_time, 2),
        "smoke": args.smoke,
        "front": backbone,
        "front_trainable": front_trainable,
    }


def write_report(results: Dict[str, Dict], args: argparse.Namespace, path: str) -> None:
    lines = [
        "# 🧠 BiFed-S Option A — End-to-End Federated Learning Report",
        "",
        "## Architecture",
        "- **Client/global model**: `ClientModelA` = trainable embedding front (raw input → features) + projection MLP + L2-normalized embedding + `ArcFaceHead`.",
        "- **Raw inputs**: face = 160×160 RGB images; voice = 16 kHz mono waveforms (3 s).",
        "- **Aggregation**: size-weighted `FedAvg` with `FedProx` proximal term.",
        f"- **Clients / Rounds**: `{args.clients}` clients (`{args.partition}`, alpha={args.alpha}), `{args.rounds}` rounds, `{args.local_epochs}` local epochs/round.",
        f"- **Front**: trainable = `{not args.freeze_front}`.",
        f"- **Mode**: {'synthetic smoke run' if args.smoke else 'real raw data'}.",
        "",
        "## Results (best round per modality)",
        "",
        "| Modality | Front | Params (trainable) | 1:N Acc | ROC-AUC | EER | TAR@FAR=1% | TAR@FAR=0.1% | d' |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mod, res in results.items():
        b = res["best_metrics"]
        lines.append(
            f"| {mod.title()} | {res['front']} ({'trainable' if res['front_trainable'] else 'frozen'}) | "
            f"{res['n_trainable']:,} | {b['test_accuracy']*100:.2f}% | {b['roc_auc']*100:.2f}% | "
            f"{b['eer']*100:.2f}% | {b['tar_at_far_1pct']*100:.2f}% | "
            f"{b['tar_at_far_01pct']*100:.2f}% | {b['d_prime']:.2f} |"
        )
    lines += [
        "",
        "## Training history",
        "",
    ]
    for mod, res in results.items():
        lines.append(f"### {mod.title()} — per-round metrics")
        lines.append("")
        lines.append("| Round | Train Loss | Test Acc | ROC-AUC | EER | TAR@1%FAR | Round (s) |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|")
        for h in res["history"]:
            lines.append(
                f"| {h['round']} | {h['train_loss']:.4f} | {h['test_accuracy']*100:.2f}% | "
                f"{h['roc_auc']*100:.2f}% | {h['eer']*100:.2f}% | "
                f"{h['tar_at_far_1pct']*100:.2f}% | {h['round_sec']} |"
            )
        lines.append("")
    if args.smoke:
        lines += [
            "> ⚠️ Smoke run uses synthetic class-patterned data only to validate the federated pipeline; numbers are not meaningful biometric results.",
            "",
        ]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Option A end-to-end federated training for BiFed-S")
    ap.add_argument("--modality", choices=["face", "voice", "both"], default="both")
    ap.add_argument("--smoke", action="store_true", help="Use synthetic raw data (pipeline validation)")
    ap.add_argument("--data-dir", default=None, help="Override raw data directory for the selected modality")
    ap.add_argument("--clients", type=int, default=5)
    ap.add_argument("--client-fraction", type=float, default=1.0)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--local-epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--hidden-dim", type=int, default=256)
    ap.add_argument("--emb-dim", type=int, default=128)
    ap.add_argument("--arcface-scale", type=float, default=30.0)
    ap.add_argument("--arcface-margin", type=float, default=0.20)
    ap.add_argument("--fedprox-mu", type=float, default=0.01)
    ap.add_argument("--partition", choices=["dirichlet", "iid"], default="dirichlet")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--test-size", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--face-backbone", choices=["smallcnn", "facenet"], default="smallcnn")
    ap.add_argument("--voice-backbone", choices=["smallcnn", "ecapa"], default="smallcnn")
    ap.add_argument("--freeze-front", action="store_true", help="Freeze embedding front (train head only)")
    ap.add_argument("--no-pretrained-face", action="store_true")
    ap.add_argument("--ecapa-dir", default=None)
    ap.add_argument("--max-per-class", type=int, default=None)
    ap.add_argument("--smoke-classes", type=int, default=6)
    ap.add_argument("--smoke-per-class", type=int, default=6)
    ap.add_argument("--device", choices=["cpu", "auto"], default="cpu")
    args = ap.parse_args()

    set_seed(args.seed)
    if args.device == "auto" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"🖥️  Device: {device} | PyTorch: {torch.__version__}")

    out_dir = os.path.join(ROOT, "models", "federated_option_a")
    os.makedirs(out_dir, exist_ok=True)

    modalities = ["face", "voice"] if args.modality == "both" else [args.modality]
    results: Dict[str, Dict] = {}
    for mod in modalities:
        res = run_option_a(mod, args, device, out_dir)
        if res is not None:
            results[mod] = res

    if not results:
        print("\n❌ No modality trained. Provide raw data under data/FaceDB and data/VoiceDB (or use --smoke).")
        return

    hist_path = os.path.join(out_dir, "option_a_training_history.json")
    payload = {
        "config": vars(args),
        "modalities": {
            mod: {
                "checkpoint": res["checkpoint"],
                "n_params": res["n_params"],
                "n_trainable": res["n_trainable"],
                "front": res["front"],
                "front_trainable": res["front_trainable"],
                "total_time_sec": res["total_time_sec"],
                "best_metrics": res["best_metrics"],
                "history": res["history"],
            }
            for mod, res in results.items()
        },
    }
    with open(hist_path, "w") as f:
        json.dump(payload, f, indent=2)
    report_path = os.path.join(ROOT, "embedding_scores", "federated_option_a_report.md")
    write_report(results, args, report_path)
    print(f"\n📄 Saved history -> {hist_path}")
    print(f"📊 Saved report  -> {report_path}")


if __name__ == "__main__":
    main()
