#!/usr/bin/env python3
"""Phase 3 & 4 Evaluation Suite for BiFed-S:
  - Formal (epsilon, delta)-DP accounting (RDP) & epsilon-vs-EER sweep
  - Membership Inference Attack (MIA) & Iterative Embedding Inversion Attack
  - Multi-attack (sign_flip, label_flip, gaussian_poison, targeted_backdoor),
    multi-fraction (10%, 20%, 30%), multi-seed (42, 123, 2024) Byzantine suite
    across 1 undefended baseline (fedprox) + 7 defenses, with Honest Client FRR.

Outputs:
  embedding_scores/privacy_and_byzantine_full.json
  embedding_scores/privacy_and_byzantine_full.md
  embedding_scores/privacy_epsilon_vs_eer.png
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import auc, roc_curve
from torch.utils.data import DataLoader, TensorDataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from byzantine_aggregation import (  # noqa: E402
    aggregate_centered_clipping,
    aggregate_fltrust,
    aggregate_krum,
    aggregate_norm_clip,
    aggregate_rfa,
    aggregate_trimmed_mean,
    flatten_ndarrays,
    unflatten_like,
)
from dp_accountant import compute_fl_epsilon  # noqa: E402
from train_federated_flower_clean import (  # noqa: E402
    MODALITY_CFG,
    apply_ldp_to_encoder_delta,
    build_model,
    calibrate_and_fuse,
    eval_embeddings,
    load_clean_split,
    partition_identity_disjoint,
    set_seed,
    state_to_cpu_dict,
    train_local_with_weights,
)

OUT_JSON = os.path.join(ROOT, "embedding_scores", "privacy_and_byzantine_full.json")
OUT_MD = os.path.join(ROOT, "embedding_scores", "privacy_and_byzantine_full.md")
OUT_PNG = os.path.join(ROOT, "embedding_scores", "privacy_epsilon_vs_eer.png")


def _state_to_list(state: Dict[str, torch.Tensor], keys: List[str]) -> List[np.ndarray]:
    return [state[k].detach().cpu().numpy().astype(np.float32, copy=False) for k in keys]


def _list_to_state(
    arrs: List[np.ndarray], keys: List[str], ref_state: Dict[str, torch.Tensor]
) -> Dict[str, torch.Tensor]:
    out = {k: v.clone() for k, v in ref_state.items()}
    for k, arr in zip(keys, arrs):
        out[k] = torch.from_numpy(np.asarray(arr)).to(dtype=ref_state[k].dtype)
    return out


# ---------------------------------------------------------------------------
# Phase 3A: Decoupled Head + LDP FL with formal (epsilon, delta) tracking
# ---------------------------------------------------------------------------
def run_decoupled_ldp_fl(
    modality: str,
    seed: int,
    ldp_clip: float,
    ldp_sigma: float,
    clients: int = 10,
    rounds: int = 15,
    local_epochs: int = 2,
    fedprox_mu: float = 0.01,
) -> Dict[str, Any]:
    set_seed(seed)
    device = torch.device("cpu")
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
        "dropout": 0.2,
        "arcface_scale": 30.0,
        "arcface_margin": 0.20,
    }
    shards = partition_identity_disjoint(ytr, clients)
    init_model = build_model(meta).to(device)
    enc_keys = [k for k in init_model.state_dict() if k.startswith("encoder.")]
    global_enc = {k: v.cpu().clone() for k, v in init_model.state_dict().items() if k in enc_keys}
    client_heads = [
        {k: v.cpu().clone() for k, v in init_model.state_dict().items() if k.startswith("head.")}
        for _ in range(clients)
    ]

    best_key = None
    best_enc = copy.deepcopy(global_enc)
    total_tr = sum(len(s) for s in shards)

    for _rnd in range(1, rounds + 1):
        enc_updates = []
        for cid, idx in enumerate(shards):
            start_state = {**global_enc, **client_heads[cid]}
            loc_state, _ = train_local_with_weights(
                start_state, Xtr[idx], ytr[idx], meta,
                epochs=local_epochs, batch_size=128, lr=1e-3, weight_decay=1e-4,
                fedprox_mu=fedprox_mu, device=device,
            )
            client_heads[cid] = {k: loc_state[k].clone() for k in loc_state if k.startswith("head.")}
            if ldp_clip > 0.0 or ldp_sigma > 0.0:
                loc_state = apply_ldp_to_encoder_delta(loc_state, start_state, ldp_clip, ldp_sigma)
            enc_updates.append(({k: loc_state[k] for k in enc_keys}, len(idx)))

        new_enc = {}
        for k in enc_keys:
            acc = torch.zeros_like(global_enc[k], dtype=torch.float32)
            for st, n in enc_updates:
                acc += st[k].float() * (n / total_tr)
            new_enc[k] = acc.to(global_enc[k].dtype)
        global_enc = new_enc

        eval_model = build_model(meta).to(device)
        full_st = {**eval_model.state_dict(), **global_enc}
        eval_model.load_state_dict(full_st)
        eval_model.eval()
        with torch.no_grad():
            _, zv = eval_model(torch.from_numpy(Xval).to(device), labels=None)
        vm = eval_embeddings(zv.cpu().numpy(), yval, seed=seed)
        key = (-vm["eer"], vm["roc_auc"])
        if best_key is None or key > best_key:
            best_key = key
            best_enc = copy.deepcopy(global_enc)

    final_model = build_model(meta).to(device)
    final_model.load_state_dict({**final_model.state_dict(), **best_enc})
    final_model.eval()
    with torch.no_grad():
        _, zv = final_model(torch.from_numpy(Xval).to(device), labels=None)
        _, zt = final_model(torch.from_numpy(Xte).to(device), labels=None)
    zv_np, zt_np = zv.cpu().numpy(), zt.cpu().numpy()
    vm, vs = eval_embeddings(zv_np, yval, seed=seed, return_scores=True)
    tm, ts = eval_embeddings(zt_np, yte, seed=seed, return_scores=True)
    return {
        "val_metrics": vm, "test_metrics": tm,
        "val_scores": vs, "test_scores": ts,
        "model_state": final_model.state_dict(),
        "meta": meta,
        "Xtr": Xtr, "ytr": ytr, "Xte": Xte, "yte": yte, "shards": shards,
    }


def run_privacy_sweep_and_attacks() -> Dict[str, Any]:
    sigmas = [0.0, 0.05, 0.2, 0.5, 1.0, 2.0, 3.0]
    sweep_rows = []
    saved_models: Dict[float, Dict[str, Any]] = {}

    print("\n=== Phase 3A: DP (epsilon, delta) vs Utility Sweep (Seed 42, clip=1.0, delta=1e-5) ===")
    for sigma in sigmas:
        dp = compute_fl_epsilon(sigma=sigma, steps=15, sample_rate=1.0, delta=1e-5)
        f_res = run_decoupled_ldp_fl("face", seed=42, ldp_clip=1.0 if sigma > 0 else 0.0, ldp_sigma=sigma)
        v_res = run_decoupled_ldp_fl("voice", seed=42, ldp_clip=1.0 if sigma > 0 else 0.0, ldp_sigma=sigma)
        fusion = calibrate_and_fuse(f_res["val_scores"], v_res["val_scores"], f_res["test_scores"], v_res["test_scores"])
        row = {
            "sigma": sigma,
            "epsilon": None if np.isinf(dp["epsilon"]) else round(dp["epsilon"], 2),
            "delta": 1e-5,
            "face_eer": f_res["test_metrics"]["eer"],
            "voice_eer": v_res["test_metrics"]["eer"],
            "fusion_auc": fusion["test_metrics"]["roc_auc"],
            "fusion_eer": fusion["test_metrics"]["eer"],
        }
        sweep_rows.append(row)
        if sigma in (0.0, 0.05, 1.0, 2.0):
            saved_models[sigma] = {"face": f_res, "voice": v_res}
        eps_s = "inf" if row["epsilon"] is None else f"{row['epsilon']:.2f}"
        print(
            f"  sigma={sigma:4.2f} | eps={eps_s:>8s} | "
            f"Face EER={row['face_eer']*100:.2f}% | Voice EER={row['voice_eer']*100:.2f}% | "
            f"Fusion EER={row['fusion_eer']*100:.2f}% (AUC={row['fusion_auc']*100:.2f}%)"
        )

    # Save epsilon vs EER plot
    finite_rows = [r for r in sweep_rows if r["epsilon"] is not None]
    plt.figure(figsize=(7.5, 4.5))
    eps_vals = [r["epsilon"] for r in finite_rows]
    plt.plot(eps_vals, [r["face_eer"] * 100 for r in finite_rows], "o-", label="Face (Decoupled + LDP)")
    plt.plot(eps_vals, [r["voice_eer"] * 100 for r in finite_rows], "s-", label="Voice (Decoupled + LDP)")
    plt.plot(eps_vals, [r["fusion_eer"] * 100 for r in finite_rows], "D-", linewidth=2, label="Multimodal Fusion")
    plt.xscale("log")
    plt.gca().invert_xaxis()
    plt.xlabel("Privacy Budget ε (log scale, δ = 1e-5; smaller = stronger privacy)")
    plt.ylabel("Open-Set Test EER (%)")
    plt.title("BiFed-S Privacy-Utility Tradeoff: (ε, δ)-DP vs. Verification EER")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=150)
    plt.close()

    # Phase 3B: Membership Inference Attack (MIA) & Gradient-Based Embedding Inversion
    print("\n=== Phase 3B: Membership Inference & Embedding Inversion Attacks ===")
    mia_results: Dict[str, Any] = {}
    inv_results: Dict[str, Any] = {}
    device = torch.device("cpu")

    for mod in ("face", "voice"):
        # 1) Shared-head FL baseline for MIA comparison
        Xtr, ytr_raw = load_clean_split(mod, "train")
        Xte, _ = load_clean_split(mod, "test")
        classes = np.unique(ytr_raw)
        cls_map = {int(c): i for i, c in enumerate(classes)}
        ytr = np.array([cls_map[int(v)] for v in ytr_raw], dtype=np.int64)
        meta = saved_models[0.0][mod]["meta"]
        shards = partition_identity_disjoint(ytr, 10)
        init_st = state_to_cpu_dict(build_model(meta))
        # Train 5 rounds shared-head FL
        g_st = copy.deepcopy(init_st)
        for _ in range(5):
            ups = []
            for idx in shards:
                st, _ = train_local_with_weights(g_st, Xtr[idx], ytr[idx], meta, 2, 128, 1e-3, 1e-4, 0.01, device)
                ups.append((st, len(idx)))
            tot = sum(n for _, n in ups)
            g_st = {k: sum(st[k].float() * (n / tot) for st, n in ups).to(g_st[k].dtype) for k in g_st}
        shared_m = build_model(meta)
        shared_m.load_state_dict(g_st)
        shared_m.eval()

        def _mia_eval(scores_mem: np.ndarray, scores_non: np.ndarray) -> Dict[str, float]:
            y_m = np.concatenate([np.ones_like(scores_mem), np.zeros_like(scores_non)])
            s_m = np.concatenate([scores_mem, scores_non])
            fpr, tpr, _ = roc_curve(y_m, s_m)
            return {"mia_auc": float(auc(fpr, tpr)), "mia_advantage": float(np.max(tpr - fpr))}

        with torch.no_grad():
            log_mem, _ = shared_m(torch.from_numpy(Xtr[:len(Xte)]).float(), labels=None)
            log_non, _ = shared_m(torch.from_numpy(Xte).float(), labels=None)
            prob_mem = F.softmax(log_mem, dim=1).max(dim=1).values.numpy()
            prob_non = F.softmax(log_non, dim=1).max(dim=1).values.numpy()
        shared_mia = _mia_eval(prob_mem, prob_non)

        # Representation-level MIA on Decoupled Encoder across sigmas (pre-L2 norm / sensitivity)
        dec_mia = {}
        rng = np.random.default_rng(42)
        noise_probe = rng.normal(0.0, 0.05, size=Xte.shape).astype(np.float32)
        for sig in (0.0, 0.05, 1.0, 2.0):
            m = build_model(meta)
            m.load_state_dict(saved_models[sig][mod]["model_state"])
            m.eval()
            with torch.no_grad():
                # Pre-L2 norm magnitude of encoder(x): larger norm -> higher representation confidence
                zm = m.encoder(F.normalize(torch.from_numpy(Xtr[:len(Xte)]).float(), p=2, dim=-1))
                zn = m.encoder(F.normalize(torch.from_numpy(Xte).float(), p=2, dim=-1))
                # Perturbation stability: -||enc(x+eps) - enc(x)||_2 (members are smoother locally)
                zm_p = m.encode(torch.from_numpy(Xtr[:len(Xte)] + noise_probe).float())
                zn_p = m.encode(torch.from_numpy(Xte + noise_probe).float())
                zm_c = m.encode(torch.from_numpy(Xtr[:len(Xte)]).float())
                zn_c = m.encode(torch.from_numpy(Xte).float())
                stab_mem = -torch.norm(zm_p - zm_c, dim=1).numpy()
                stab_non = -torch.norm(zn_p - zn_c, dim=1).numpy()
                norm_mem = torch.norm(zm, dim=1).numpy()
                norm_non = torch.norm(zn, dim=1).numpy()
            res_stab = _mia_eval(stab_mem, stab_non)
            res_norm = _mia_eval(norm_mem, norm_non)
            dec_mia[str(sig)] = {
                "norm_mia_auc": res_norm["mia_auc"],
                "stability_mia_auc": res_stab["mia_auc"],
                "best_mia_auc": max(res_norm["mia_auc"], res_stab["mia_auc"]),
                "best_mia_advantage": max(res_norm["mia_advantage"], res_stab["mia_advantage"]),
            }
        mia_results[mod] = {"shared_head_conf_mia": shared_mia, "decoupled_encoder_mia": dec_mia}

        # 2) Iterative Embedding Inversion Attack against shared encoder update Δw_enc
        c0_idx = shards[0]
        Xc, yc = Xtr[c0_idx], ytr[c0_idx]
        target_cls = np.unique(yc)[0]
        x_true = Xc[yc == target_cls].mean(axis=0)
        x_true /= max(float(np.linalg.norm(x_true)), 1e-12)

        loc_st, _ = train_local_with_weights(init_st, Xc, yc, meta, 2, 128, 1e-3, 1e-4, 0.01, device)

        def _invert_from_delta(state_sent: Dict[str, torch.Tensor]) -> float:
            # Match observed ΔW_0 = W_sent - W_init by optimizing dummy normalized input x_hat
            # via gradient alignment on the linear layer outer-product update.
            dW = (state_sent["encoder.0.weight"] - init_st["encoder.0.weight"]).detach()
            target_dir = F.normalize(dW.mean(dim=0, keepdim=False), p=2, dim=0)
            x_hat = torch.randn(meta["in_dim"], requires_grad=True)
            opt = torch.optim.Adam([x_hat], lr=0.05)
            # Also match row-wise energy ||dW @ x_hat||^2 (principal alignment objective)
            for _ in range(150):
                opt.zero_grad()
                xn = F.normalize(x_hat, p=2, dim=0)
                proj = torch.mv(dW, xn)
                loss = -torch.sum(proj ** 2) - 0.1 * torch.dot(xn, target_dir)
                loss.backward()
                opt.step()
            with torch.no_grad():
                rec = F.normalize(x_hat, p=2, dim=0).numpy()
                return float(abs(np.dot(rec, x_true)))

        inv_mod = {"unprotected_sigma_0": _invert_from_delta(loc_st)}
        for sig in (0.05, 1.0, 2.0):
            noisy_st = apply_ldp_to_encoder_delta(loc_st, init_st, clip_norm=1.0, noise_sigma=sig)
            inv_mod[f"ldp_sigma_{sig}"] = _invert_from_delta(noisy_st)
        inv_results[mod] = inv_mod
        print(
            f"  [{mod:5s}] Shared-Head MIA AUC={shared_mia['mia_auc']:.3f} | "
            f"Decoupled(sig=1.0) MIA AUC={dec_mia['1.0']['best_mia_auc']:.3f} | "
            f"Inversion Cos: sig=0 -> {inv_mod['unprotected_sigma_0']:.3f}, "
            f"sig=1.0 -> {inv_mod['ldp_sigma_1.0']:.3f}, sig=2.0 -> {inv_mod['ldp_sigma_2.0']:.3f}"
        )

    return {"dp_sweep": sweep_rows, "mia": mia_results, "embedding_inversion": inv_results}


# ---------------------------------------------------------------------------
# Phase 4: Multi-Attack, Multi-Fraction, Multi-Seed Byzantine Suite
# ---------------------------------------------------------------------------
def _apply_attack(
    loc_state: Dict[str, torch.Tensor],
    global_state: Dict[str, torch.Tensor],
    attack_type: str,
    attack_scale: float,
    rng_t: torch.Generator,
) -> Dict[str, torch.Tensor]:
    out = {k: v.clone() for k, v in loc_state.items()}
    if attack_type == "sign_flip":
        for k in out:
            out[k] = global_state[k] - attack_scale * (out[k] - global_state[k])
    elif attack_type == "gaussian_poison":
        for k in out:
            noise = torch.randn(out[k].shape, generator=rng_t, dtype=out[k].dtype) * attack_scale
            out[k] = global_state[k] + noise
    elif attack_type == "label_flip":
        for k in out:
            out[k] = global_state[k] + attack_scale * (out[k] - global_state[k])
    elif attack_type == "targeted_backdoor":
        for k in out:
            out[k] = global_state[k] + attack_scale * (out[k] - global_state[k])
    return out


def _train_targeted_backdoor(
    global_state: Dict[str, torch.Tensor],
    X_c: np.ndarray,
    meta: Dict[str, Any],
    epochs: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Malicious client collapses all embeddings toward a fixed adversarial target vector."""
    model = build_model(meta).to(device)
    model.load_state_dict(global_state, strict=True)
    model.train()
    rng_b = np.random.default_rng(999)
    z_target = rng_b.standard_normal(meta["emb_dim"]).astype(np.float32)
    z_target /= np.linalg.norm(z_target)
    zt = torch.from_numpy(z_target).to(device)

    ds = TensorDataset(torch.from_numpy(X_c).float())
    loader = DataLoader(ds, batch_size=128, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(epochs):
        for (xb,) in loader:
            xb = xb.to(device)
            opt.zero_grad()
            z = model.encode(xb)
            loss = 1.0 - F.cosine_similarity(z, zt.unsqueeze(0).expand_as(z)).mean()
            loss.backward()
            opt.step()
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def run_one_byzantine_fl(
    modality: str,
    strategy_name: str,
    attack_type: str,
    n_mal: int,
    seed: int,
    rounds: int = 12,
    clients: int = 10,
) -> Dict[str, Any]:
    set_seed(seed)
    device = torch.device("cpu")
    cfg = MODALITY_CFG[modality]
    Xtr, ytr_raw = load_clean_split(modality, "train")
    Xval, yval = load_clean_split(modality, "val")
    Xte, yte = load_clean_split(modality, "test")

    classes = np.unique(ytr_raw)
    cls_map = {int(c): i for i, c in enumerate(classes)}
    ytr = np.array([cls_map[int(v)] for v in ytr_raw], dtype=np.int64)
    meta = {
        "in_dim": int(Xtr.shape[1]), "hidden_dim": cfg["hidden_dim"],
        "emb_dim": cfg["emb_dim"], "num_classes": len(classes),
        "dropout": 0.2, "arcface_scale": 30.0, "arcface_margin": 0.20,
    }

    # For FLTrust, carve 8% clean root set from train ONLY (disjoint from clients & val/test)
    X_root, y_root = None, None
    if strategy_name == "fltrust":
        rng_r = np.random.default_rng(seed)
        r_idx, keep = [], np.ones(len(ytr), dtype=bool)
        for c in np.unique(ytr):
            ci = np.where(ytr == c)[0]
            if len(ci) >= 3:
                nt = min(max(1, int(round(len(ci) * 0.08))), len(ci) - 1)
                ch = rng_r.choice(ci, size=nt, replace=False)
                r_idx.extend(ch.tolist())
                keep[ch] = False
        X_root, y_root = Xtr[r_idx], ytr[r_idx]
        Xtr, ytr = Xtr[keep], ytr[keep]

    shards = partition_identity_disjoint(ytr, clients)
    attack_cids = set(range(n_mal))
    model = build_model(meta).to(device)
    param_keys = list(model.state_dict().keys())
    global_state = state_to_cpu_dict(model)
    cc_mom = None
    best_key, best_state = None, copy.deepcopy(global_state)

    mal_rejected_cnt, mal_total_cnt = 0, 0
    hon_rejected_cnt, hon_total_cnt = 0, 0

    rng_t = torch.Generator().manual_seed(seed + 100)
    atk_scale = 5.0 if attack_type == "sign_flip" else (1.5 if attack_type == "gaussian_poison" else 3.0)

    for _rnd in range(1, rounds + 1):
        client_arrays, counts, is_mal_list = [], [], []
        for cid, idx in enumerate(shards):
            is_mal = cid in attack_cids
            is_mal_list.append(is_mal)
            if is_mal and attack_type == "targeted_backdoor":
                loc_st = _train_targeted_backdoor(global_state, Xtr[idx], meta, epochs=2, device=device)
            else:
                y_in = (ytr[idx] + 1) % len(classes) if (is_mal and attack_type == "label_flip") else ytr[idx]
                loc_st, _ = train_local_with_weights(
                    global_state, Xtr[idx], y_in, meta,
                    epochs=2, batch_size=128, lr=1e-3, weight_decay=1e-4, fedprox_mu=0.01, device=device,
                )
            if is_mal:
                loc_st = _apply_attack(loc_st, global_state, attack_type, atk_scale, rng_t)
            client_arrays.append(_state_to_list(loc_st, param_keys))
            counts.append(len(idx))

        g_arrs = _state_to_list(global_state, param_keys)
        if strategy_name == "fedprox":
            g_vec = flatten_ndarrays(g_arrs)
            tot = sum(counts)
            agg_arrs = unflatten_like(
                sum(flatten_ndarrays(ca) * (n / tot) for ca, n in zip(client_arrays, counts)), g_arrs
            )
            sel = list(range(clients))
        elif strategy_name == "norm_clip":
            agg_arrs, st = aggregate_norm_clip(client_arrays, g_arrs, counts, clip_norm=0.0)
            sel = st["selected_indices"]
        elif strategy_name == "centered_clipping":
            agg_arrs, cc_mom, st = aggregate_centered_clipping(
                client_arrays, g_arrs, counts, prev_momentum=cc_mom, clip_norm=0.0, cc_iters=3
            )
            sel = st["selected_indices"]
        elif strategy_name == "rfa":
            agg_arrs, st = aggregate_rfa(client_arrays, g_arrs, counts, weiszfeld_iters=5)
            sel = st["selected_indices"]
        elif strategy_name == "trimmed_mean":
            agg_arrs, st = aggregate_trimmed_mean(client_arrays, g_arrs, trim_beta=max(n_mal, 2))
            sel = st["selected_indices"]
        elif strategy_name == "krum":
            agg_arrs, st = aggregate_krum(client_arrays, g_arrs, counts, f=n_mal, multi_m=1)
            sel = st["selected_indices"]
        elif strategy_name == "multi_krum":
            m_keep = max(1, clients - max(n_mal, 2) - 2)
            agg_arrs, st = aggregate_krum(client_arrays, g_arrs, counts, f=n_mal, multi_m=m_keep)
            sel = st["selected_indices"]
        elif strategy_name == "fltrust":
            assert X_root is not None and y_root is not None
            r_st, _ = train_local_with_weights(
                global_state, X_root, y_root, meta,
                epochs=1, batch_size=128, lr=1e-3, weight_decay=1e-4, fedprox_mu=0.01, device=device,
            )
            agg_arrs, st = aggregate_fltrust(client_arrays, g_arrs, _state_to_list(r_st, param_keys))
            sel = st["selected_indices"]
        else:
            raise ValueError(strategy_name)

        if strategy_name in ("krum", "multi_krum", "fltrust"):
            sel_set = set(sel)
            for i, is_m in enumerate(is_mal_list):
                if is_m:
                    mal_total_cnt += 1
                    if i not in sel_set:
                        mal_rejected_cnt += 1
                else:
                    hon_total_cnt += 1
                    if i not in sel_set:
                        hon_rejected_cnt += 1

        global_state = _list_to_state(agg_arrs, param_keys, global_state)
        model.load_state_dict(global_state)
        model.eval()
        with torch.no_grad():
            _, zv = model(torch.from_numpy(Xval).to(device), labels=None)
        vm = eval_embeddings(zv.cpu().numpy(), yval, seed=seed)
        key = (-vm["eer"], vm["roc_auc"])
        if best_key is None or key > best_key:
            best_key = key
            best_state = copy.deepcopy(global_state)

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        _, zv = model(torch.from_numpy(Xval).to(device), labels=None)
        _, zt = model(torch.from_numpy(Xte).to(device), labels=None)
    vm, vs = eval_embeddings(zv.cpu().numpy(), yval, seed=seed, return_scores=True)
    tm, ts = eval_embeddings(zt.cpu().numpy(), yte, seed=seed, return_scores=True)
    return {
        "val_metrics": vm, "test_metrics": tm,
        "val_scores": vs, "test_scores": ts,
        "mal_rejection_rate": (mal_rejected_cnt / mal_total_cnt) if mal_total_cnt > 0 else None,
        "honest_frr": (hon_rejected_cnt / hon_total_cnt) if hon_total_cnt > 0 else None,
    }


def run_byzantine_matrix(seeds: List[int]) -> Dict[str, Any]:
    strategies = [
        "fedprox", "norm_clip", "centered_clipping", "rfa",
        "trimmed_mean", "krum", "multi_krum", "fltrust",
    ]
    attacks_at_20pct = ["sign_flip", "label_flip", "gaussian_poison", "targeted_backdoor"]
    fractions_sweep = [1, 2, 3]  # 10%, 20%, 30% on sign_flip

    print("\n=== Phase 4A: 4 Attacks x 8 Strategies x 3 Seeds (20% = 2/10 malicious) ===")
    attack_results: Dict[str, Any] = {}
    for atk in attacks_at_20pct:
        attack_results[atk] = {}
        for strat in strategies:
            f_eers, v_eers, fuse_aucs, fuse_eers, mal_rejs, hon_frrs = [], [], [], [], [], []
            for seed in seeds:
                rf = run_one_byzantine_fl("face", strat, atk, n_mal=2, seed=seed)
                rv = run_one_byzantine_fl("voice", strat, atk, n_mal=2, seed=seed)
                fuse = calibrate_and_fuse(rf["val_scores"], rv["val_scores"], rf["test_scores"], rv["test_scores"])
                f_eers.append(rf["test_metrics"]["eer"])
                v_eers.append(rv["test_metrics"]["eer"])
                fuse_aucs.append(fuse["test_metrics"]["roc_auc"])
                fuse_eers.append(fuse["test_metrics"]["eer"])
                if rf["mal_rejection_rate"] is not None:
                    mal_rejs.append(0.5 * (rf["mal_rejection_rate"] + rv["mal_rejection_rate"]))
                if rf["honest_frr"] is not None:
                    hon_frrs.append(0.5 * (rf["honest_frr"] + rv["honest_frr"]))
            entry = {
                "face_eer": {"mean": float(np.mean(f_eers)), "std": float(np.std(f_eers, ddof=1))},
                "voice_eer": {"mean": float(np.mean(v_eers)), "std": float(np.std(v_eers, ddof=1))},
                "fusion_auc": {"mean": float(np.mean(fuse_aucs)), "std": float(np.std(fuse_aucs, ddof=1))},
                "fusion_eer": {"mean": float(np.mean(fuse_eers)), "std": float(np.std(fuse_eers, ddof=1))},
                "mal_rejection": float(np.mean(mal_rejs)) if mal_rejs else None,
                "honest_frr": float(np.mean(hon_frrs)) if hon_frrs else None,
            }
            attack_results[atk][strat] = entry
            rej_s = f" | MalRej={entry['mal_rejection']*100:.1f}% HonFRR={entry['honest_frr']*100:.1f}%" if entry["mal_rejection"] is not None else ""
            print(
                f"  [{atk:17s} | {strat:17s}] Fusion AUC={entry['fusion_auc']['mean']*100:.2f}%±{entry['fusion_auc']['std']*100:.2f}% "
                f"EER={entry['fusion_eer']['mean']*100:.2f}%±{entry['fusion_eer']['std']*100:.2f}%{rej_s}"
            )

    print("\n=== Phase 4B: Attacker Fraction Sweep (10%, 20%, 30% on sign_flip x 3 Seeds) ===")
    fraction_results: Dict[str, Any] = {}
    for n_mal in fractions_sweep:
        pct_key = f"{n_mal * 10}pct"
        if n_mal == 2:
            fraction_results[pct_key] = {
                strat: {
                    k: attack_results["sign_flip"][strat][k]
                    for k in ("fusion_auc", "fusion_eer", "mal_rejection", "honest_frr")
                }
                for strat in strategies
            }
            for strat in strategies:
                print(
                    f"  [sign_flip {pct_key:4s} | {strat:17s}] (reused from 4A) Fusion EER="
                    f"{fraction_results[pct_key][strat]['fusion_eer']['mean']*100:.2f}%±"
                    f"{fraction_results[pct_key][strat]['fusion_eer']['std']*100:.2f}%"
                )
            continue
        fraction_results[pct_key] = {}
        for strat in strategies:
            fuse_eers, fuse_aucs, mal_rejs, hon_frrs = [], [], [], []
            for seed in seeds:
                rf = run_one_byzantine_fl("face", strat, "sign_flip", n_mal=n_mal, seed=seed)
                rv = run_one_byzantine_fl("voice", strat, "sign_flip", n_mal=n_mal, seed=seed)
                fuse = calibrate_and_fuse(rf["val_scores"], rv["val_scores"], rf["test_scores"], rv["test_scores"])
                fuse_aucs.append(fuse["test_metrics"]["roc_auc"])
                fuse_eers.append(fuse["test_metrics"]["eer"])
                if rf["mal_rejection_rate"] is not None:
                    mal_rejs.append(0.5 * (rf["mal_rejection_rate"] + rv["mal_rejection_rate"]))
                if rf["honest_frr"] is not None:
                    hon_frrs.append(0.5 * (rf["honest_frr"] + rv["honest_frr"]))
            fraction_results[pct_key][strat] = {
                "fusion_auc": {"mean": float(np.mean(fuse_aucs)), "std": float(np.std(fuse_aucs, ddof=1))},
                "fusion_eer": {"mean": float(np.mean(fuse_eers)), "std": float(np.std(fuse_eers, ddof=1))},
                "mal_rejection": float(np.mean(mal_rejs)) if mal_rejs else None,
                "honest_frr": float(np.mean(hon_frrs)) if hon_frrs else None,
            }
            print(
                f"  [sign_flip {pct_key:4s} | {strat:17s}] Fusion EER="
                f"{fraction_results[pct_key][strat]['fusion_eer']['mean']*100:.2f}%±"
                f"{fraction_results[pct_key][strat]['fusion_eer']['std']*100:.2f}%"
            )

    return {"attacks_20pct": attack_results, "fraction_sweep_sign_flip": fraction_results}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
    args = ap.parse_args()

    t0 = time.time()
    priv = run_privacy_sweep_and_attacks()
    byz = run_byzantine_matrix(args.seeds)
    elapsed = round(time.time() - t0, 2)

    payload = {"elapsed_sec": elapsed, "privacy": priv, "byzantine": byz}
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)

    # Render Markdown report
    lines = [
        "# BiFed-S Formal DP Accounting, Privacy Attacks & Multi-Attack Byzantine Report",
        "",
        f"Runtime: `{elapsed}s` | Clean splits: `embeddings/clean/` (50 train / 10 val / 10 test IDs).",
        "",
        "## 1. Formal (ε, δ)-DP Accounting vs. Open-Set Verification EER (Decoupled Head + LDP, δ = 1e-5)",
        "",
        "| Noise Multiplier σ | ε (RDP Accountant) | Face EER | Voice EER | Fusion AUC | Fusion EER |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in priv["dp_sweep"]:
        eps_s = "∞ (no DP)" if r["epsilon"] is None else f"{r['epsilon']:.2f}"
        lines.append(
            f"| {r['sigma']:.2f} | {eps_s} | {r['face_eer']*100:.2f}% | {r['voice_eer']*100:.2f}% | "
            f"{r['fusion_auc']*100:.2f}% | {r['fusion_eer']*100:.2f}% |"
        )

    lines += [
        "",
        "![DP Epsilon vs EER](privacy_epsilon_vs_eer.png)",
        "",
        "## 2. Membership Inference Attack (MIA) & Embedding Inversion Attack",
        "",
        "- Note: Decoupled local ArcFace heads expose **0** class prototypes by construction (no `head.weight` uploaded).",
        "",
        "| Modality | Shared-Head MIA AUC | Decoupled Encoder MIA AUC (σ=0 / σ=0.05 / σ=1.0 / σ=2.0) | Inversion Cosine (σ=0 → σ=0.05 → σ=1.0 → σ=2.0) |",
        "|---|---:|---|---|",
    ]
    for mod in ("face", "voice"):
        sm = priv["mia"][mod]["shared_head_conf_mia"]["mia_auc"]
        dm = priv["mia"][mod]["decoupled_encoder_mia"]
        inv = priv["embedding_inversion"][mod]
        lines.append(
            f"| {mod.title()} | {sm:.3f} | "
            f"{dm['0.0']['best_mia_auc']:.3f} / {dm['0.05']['best_mia_auc']:.3f} / {dm['1.0']['best_mia_auc']:.3f} / {dm['2.0']['best_mia_auc']:.3f} | "
            f"{inv['unprotected_sigma_0']:.3f} → {inv['ldp_sigma_0.05']:.3f} → {inv['ldp_sigma_1.0']:.3f} → {inv['ldp_sigma_2.0']:.3f} |"
        )

    lines += [
        "",
        "## 3. Multi-Attack Byzantine Evaluation (20% = 2/10 Malicious Clients, 3 Seeds: Mean ± Std)",
        "",
        "Evaluates 1 undefended baseline (`fedprox`) + 7 Byzantine-robust defenses (`norm_clip`, `centered_clipping`, `rfa`, `trimmed_mean`, `krum`, `multi_krum`, `fltrust`). `fltrust` uses an 8% clean training-only root shard disjoint from client shards and val/test.",
        "",
        "| Attack | Strategy | Fusion AUC | Fusion EER | Malicious Rejection | Honest Client FRR |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for atk, strat_map in byz["attacks_20pct"].items():
        for strat, e in strat_map.items():
            mr = f"{e['mal_rejection']*100:.1f}%" if e["mal_rejection"] is not None else "—"
            hf = f"{e['honest_frr']*100:.1f}%" if e["honest_frr"] is not None else "—"
            lines.append(
                f"| `{atk}` | `{strat}` | {e['fusion_auc']['mean']*100:.2f}% ± {e['fusion_auc']['std']*100:.2f}% | "
                f"{e['fusion_eer']['mean']*100:.2f}% ± {e['fusion_eer']['std']*100:.2f}% | {mr} | {hf} |"
            )

    lines += [
        "",
        "## 4. Attacker Fraction Sweep (10%, 20%, 30% on `sign_flip`, 3 Seeds: Mean ± Std Fusion EER)",
        "",
        "| Strategy | 10% Malicious (1/10) | 20% Malicious (2/10) | 30% Malicious (3/10) |",
        "|---|---:|---:|---:|",
    ]
    for strat in ("fedprox", "norm_clip", "centered_clipping", "rfa", "trimmed_mean", "krum", "multi_krum", "fltrust"):
        row_cells = []
        for pct in ("10pct", "20pct", "30pct"):
            e = byz["fraction_sweep_sign_flip"][pct][strat]
            row_cells.append(f"{e['fusion_eer']['mean']*100:.2f}% ± {e['fusion_eer']['std']*100:.2f}%")
        lines.append(f"| `{strat}` | {' | '.join(row_cells)} |")

    lines.append("")
    with open(OUT_MD, "w") as f:
        f.write("\n".join(lines))
    print(f"\nSaved {OUT_JSON}, {OUT_MD}, and {OUT_PNG}")


if __name__ == "__main__":
    main()
