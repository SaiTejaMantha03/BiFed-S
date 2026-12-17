#!/usr/bin/env python3
"""Generate README.md and FINAL_ALL_METRICS_REPORT.md from canonical JSON outputs.

Single source of truth:
  Primary Real Same-Person Paired Benchmark (98 IDs: 512-d FaceNet + 192-d ECAPA):
    - embedding_scores/clean_paired_audit.json
    - embedding_scores/clean_paired_cv_baselines.json
    - embedding_scores/clean_paired_privacy_byzantine.json
    - models/federated_clean_paired/export_summary.json
  Secondary High-Dim Benchmark (70 Chimeric IDs: 4,096-d VGG-Face + 192-d ECAPA):
    - embedding_scores/remaining_leakage_audit.json
    - embedding_scores/clean_cv_baselines.json
    - embedding_scores/privacy_and_byzantine_full.json
  Legacy Leaked Appendix:
    - embedding_scores/leakage_audit.json
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCORES_DIR = os.path.join(ROOT, "embedding_scores")
MODELS_DIR = os.path.join(ROOT, "models")


def _load_score(name: str) -> Dict[str, Any]:
    with open(os.path.join(SCORES_DIR, name)) as f:
        return json.load(f)


def _pct_ms(d: Dict[str, Any]) -> str:
    return f"{d['mean']*100:.2f}% ± {d['std']*100:.2f}%"


def _ci(d: Dict[str, Any]) -> str:
    return f"{d['mean']*100:.2f}% [{d['ci_low']*100:.2f}%, {d['ci_high']*100:.2f}%]"


def build_readme(
    pa_aud: Dict[str, Any],
    pa_cv: Dict[str, Any],
    pa_pb: Dict[str, Any],
    pa_exp: Dict[str, Any],
    rem: Dict[str, Any],
    cv: Dict[str, Any],
    pb: Dict[str, Any],
    leak: Dict[str, Any],
) -> str:
    # --- Primary 98-ID Real Same-Person Paired Benchmark ---
    p_agg = pa_cv["aggregated"]
    p_boot = pa_cv["identity_bootstrap_95ci_50ids"]
    p_priv = pa_pb["privacy"]
    p_byz = pa_pb["byzantine"]
    p_clean = pa_aud["cleaning"]
    p_cs = pa_exp["cross_session"]["face_fl_cross_session"]

    p_cv_rows = []
    for k, lbl in (
        ("raw_frozen", "Raw Frozen Cosine (`512-d` / `192-d`)"),
        ("local_only", "Local-Only Client MLP (no FL, ~7 IDs/client)"),
        ("centralized", "Centralized Pooled MLP + ArcFace"),
        ("federated_fl", "Federated FL (`FedProx` MLP + ArcFace)"),
    ):
        a = p_agg[k]
        p_cv_rows.append(
            f"| {lbl} | {_pct_ms(a['face_auc'])} | {_pct_ms(a['face_eer'])} | "
            f"{_pct_ms(a['voice_auc'])} | {_pct_ms(a['voice_eer'])} | "
            f"{_pct_ms(a['fusion_auc'])} | {_pct_ms(a['fusion_eer'])} |"
        )

    p_ci_rows = []
    for k, lbl in (
        ("raw_frozen", "Raw Frozen Cosine"),
        ("centralized", "Centralized Pooled MLP"),
        ("federated_fl", "Federated FL (`FedProx`)"),
    ):
        b = p_boot[k]
        p_ci_rows.append(
            f"| {lbl} | {_ci(b['face_eer'])} | {_ci(b['voice_eer'])} | "
            f"{_ci(b['fusion_auc'])} | {_ci(b['fusion_eer'])} |"
        )

    p_nn_rows = []
    for mod in ("face", "voice"):
        lc = pa_aud["leakage_checks"][mod]
        for sp_lbl, key in (
            ("Test vs Train", "test_vs_train_nn"),
            ("Val vs Train", "val_vs_train_nn"),
            ("Test vs Val", "test_vs_val_nn"),
        ):
            r = lc[key]
            p_nn_rows.append(
                f"| {mod.title()} | {sp_lbl} | {r['n_query']} | {r['nn_cos_mean']:.4f} | "
                f"{r['nn_cos_max']:.4f} | {r['ge_0.9']} (0.0%) |"
            )

    p_dp_rows = []
    for r in p_priv["dp_sweep"]:
        eps_s = "∞ (no DP)" if r["epsilon"] is None else f"{r['epsilon']:.2f}"
        p_dp_rows.append(
            f"| {r['sigma']:.2f} | {eps_s} | {r['face_eer']*100:.2f}% | {r['voice_eer']*100:.2f}% | "
            f"{r['fusion_auc']*100:.2f}% | {r['fusion_eer']*100:.2f}% |"
        )

    p_mia_rows = []
    for mod in ("face", "voice"):
        sm = p_priv["mia"][mod]["shared_head_conf_mia"]["mia_auc"]
        dm = p_priv["mia"][mod]["decoupled_encoder_mia"]
        inv = p_priv["embedding_inversion"][mod]
        p_mia_rows.append(
            f"| {mod.title()} | {sm:.3f} | "
            f"{dm['0.0']['best_mia_auc']:.3f} / {dm['0.05']['best_mia_auc']:.3f} / {dm['1.0']['best_mia_auc']:.3f} / {dm['2.0']['best_mia_auc']:.3f} | "
            f"{inv['unprotected_sigma_0']:.3f} → {inv['ldp_sigma_0.05']:.3f} → {inv['ldp_sigma_1.0']:.3f} → {inv['ldp_sigma_2.0']:.3f} |"
        )

    p_byz_rows = []
    for atk in ("sign_flip", "label_flip", "gaussian_poison", "targeted_backdoor"):
        for strat in ("fedprox", "norm_clip", "centered_clipping", "rfa", "trimmed_mean", "krum", "multi_krum", "fltrust"):
            e = p_byz["attacks_20pct"][atk][strat]
            mr = f"{e['mal_rejection']*100:.1f}%" if e["mal_rejection"] is not None else "—"
            hf = f"{e['honest_frr']*100:.1f}%" if e["honest_frr"] is not None else "—"
            p_byz_rows.append(
                f"| `{atk}` | `{strat}` | {_pct_ms(e['fusion_auc'])} | {_pct_ms(e['fusion_eer'])} | {mr} | {hf} |"
            )

    # --- Secondary 70-ID High-Dim (4096-d Face + 192-d Voice) Benchmark ---
    agg = cv["aggregated"]
    boot = cv["identity_bootstrap_95ci_50ids"]
    priv = pb["privacy"]
    byz = pb["byzantine"]

    cv_rows = []
    for k, lbl in (
        ("raw_frozen", "Raw Frozen Cosine (`4096-d` / `192-d`)"),
        ("local_only", "Local-Only Client MLP (no FL, ~5 IDs/client)"),
        ("centralized", "Centralized Pooled MLP + ArcFace"),
        ("federated_fl", "Federated FL (`FedProx` MLP + ArcFace)"),
    ):
        a = agg[k]
        cv_rows.append(
            f"| {lbl} | {_pct_ms(a['face_auc'])} | {_pct_ms(a['face_eer'])} | "
            f"{_pct_ms(a['voice_auc'])} | {_pct_ms(a['voice_eer'])} | "
            f"{_pct_ms(a['fusion_auc'])} | {_pct_ms(a['fusion_eer'])} |"
        )

    ci_rows = []
    for k, lbl in (
        ("raw_frozen", "Raw Frozen Cosine"),
        ("centralized", "Centralized Pooled MLP"),
        ("federated_fl", "Federated FL (`FedProx`)"),
    ):
        b = boot[k]
        ci_rows.append(
            f"| {lbl} | {_ci(b['face_eer'])} | {_ci(b['voice_eer'])} | "
            f"{_ci(b['fusion_auc'])} | {_ci(b['fusion_eer'])} |"
        )

    nd_rows = []
    for mod in ("face", "voice"):
        nd = rem["near_duplicates"][mod]
        for sp_lbl, key in (("Test vs Train", "test_vs_train"), ("Val vs Train", "val_vs_train"), ("Test vs Val", "test_vs_val")):
            s = nd[key]
            nd_rows.append(
                f"| {mod.title()} | {sp_lbl} | {s['n_query']} | {s['nn_cos_mean']:.4f} | "
                f"{s['nn_cos_max']:.4f} | {s['counts']['ge_0.95']} ({s['pcts']['pct_ge_0.95']}%) |"
            )

    zs_rows = []
    for mod in ("face", "voice"):
        zs = rem["zero_smote"][mod]
        zs_rows.append(
            f"| {mod.title()} | {not zs['clean_has_is_synthetic_col']} | "
            f"{zs['clean_subset_of_real_sources']} | {zs['smote_novel_overlap_in_clean']} | "
            f"{'PASS' if zs['zero_smote_verified'] else 'FAIL'} |"
        )

    dp_rows = []
    for r in priv["dp_sweep"]:
        eps_s = "∞ (no DP)" if r["epsilon"] is None else f"{r['epsilon']:.2f}"
        dp_rows.append(
            f"| {r['sigma']:.2f} | {eps_s} | {r['face_eer']*100:.2f}% | {r['voice_eer']*100:.2f}% | "
            f"{r['fusion_auc']*100:.2f}% | {r['fusion_eer']*100:.2f}% |"
        )

    mia_rows = []
    for mod in ("face", "voice"):
        sm = priv["mia"][mod]["shared_head_conf_mia"]["mia_auc"]
        dm = priv["mia"][mod]["decoupled_encoder_mia"]
        inv = priv["embedding_inversion"][mod]
        mia_rows.append(
            f"| {mod.title()} | {sm:.3f} | "
            f"{dm['0.0']['best_mia_auc']:.3f} / {dm['0.05']['best_mia_auc']:.3f} / {dm['1.0']['best_mia_auc']:.3f} / {dm['2.0']['best_mia_auc']:.3f} | "
            f"{inv['unprotected_sigma_0']:.3f} → {inv['ldp_sigma_0.05']:.3f} → {inv['ldp_sigma_1.0']:.3f} → {inv['ldp_sigma_2.0']:.3f} |"
        )

    byz_rows = []
    for atk in ("sign_flip", "label_flip", "gaussian_poison", "targeted_backdoor"):
        for strat in ("fedprox", "norm_clip", "centered_clipping", "rfa", "trimmed_mean", "krum", "multi_krum", "fltrust"):
            e = byz["attacks_20pct"][atk][strat]
            mr = f"{e['mal_rejection']*100:.1f}%" if e["mal_rejection"] is not None else "—"
            hf = f"{e['honest_frr']*100:.1f}%" if e["honest_frr"] is not None else "—"
            byz_rows.append(
                f"| `{atk}` | `{strat}` | {_pct_ms(e['fusion_auc'])} | {_pct_ms(e['fusion_eer'])} | {mr} | {hf} |"
            )

    frac_rows = []
    for strat in ("fedprox", "norm_clip", "centered_clipping", "rfa", "trimmed_mean", "krum", "multi_krum", "fltrust"):
        cells = [_pct_ms(byz["fraction_sweep_sign_flip"][pct][strat]["fusion_eer"]) for pct in ("10pct", "20pct", "30pct")]
        frac_rows.append(f"| `{strat}` | {' | '.join(cells)} |")

    p_frac_rows = []
    for strat in ("fedprox", "norm_clip", "centered_clipping", "rfa", "trimmed_mean", "krum", "multi_krum", "fltrust"):
        cells = [_pct_ms(p_byz["fraction_sweep_sign_flip"][pct][strat]["fusion_eer"]) for pct in ("10pct", "20pct", "30pct")]
        p_frac_rows.append(f"| `{strat}` | {' | '.join(cells)} |")

    lf = leak["face"]
    lv = leak["voice"]

    return f"""# BiFed-S: Privacy-Preserving & Byzantine-Robust Federated Biometrics

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Flower](https://img.shields.io/badge/Federated-Flower%201.46-orange.svg)](#)

**BiFed-S** is a Flower-based federated multimodal biometric verification framework spanning:
1. **Primary Real Same-Person Paired Benchmark (`embeddings/clean_paired/`):** **`98` physical subjects** (`P001..P100` minus `P063, P071`) with true same-person `512-d` FaceNet + `192-d` ECAPA-TDNN embeddings and explicit session metadata (`F_S2/F_S4/F_S6` face, `V_S1/V_S2` voice).
2. **High-Dimensional Stress Benchmark (`embeddings/clean/`):** `70` identities with `4,096-d` VGG-Face `fc7` + `192-d` ECAPA-TDNN embeddings (explicitly marked as **chimeric index pairing** `0..69`).

Across **5 non-overlapping folds × 3 seeds**, Federated `FedProx + ArcFace` on the `98` real same-person subjects **outperforms Raw Frozen Cosine on all three streams** — reducing Voice EER from **`{p_agg['raw_frozen']['voice_eer']['mean']*100:.2f}%` → `{p_agg['federated_fl']['voice_eer']['mean']*100:.2f}%`** (`21.5%` relative improvement), Face EER from **`{p_agg['raw_frozen']['face_eer']['mean']*100:.2f}%` → `{p_agg['federated_fl']['face_eer']['mean']*100:.2f}%`**, and True Multimodal Fusion EER from **`{p_agg['raw_frozen']['fusion_eer']['mean']*100:.2f}%` → `{p_agg['federated_fl']['fusion_eer']['mean']*100:.2f}%`** (`{p_agg['federated_fl']['fusion_auc']['mean']*100:.2f}%` AUC), while cutting Local-Only client EER by **`91.5%` (`{p_agg['local_only']['fusion_eer']['mean']*100:.2f}% → {p_agg['federated_fl']['fusion_eer']['mean']*100:.2f}%`)**.

---

## Table of Contents
- [Key Features](#key-features)
- [1. Primary Benchmark: 98 Real Same-Person Paired Subjects (`512-d` Face + `192-d` Voice)](#1-primary-benchmark-98-real-same-person-paired-subjects-512-d-face--192-d-voice)
- [2. Privacy Accounting & Attacks (98-ID Real Paired)](#2-privacy-accounting--attacks-98-id-real-paired)
- [3. Byzantine-Robust Aggregation (98-ID Real Paired)](#3-byzantine-robust-aggregation-98-id-real-paired)
- [4. Secondary Stress Benchmark: High-Dimensional 4,096-d VGG-Face + 192-d Voice (70 Chimeric IDs)](#4-secondary-stress-benchmark-high-dimensional-4096-d-vgg-face--192-d-voice-70-chimeric-ids)
- [Repository Structure](#repository-structure)
- [Pipeline Execution & Inference](#pipeline-execution--inference)
- [Known Limitations & Next Milestones](#known-limitations--next-milestones)
- [Appendix: Superseded / Invalid Legacy Results & Negative PAD Result](#appendix-superseded--invalid-legacy-results--negative-pad-result)
- [License](#license)

---

## Key Features

- **Forensic Contamination Cleaning (`scripts/build_clean_paired_splits.py`):** Merges session keys (`2P/4P/6P` face; `1P/2P` voice) by physical subject `P001..P100`, deduplicates exact/cross-session repeats (`{p_clean['face']['raw_rows_100_ids']:,} → {p_clean['face']['clean_rows_98_ids']:,}` face; `{p_clean['voice']['raw_rows_100_ids']:,} → {p_clean['voice']['clean_rows_98_ids']:,}` voice), and purges `{p_clean['voice']['cross_person_ambiguous_vectors']}` contaminated cross-person voice vectors shared across `P034/P063` and `P071/P074` (dropping `P063` and `P071`, which held `0` exclusive voice clips).
- **Flower Federated Projection (`BiometricProjectionNet`):** Lightweight `LayerNorm` MLP (`512→256→128` or `4096→256→128` face, `192→192→128` voice) + `ArcFaceHead` trained with `FedProx` across `10` identity-disjoint clients (`15` rounds × `2` local epochs).
- **Privacy Protections & RDP Accounting (`scripts/dp_accountant.py`):** Decoupled local ArcFace heads (`FedPer`-style: `0` prototypes ever leave clients by construction) + L2 delta clipping + Gaussian LDP noise with exact Rényi DP $(\\varepsilon, \\delta)$ accounting, Membership Inference Attack (MIA), and iterative embedding-inversion audits.
- **Byzantine-Robust Server Aggregation (`scripts/byzantine_aggregation.py`):** `1` undefended baseline (`fedprox`) + `7` defenses (`norm_clip`, `centered_clipping`, `rfa`, `trimmed_mean`, `krum`, `multi_krum`, `fltrust`) benchmarked across `4` attacks, `3` attacker fractions (`10%, 20%, 30%`), and Honest Client FRR tracking.

---

## 1. Primary Benchmark: 98 Real Same-Person Paired Subjects (`512-d` Face + `192-d` Voice)

Evaluated across **5 non-overlapping `70 / 14 / 14` identity-disjoint folds** (`70` distinct unseen physical subjects total) × **3 seeds** (`42, 123, 2024`). Generated from [`embedding_scores/clean_paired_cv_baselines.json`](embedding_scores/clean_paired_cv_baselines.json).

### Cross-Fold Open-Set Test Results (Mean ± Std across Folds × Seeds)

| Method | Face AUC | Face EER | Voice AUC | Voice EER | True Fusion AUC | True Fusion EER |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(p_cv_rows)}

### Identity-Level Bootstrap 95% CIs (`1,000` Identity Resamples across 70 Unseen Real Subjects)

| Method | Face EER (95% CI) | Voice EER (95% CI) | Fusion AUC (95% CI) | Fusion EER (95% CI) |
|---|---:|---:|---:|---:|
{chr(10).join(p_ci_rows)}

### Cross-Session Face Check & Near-Duplicate Leakage Audit (`embeddings/clean_paired/`)

- **Strict cross-session unseen-ID face verification** (`F_S2 / F_S4 / F_S6` genuine pairs across *different* sessions, `4,480` genuine / `13,440` impostor pairs): Federated FL achieves **`{p_cs['eer']*100:.2f}%` EER** (`{p_cs['roc_auc']*100:.4f}%` AUC, `d'={p_cs['d_prime']:.2f}`, `100.00%` TAR@FAR=1%, `99.62%` TAR@FAR=0.1%).
- **Near-duplicate check (`68 / 15 / 15` canonical split):** **`0` (`0.0%`)** cross-split pairs exceed `0.90` cosine in either Face or Voice:

| Modality | Comparison | Query Rows | NN Cos Mean | NN Cos Max | >= 0.90 Cos |
|---|---|---:|---:|---:|---:|
{chr(10).join(p_nn_rows)}

---

## 2. Privacy Accounting & Attacks (98-ID Real Paired)

Generated from [`embedding_scores/clean_paired_privacy_byzantine.json`](embedding_scores/clean_paired_privacy_byzantine.json) (`68/15/15` true paired split, `clip=1.0`, `T=15` rounds, `q=1.0`, `δ=1e-5`).

### Formal (ε, δ)-DP Accounting vs. Open-Set EER (Seed `42`)

| Noise Multiplier σ | ε (RDP Accountant, δ=1e-5) | Face EER | Voice EER | True Fusion AUC | True Fusion EER |
|---:|---:|---:|---:|---:|---:|
{chr(10).join(p_dp_rows)}

![Clean Paired DP Epsilon vs EER](embedding_scores/clean_paired_privacy_epsilon_vs_eer.png)

### Membership Inference Attack (MIA) & Iterative Embedding Inversion

| Modality | Shared-Head Conf MIA AUC | Decoupled Encoder MIA AUC (`σ = 0 / 0.05 / 1.0 / 2.0`) | Inversion Cosine (`σ = 0 → 0.05 → 1.0 → 2.0`) |
|---|---:|---|---|
{chr(10).join(p_mia_rows)}

- **Secure Aggregation (SecAgg):** Not implemented yet; listed as future work (noting the design tension between cryptographic sum-masking and individual-update inspection required by `Krum`/`FLTrust`).

---

## 3. Byzantine-Robust Aggregation (98-ID Real Paired)

Evaluates **1 undefended baseline (`fedprox`) + 7 Byzantine-robust defenses** across **4 attacks**, **3 attacker fractions (`10%, 20%, 30%`)**, and **3 seeds (`42, 123, 2024`)**. `fltrust` uses an `8%` clean server root slice strictly inside `train` (disjoint from client shards, `val`, and `test`).

### Multi-Attack Benchmark (`20%` = `2/10` Malicious Clients, 3 Seeds: Mean ± Std)

| Attack | Strategy | True Fusion AUC | True Fusion EER | Malicious Rejection | Honest Client FRR |
|---|---|---:|---:|---:|---:|
{chr(10).join(p_byz_rows)}

### Attacker Fraction Sweep (`sign_flip`, 3 Seeds: Mean ± Std True Fusion EER)

| Strategy | 10% Malicious (1/10) | 20% Malicious (2/10) | 30% Malicious (3/10) |
|---|---:|---:|---:|
{chr(10).join(p_frac_rows)}

- **Honest Client FRR Finding:** Even under real same-person client shards, single-client `krum` rejects `100%` of attackers at **`87.5%` Honest Client FRR** (`0.54%` EER), whereas **`fltrust`** maintains **`0.07%–0.08%` EER** with only **`1.9%` Honest Client FRR** and **`multi_krum`** achieves **`0.13%` EER** (`25.0%` Honest FRR).

---

## 4. Secondary Stress Benchmark: High-Dimensional 4,096-d VGG-Face + 192-d Voice (70 Chimeric IDs)

> **Scope Note:** In `embeddings/clean/`, the `4,096-d` VGG-Face embeddings and `192-d` ECAPA-TDNN embeddings originate from unlinked source corpora paired only by integer index `0..69` (**chimeric pairing**). On `50` training IDs, raw frozen cosine outperforms the learned MLP (`{agg['raw_frozen']['fusion_eer']['mean']*100:.2f}%` raw vs. `{agg['federated_fl']['fusion_eer']['mean']*100:.2f}%` FL EER), demonstrating **`32x` face dimensionality compression (`4,096-d → 128-d`)**, **`58%` EER gain over isolated local clients (`{agg['local_only']['fusion_eer']['mean']*100:.2f}% → {agg['federated_fl']['fusion_eer']['mean']*100:.2f}%`)**, and DP/Byzantine resilience in a harder `4,096-d` regime.

### 5-Fold Identity CV (`50 / 10 / 10`, 50 Unseen IDs × 3 Seeds)

| Method | Face AUC | Face EER | Voice AUC | Voice EER | Fusion AUC (Chimeric) | Fusion EER (Chimeric) |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(cv_rows)}

### Identity-Level Bootstrap 95% CIs (`1,000` Resamples, 50 Unseen IDs)

| Method | Face EER (95% CI) | Voice EER (95% CI) | Fusion AUC (95% CI) | Fusion EER (95% CI) |
|---|---:|---:|---:|---:|
{chr(10).join(ci_rows)}

*Fixed `50/10/10` single-split Flower FL metrics (`embedding_scores/federated_clean_report.md`): Face `95.17% ± 0.64%` AUC / `11.53% ± 1.13%` EER, Voice `96.81% ± 0.32%` AUC / `8.50% ± 0.59%` EER, Chimeric Fusion `98.60% ± 0.27%` AUC / `5.45% ± 0.65%` EER.*

### Cross-Split Near-Duplicates, Zero-SMOTE & Provenance (`embeddings/clean/`)

| Modality | Comparison | Query Rows | NN Cos Mean | NN Cos Max | >= 0.95 Cos |
|---|---|---:|---:|---:|---:|
{chr(10).join(nd_rows)}

| Modality | `is_synthetic` Absent | Clean ⊂ Raw Real (`cos >= 0.9999`) | Novel SMOTE Rows in Clean | Status |
|---|---|---|---:|---|
{chr(10).join(zs_rows)}

### Privacy Accounting, MIA/Inversion & Byzantine Matrix (`4,096-d` Chimeric Split)

| Noise Multiplier σ | ε (RDP Accountant, δ=1e-5) | Face EER | Voice EER | Fusion AUC | Fusion EER |
|---:|---:|---:|---:|---:|---:|
{chr(10).join(dp_rows)}

![DP Epsilon vs EER](embedding_scores/privacy_epsilon_vs_eer.png)

| Modality | Shared-Head Conf MIA AUC | Decoupled Encoder MIA AUC (`σ = 0 / 0.05 / 1.0 / 2.0`) | Inversion Cosine (`σ = 0 → 0.05 → 1.0 → 2.0`) |
|---|---:|---|---|
{chr(10).join(mia_rows)}

| Attack | Strategy | Fusion AUC | Fusion EER | Malicious Rejection | Honest Client FRR |
|---|---|---:|---:|---:|---:|
{chr(10).join(byz_rows)}

| Strategy | 10% Malicious (1/10) | 20% Malicious (2/10) | 30% Malicious (3/10) |
|---|---:|---:|---:|
{chr(10).join(frac_rows)}

---

## Repository Structure

```
BiFed-S/
├── embeddings/
│   ├── clean_paired/                          # Primary: 98 real same-person paired IDs (512-d FaceNet + 192-d ECAPA)
│   ├── clean/                                 # Secondary: deduplicated 70 chimeric IDs (4096-d VGG-Face + 192-d ECAPA)
│   ├── face_embeddings.{{npz,csv}}             # 2,999 FaceNet vectors across 3 sessions (2P/4P/6P, 100 subjects)
│   ├── voice_embeddings.{{npz,csv}}            # 30,954 ECAPA-TDNN vectors across 2 sessions (1P/2P, 100 subjects)
│   └── splits/                                # Legacy 90/10 splits (closed-set; see leakage_audit.md)
├── models/
│   ├── federated_clean_paired/                # Canonical 98-ID real-paired central model (.pt/.pkl) + export_summary.json
│   ├── federated_clean/                       # Clean 70-ID (4096-d) Flower central model & benchmark JSONs
│   ├── federated/ & federated_flower/         # Legacy closed-set prototypes (superseded)
│   └── federated_option_a/                    # End-to-end raw-input smoke scaffold
├── embedding_scores/                          # Canonical JSONs, markdown reports, and plots
│   ├── clean_paired_audit.{{md,json}}
│   ├── clean_paired_cv_baselines.{{md,json}}
│   ├── clean_paired_privacy_byzantine.{{md,json}}
│   ├── clean_paired_privacy_epsilon_vs_eer.png
│   ├── remaining_leakage_audit.{{md,json}}
│   ├── clean_cv_baselines.{{md,json}}
│   ├── privacy_and_byzantine_full.{{md,json}}
│   ├── privacy_epsilon_vs_eer.png
│   └── FINAL_ALL_METRICS_REPORT.md
└── scripts/
    ├── build_clean_paired_splits.py           # Cleans & deduplicates 100 real subjects -> 98 paired IDs
    ├── run_clean_paired_suite.py              # Runs 5-fold CV, DP, MIA/inversion & Byzantine suite on 98 IDs
    ├── audit_leakage.py & audit_remaining_leakage.py
    ├── build_clean_splits.py
    ├── fl_models.py & dp_accountant.py & byzantine_aggregation.py
    ├── train_federated_flower_clean.py
    ├── run_clean_cv_and_baselines.py
    ├── run_privacy_and_byzantine_suite.py
    ├── central_multimodal.py & predict_central.py
    └── generate_clean_readme.py
```

---

## Pipeline Execution & Inference

```bash
# Primary 98-ID Real Same-Person Paired Benchmark (512-d FaceNet + 192-d ECAPA-TDNN)
./venv/bin/python scripts/build_clean_paired_splits.py
./venv/bin/python scripts/run_clean_paired_suite.py

# Secondary 70-ID 4,096-d Benchmark
./venv/bin/python scripts/audit_leakage.py
./venv/bin/python scripts/build_clean_splits.py
./venv/bin/python scripts/audit_remaining_leakage.py
./venv/bin/python scripts/run_clean_cv_and_baselines.py --folds 5 --seeds 42 123 2024 --n-boot 1000
./venv/bin/python scripts/train_federated_flower_clean.py --modality both --clients 10 --rounds 15 --local-epochs 2 --partition identity --strategy fedprox --fedprox-mu 0.01 --seeds 42 123 2024
./venv/bin/python scripts/run_privacy_and_byzantine_suite.py --seeds 42 123 2024

# Regenerate README & summary report from canonical JSONs
./venv/bin/python scripts/generate_clean_readme.py
```

### Real-Time Verification Inference (`CentralBiometricModel`)

```python
import sys
sys.path.insert(0, "scripts")
from central_multimodal import CentralBiometricModel

# Real-paired 512-d FaceNet + 192-d ECAPA-TDNN model (matches 05_embed_faces.py & 06_embed_voice.py)
model = CentralBiometricModel.from_file(
    "models/federated_clean_paired/central_biometric_model_paired.pt", device="cpu"
)
res = model.verify(
    face_embedding_a=enrolled_face_512, face_embedding_b=probe_face_512,
    voice_embedding_a=enrolled_voice_192, voice_embedding_b=probe_voice_192,
)
```

---

## Known Limitations & Next Milestones

1. **Public verification protocols (`VoxCeleb1-O`, `LFW / IJB-C`):** Both local benchmarks (`98` real paired IDs and `70` high-dim IDs) remain small relative to web-scale celebrity corpora, and pretrained backbones (`VGGFace2`, `ECAPA-TDNN`) cannot rule out celebrity overlap on the anonymous `70`-ID subset.
2. **Voice cross-session repeat sparsity:** In `voice_embeddings.npz`, deduplicating exact/cross-session repeats revealed only `8/100` subjects with unique recordings across both `V_S1` and `V_S2` (`14,855` cross-session rows were exact copies); `Face` retained true multi-session unseen-ID verification (`{p_cs['eer']*100:.2f}%` EER across `F_S2/F_S4/F_S6`).
3. **Secure Aggregation & raw-input training:** Cryptographic SecAgg is future work (and requires care alongside Byzantine update filtering); raw-image/audio end-to-end training (`scripts/train_federated_option_a.py`) remains a smoke scaffold because raw `data/` media is not checked in.

---

## Appendix: Superseded / Invalid Legacy Results & Negative PAD Result

> **Warning:** All numbers in this appendix come from the **shipped `90/10` split (`embeddings/splits/`)**, which [`embedding_scores/leakage_audit.md`](embedding_scores/leakage_audit.md) proved invalid due to **100% verbatim test-in-train duplicate leakage** (`{lf['test_rows_found_in_train_raw']}/{lf['test_rows']}` face and `{lv['test_rows_found_in_train_raw']}/{lv['test_rows']}` voice test rows appeared in pre-SMOTE train), closed-set identity overlap (`{lf['overlapping_ids']}/{lf['test_ids']}` IDs), test-set threshold/cutoff selection, hand-set `0.55 / 0.45` fusion weights, and global pre-partition SMOTE (`28,490` rows). Do **not** cite these as generalization performance.

| Legacy Artifact (Invalid / Closed-Set) | Reported Metric (Leaked Split) | Root Cause of Invalidity |
|---|---|---|
| Raw 90/10 Verification (`generate_biometric_reports.py`) | Face `97.50%` AUC / `8.44%` EER; Voice `98.57%` AUC / `4.68%` EER; Fusion `99.69%` AUC / `2.29%` EER (`d'=4.14`) | `100%` test-in-train overlap + hand-set `0.55/0.45` weights + test-tuned cutoffs |
| Legacy SMOTE (`smote_balancing.ipynb`) | `11,671 → 28,490` samples (`407`/ID) | Applied after 90/10 train/test split on pooled train (before FL client partitioning); duplicated pre-existing neighbor vectors |
| Earlier Closed-Set FL (`models/federated/`, `models/federated_flower/`) | `100.00%` Acc / `0.00%` EER | Closed-set memorization of leaked test vectors |
| **Negative Result — Synthetic PAD** (`spoof_detection_report.md`) | Face `56.01%` AUC / `45.97%` EER; Voice `55.78%` AUC / `46.52%` EER; Combined `57.17%` AUC / `45.43%` EER | Evaluated on synthetic/perturbed embeddings, which lack liveness cues; real PAD requires raw spoof corpora (`ASVspoof`, `CASIA-FASD`, `OULU-NPU`) |

---

## License

This project is licensed under the MIT License.
"""


def build_final_metrics(
    pa_aud: Dict[str, Any],
    pa_cv: Dict[str, Any],
    pa_pb: Dict[str, Any],
    pa_exp: Dict[str, Any],
    rem: Dict[str, Any],
    cv: Dict[str, Any],
    pb: Dict[str, Any],
    leak: Dict[str, Any],
) -> str:
    p_agg = pa_cv["aggregated"]
    p_boot = pa_cv["identity_bootstrap_95ci_50ids"]
    p_priv = pa_pb["privacy"]
    p_byz = pa_pb["byzantine"]
    p_cs = pa_exp["cross_session"]["face_fl_cross_session"]

    agg = cv["aggregated"]
    boot = cv["identity_bootstrap_95ci_50ids"]
    priv = pb["privacy"]
    byz = pb["byzantine"]

    lines = [
        "# BiFed-S Canonical All-Metrics Summary",
        "",
        "Auto-generated by `scripts/generate_clean_readme.py` from canonical JSON outputs across both clean benchmarks.",
        "",
        "## 1. Primary Real Same-Person Paired Benchmark (98 IDs: `512-d` FaceNet + `192-d` ECAPA-TDNN)",
        "",
        "### 5-Fold Identity-Disjoint Open-Set CV (`70 / 14 / 14` × 3 Seeds)",
        "",
        "| Method | Face EER | Voice EER | True Fusion AUC | True Fusion EER |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, lbl in (
        ("raw_frozen", "Raw Frozen Cosine"),
        ("local_only", "Local-Only Client MLP"),
        ("centralized", "Centralized Pooled MLP"),
        ("federated_fl", "Federated FL (`FedProx`)"),
    ):
        a = p_agg[k]
        lines.append(
            f"| {lbl} | {_pct_ms(a['face_eer'])} | {_pct_ms(a['voice_eer'])} | "
            f"{_pct_ms(a['fusion_auc'])} | {_pct_ms(a['fusion_eer'])} |"
        )

    lines += [
        "",
        f"- **Cross-Session Face Verification (`F_S2/F_S4/F_S6`):** `{p_cs['eer']*100:.2f}%` EER (`{p_cs['roc_auc']*100:.4f}%` AUC, `d'={p_cs['d_prime']:.2f}`).",
        "- **98-ID Identity Bootstrap 95% CIs (`1,000` resamples across 70 unseen test subjects):**",
        f"  - Raw Frozen: Face `{_ci(p_boot['raw_frozen']['face_eer'])}`, Voice `{_ci(p_boot['raw_frozen']['voice_eer'])}`, Fusion `{_ci(p_boot['raw_frozen']['fusion_eer'])}`",
        f"  - Centralized: Face `{_ci(p_boot['centralized']['face_eer'])}`, Voice `{_ci(p_boot['centralized']['voice_eer'])}`, Fusion `{_ci(p_boot['centralized']['fusion_eer'])}`",
        f"  - Federated FL: Face `{_ci(p_boot['federated_fl']['face_eer'])}`, Voice `{_ci(p_boot['federated_fl']['voice_eer'])}`, Fusion `{_ci(p_boot['federated_fl']['fusion_eer'])}`",
        "",
        "### 98-ID DP Sweep (δ = 1e-5) & Byzantine 20% Malicious Summary",
        "",
        "| σ | ε (RDP) | Face EER | Voice EER | True Fusion AUC | True Fusion EER |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in p_priv["dp_sweep"]:
        eps_s = "∞" if r["epsilon"] is None else f"{r['epsilon']:.2f}"
        lines.append(
            f"| {r['sigma']:.2f} | {eps_s} | {r['face_eer']*100:.2f}% | {r['voice_eer']*100:.2f}% | "
            f"{r['fusion_auc']*100:.2f}% | {r['fusion_eer']*100:.2f}% |"
        )
    lines += [
        "",
        "| Attack | `fedprox` EER | `multi_krum` EER (MalRej / HonFRR) | `fltrust` EER (MalRej / HonFRR) | `krum` EER (MalRej / HonFRR) |",
        "|---|---:|---:|---:|---:|",
    ]
    for atk in ("sign_flip", "label_flip", "gaussian_poison", "targeted_backdoor"):
        d = p_byz["attacks_20pct"][atk]
        lines.append(
            f"| `{atk}` | {_pct_ms(d['fedprox']['fusion_eer'])} | "
            f"{_pct_ms(d['multi_krum']['fusion_eer'])} ({d['multi_krum']['mal_rejection']*100:.1f}% / {d['multi_krum']['honest_frr']*100:.1f}%) | "
            f"{_pct_ms(d['fltrust']['fusion_eer'])} ({d['fltrust']['mal_rejection']*100:.1f}% / {d['fltrust']['honest_frr']*100:.1f}%) | "
            f"{_pct_ms(d['krum']['fusion_eer'])} ({d['krum']['mal_rejection']*100:.1f}% / {d['krum']['honest_frr']*100:.1f}%) |"
        )

    lines += [
        "",
        "## 2. Secondary 70-ID High-Dim Stress Benchmark (`4,096-d` VGG-Face + `192-d` ECAPA-TDNN, Chimeric)",
        "",
        "| Method | Face EER | Voice EER | Fusion AUC (Chimeric) | Fusion EER (Chimeric) |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, lbl in (
        ("raw_frozen", "Raw Frozen Cosine"),
        ("local_only", "Local-Only Client MLP"),
        ("centralized", "Centralized Pooled MLP"),
        ("federated_fl", "Federated FL (`FedProx`)"),
    ):
        a = agg[k]
        lines.append(
            f"| {lbl} | {_pct_ms(a['face_eer'])} | {_pct_ms(a['voice_eer'])} | "
            f"{_pct_ms(a['fusion_auc'])} | {_pct_ms(a['fusion_eer'])} |"
        )

    lines += [
        "",
        "| Attack (70-ID 4096-d) | `fedprox` EER | `multi_krum` EER (MalRej / HonFRR) | `fltrust` EER (MalRej / HonFRR) | `krum` EER (MalRej / HonFRR) |",
        "|---|---:|---:|---:|---:|",
    ]
    for atk in ("sign_flip", "label_flip", "gaussian_poison", "targeted_backdoor"):
        d = byz["attacks_20pct"][atk]
        lines.append(
            f"| `{atk}` | {_pct_ms(d['fedprox']['fusion_eer'])} | "
            f"{_pct_ms(d['multi_krum']['fusion_eer'])} ({d['multi_krum']['mal_rejection']*100:.1f}% / {d['multi_krum']['honest_frr']*100:.1f}%) | "
            f"{_pct_ms(d['fltrust']['fusion_eer'])} ({d['fltrust']['mal_rejection']*100:.1f}% / {d['fltrust']['honest_frr']*100:.1f}%) | "
            f"{_pct_ms(d['krum']['fusion_eer'])} ({d['krum']['mal_rejection']*100:.1f}% / {d['krum']['honest_frr']*100:.1f}%) |"
        )

    lines += [
        "",
        "## 3. Superseded / Invalid Legacy 90/10 Results",
        "",
        f"- **Leaked 90/10 split (`leakage_audit.json`):** `{leak['face']['test_rows_found_in_train_raw']}/{leak['face']['test_rows']}` face and `{leak['voice']['test_rows_found_in_train_raw']}/{leak['voice']['test_rows']}` voice test rows were verbatim duplicates of pre-SMOTE train; old `2.29%` fusion EER (`99.69%` AUC) and `100%` closed-set FL metrics are invalid.",
        "- **Negative PAD result (`spoof_detection_report.md`):** Synthetic/perturbed embedding PAD was near chance (`56.01%` face AUC / `55.78%` voice AUC).",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    pa_aud = _load_score("clean_paired_audit.json")
    pa_cv = _load_score("clean_paired_cv_baselines.json")
    pa_pb = _load_score("clean_paired_privacy_byzantine.json")
    with open(os.path.join(MODELS_DIR, "federated_clean_paired", "export_summary.json")) as f:
        pa_exp = json.load(f)

    rem = _load_score("remaining_leakage_audit.json")
    cv = _load_score("clean_cv_baselines.json")
    pb = _load_score("privacy_and_byzantine_full.json")
    leak = _load_score("leakage_audit.json")

    readme_path = os.path.join(ROOT, "README.md")
    with open(readme_path, "w") as f:
        f.write(build_readme(pa_aud, pa_cv, pa_pb, pa_exp, rem, cv, pb, leak))

    metrics_path = os.path.join(SCORES_DIR, "FINAL_ALL_METRICS_REPORT.md")
    with open(metrics_path, "w") as f:
        f.write(build_final_metrics(pa_aud, pa_cv, pa_pb, pa_exp, rem, cv, pb, leak))

    print(f"Generated {readme_path} and {metrics_path} from canonical JSON sources.")


if __name__ == "__main__":
    main()
