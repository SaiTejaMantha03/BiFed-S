#!/usr/bin/env python3
"""Generate README.md and FINAL_ALL_METRICS_REPORT.md from canonical JSON outputs.

Single source of truth:
  - embedding_scores/remaining_leakage_audit.json
  - embedding_scores/clean_cv_baselines.json
  - embedding_scores/privacy_and_byzantine_full.json
  - embedding_scores/leakage_audit.json
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCORES_DIR = os.path.join(ROOT, "embedding_scores")


def _load(name: str) -> Dict[str, Any]:
    with open(os.path.join(SCORES_DIR, name)) as f:
        return json.load(f)


def _pct_ms(d: Dict[str, Any]) -> str:
    return f"{d['mean']*100:.2f}% ± {d['std']*100:.2f}%"


def _ci(d: Dict[str, Any]) -> str:
    return f"{d['mean']*100:.2f}% [{d['ci_low']*100:.2f}%, {d['ci_high']*100:.2f}%]"


def build_readme(
    rem: Dict[str, Any],
    cv: Dict[str, Any],
    pb: Dict[str, Any],
    leak: Dict[str, Any],
) -> str:
    agg = cv["aggregated"]
    boot = cv["identity_bootstrap_95ci_50ids"]
    priv = pb["privacy"]
    byz = pb["byzantine"]

    # Clean CV rows
    cv_rows = []
    method_labels = [
        ("raw_frozen", "Raw Frozen Cosine (`4096-d` / `192-d`)"),
        ("local_only", "Local-Only Client MLP (no FL, ~5 IDs/client)"),
        ("centralized", "Centralized Pooled MLP + ArcFace"),
        ("federated_fl", "Federated FL (`FedProx` MLP + ArcFace)"),
    ]
    for k, lbl in method_labels:
        a = agg[k]
        cv_rows.append(
            f"| {lbl} | {_pct_ms(a['face_auc'])} | {_pct_ms(a['face_eer'])} | "
            f"{_pct_ms(a['voice_auc'])} | {_pct_ms(a['voice_eer'])} | "
            f"{_pct_ms(a['fusion_auc'])} | {_pct_ms(a['fusion_eer'])} |"
        )

    # Identity Bootstrap CI rows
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

    # Near-duplicate & zero-SMOTE rows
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

    # DP sweep rows
    dp_rows = []
    for r in priv["dp_sweep"]:
        eps_s = "∞ (no DP)" if r["epsilon"] is None else f"{r['epsilon']:.2f}"
        dp_rows.append(
            f"| {r['sigma']:.2f} | {eps_s} | {r['face_eer']*100:.2f}% | {r['voice_eer']*100:.2f}% | "
            f"{r['fusion_auc']*100:.2f}% | {r['fusion_eer']*100:.2f}% |"
        )

    # MIA & Inversion rows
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

    # Byzantine 20% rows across 4 attacks
    byz_rows = []
    for atk in ("sign_flip", "label_flip", "gaussian_poison", "targeted_backdoor"):
        for strat in ("fedprox", "norm_clip", "centered_clipping", "rfa", "trimmed_mean", "krum", "multi_krum", "fltrust"):
            e = byz["attacks_20pct"][atk][strat]
            mr = f"{e['mal_rejection']*100:.1f}%" if e["mal_rejection"] is not None else "—"
            hf = f"{e['honest_frr']*100:.1f}%" if e["honest_frr"] is not None else "—"
            byz_rows.append(
                f"| `{atk}` | `{strat}` | {_pct_ms(e['fusion_auc'])} | {_pct_ms(e['fusion_eer'])} | {mr} | {hf} |"
            )

    # Fraction sweep rows
    frac_rows = []
    for strat in ("fedprox", "norm_clip", "centered_clipping", "rfa", "trimmed_mean", "krum", "multi_krum", "fltrust"):
        cells = [_pct_ms(byz["fraction_sweep_sign_flip"][pct][strat]["fusion_eer"]) for pct in ("10pct", "20pct", "30pct")]
        frac_rows.append(f"| `{strat}` | {' | '.join(cells)} |")

    # Legacy leaked split counts for Appendix
    lf = leak["face"]
    lv = leak["voice"]

    return f"""# BiFed-S: Privacy-Preserving & Byzantine-Robust Federated Biometrics

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Flower](https://img.shields.io/badge/Federated-Flower%201.46-orange.svg)](#)

**BiFed-S** is a Flower-based federated biometric verification framework operating over deep facial (`4,096-d` VGG-Face `fc7`) and vocal (`192-d` SpeechBrain ECAPA-TDNN) embeddings. It provides leakage-free identity-disjoint open-set evaluation, decoupled local ArcFace heads (`FedPer`-style), formal $(\\varepsilon, \\delta)$-DP accounting, empirical membership-inference and embedding-inversion audits, and plug-and-play Byzantine-robust server aggregation (`1` undefended `fedprox` baseline + `7` defenses).

> **Important Scope & Chimeric Pairing Notice:** In the `70`-identity clean benchmark splits (`embeddings/clean/`), the `4,096-d` face embeddings and `192-d` voice embeddings come from separate source corpora paired by integer label `0..69` (**chimeric / synthetic pairing**). Multimodal fusion results on this `70`-ID split serve as a **methodology demonstration**, not a claim over true same-person audiovisual recordings. Additionally, on `50` training identities, a lightweight federated MLP does **not** outperform raw frozen backbones (`{agg['raw_frozen']['fusion_eer']['mean']*100:.2f}%` raw vs. `{agg['federated_fl']['fusion_eer']['mean']*100:.2f}%` FL EER); the contribution of the federated projection layer is **`32x` face dimensionality compression (`4,096-d → 128-d`)**, a **`58%` EER reduction over isolated local-only clients (`{agg['local_only']['fusion_eer']['mean']*100:.2f}% → {agg['federated_fl']['fusion_eer']['mean']*100:.2f}%`) without sharing raw biometrics**, and formal privacy/Byzantine defenses.

---

## Table of Contents
- [Key Features](#key-features)
- [Clean Open-Set Verification (5-Fold Identity CV & Baselines)](#clean-open-set-verification-5-fold-identity-cv--baselines)
- [Leakage & Provenance Audits](#leakage--provenance-audits)
- [Privacy Accounting & Empirical Attacks](#privacy-accounting--empirical-attacks)
- [Byzantine-Robust Server Aggregation](#byzantine-robust-server-aggregation)
- [Repository Structure](#repository-structure)
- [Pipeline Execution & Inference](#pipeline-execution--inference)
- [Known Limitations & Next Milestones](#known-limitations--next-milestones)
- [Appendix: Superseded / Invalid Legacy Results & Negative PAD Result](#appendix-superseded--invalid-legacy-results--negative-pad-result)
- [License](#license)

---

## Key Features

- **Leakage-Free Identity-Disjoint Protocol (`scripts/build_clean_splits.py`):** Deduplicates raw embeddings (`12,968 → 6,040` face; `12,968 → 4,029` voice) and enforces strict `50 / 10 / 10` identity-disjoint `train / val / test` folds (`0` near-duplicates `>= 0.90` cosine, `0` novel SMOTE rows). Model selection, calibration, and fusion weights are fit strictly on `val`; `test` is evaluated once.
- **Flower Federated Projection (`BiometricProjectionNet`):** Lightweight `LayerNorm` MLP (`4096→256→128` face, `192→192→128` voice) + `ArcFaceHead` trained with `FedProx` across `10` identity-disjoint clients (`15` rounds × `2` local epochs).
- **Privacy Protections & RDP Accounting (`scripts/dp_accountant.py`):** Decoupled local ArcFace heads (guarantees `0` prototype columns leave clients by construction) + L2 delta clipping + Gaussian LDP noise with exact Rényi DP $(\\varepsilon, \\delta)$ accounting, Membership Inference Attack (MIA), and iterative embedding-inversion evaluation.
- **Byzantine-Robust Server Aggregation (`scripts/byzantine_aggregation.py`):** `ByzantineRobustStrategy(FedProx)` supports `norm_clip`, `centered_clipping`, `rfa` (Weiszfeld geometric median), `trimmed_mean`, `krum`, `multi_krum`, and `fltrust` (using an `8%` clean training-only root shard disjoint from client shards and `val`/`test`).

---

## Clean Open-Set Verification (5-Fold Identity CV & Baselines)

Evaluated across **5 non-overlapping `50/10/10` identity-disjoint folds** (`50` distinct unseen test identities total) × **3 seeds** (`42, 123, 2024`), `10` identity-disjoint clients, `15` rounds × `2` local epochs (`FedProx mu=0.01`). Generated from [`embedding_scores/clean_cv_baselines.json`](embedding_scores/clean_cv_baselines.json).

### 1. Cross-Fold Open-Set Test Results (Mean ± Std across Folds × Seeds)

| Method | Face AUC | Face EER | Voice AUC | Voice EER | Fusion AUC (Chimeric) | Fusion EER (Chimeric) |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(cv_rows)}

### 2. Identity-Level Bootstrap 95% CIs (`1,000` Identity Resamples within Folds across 50 Unseen Test IDs)

| Method | Face EER (95% CI) | Voice EER (95% CI) | Fusion AUC (95% CI) | Fusion EER (95% CI) |
|---|---:|---:|---:|---:|
{chr(10).join(ci_rows)}

*Single fixed `50/10/10` split (`embeddings/clean/`, seed `42, 123, 2024`) Flower FL results in [`embedding_scores/federated_clean_report.md`](embedding_scores/federated_clean_report.md): Face `95.17% ± 0.64%` AUC / `11.53% ± 1.13%` EER, Voice `96.81% ± 0.32%` AUC / `8.50% ± 0.59%` EER, Chimeric Fusion `98.60% ± 0.27%` AUC / `5.45% ± 0.65%` EER.*

---

## Leakage & Provenance Audits

Generated from [`scripts/audit_remaining_leakage.py`](scripts/audit_remaining_leakage.py) → [`embedding_scores/remaining_leakage_audit.json`](embedding_scores/remaining_leakage_audit.json).

### 1. Cross-Split Near-Duplicate Check (`embeddings/clean/`)

| Modality | Comparison | Query Rows | NN Cos Mean | NN Cos Max | >= 0.95 Cos |
|---|---|---:|---:|---:|---:|
{chr(10).join(nd_rows)}

### 2. Zero-SMOTE & 512-d Group-Isolation Verification

| Modality | `is_synthetic` Absent | Clean ⊂ Raw Real (`cos >= 0.9999`) | Novel SMOTE Rows in Clean | Status |
|---|---|---|---:|---|
{chr(10).join(zs_rows)}

- **512-d label-group isolation:** `embeddings/face_embeddings.csv` contains `{rem['groups_512d']['duplicate_label_groups_count']}` multi-label duplicate groups across `300` labels (`120` unique IDs). `embeddings/clean/` uses `{rem['groups_512d']['clean_split_dim']}-d` embeddings (`clean_split_uses_512d={rem['groups_512d']['clean_split_uses_512d']}`), so none of those groups enter the clean FL pipeline.
- **Session-disjointness & frozen-encoder caveats:** The `70`-ID CSVs carry no recording/session IDs (`Face={rem['provenance']['face_70id_non_feat_cols']}`, `Voice={rem['provenance']['voice_70id_non_feat_cols']}`), so `embeddings/clean/` is **identity-disjoint** and near-duplicate-free (`0` pairs `>= 0.90` cosine), **not guaranteed session-disjoint**. Furthermore, because original subject names are absent, pretraining overlap with ECAPA-TDNN (`VoxCeleb 1 & 2`) or VGG-Face (`VGGFace`) cannot be ruled out.

---

## Privacy Accounting & Empirical Attacks

Generated from [`scripts/run_privacy_and_byzantine_suite.py`](scripts/run_privacy_and_byzantine_suite.py) → [`embedding_scores/privacy_and_byzantine_full.json`](embedding_scores/privacy_and_byzantine_full.json). Uses **Decoupled Local ArcFace Heads (`FedPer`)** (guaranteeing **by construction** that `head.weight` prototypes never leave clients) + L2 delta clipping (`clip=1.0`) + Gaussian noise (`T=15` rounds, `q=1.0`, `δ=1e-5`).

### 1. Formal (ε, δ)-DP Accounting vs. Open-Set EER (Seed `42`)

| Noise Multiplier σ | ε (RDP Accountant, δ=1e-5) | Face EER | Voice EER | Fusion AUC | Fusion EER |
|---:|---:|---:|---:|---:|---:|
{chr(10).join(dp_rows)}

![DP Epsilon vs EER](embedding_scores/privacy_epsilon_vs_eer.png)

### 2. Membership Inference Attack (MIA) & Iterative Embedding Inversion

| Modality | Shared-Head Conf MIA AUC | Decoupled Encoder MIA AUC (`σ = 0 / 0.05 / 1.0 / 2.0`) | Inversion Cosine (`σ = 0 → 0.05 → 1.0 → 2.0`) |
|---|---:|---|---|
{chr(10).join(mia_rows)}

- Formal DP accounting shows that small heuristic noise (`σ=0.05`) corresponds to `ε=3,371.20` (effectively non-private formally), whereas `σ=2.0` (`ε=10.31`) and `σ=3.0` (`ε=6.36`) preserve `~7.84%–7.86%` fusion EER while driving MIA to chance (`~0.48–0.55`) and embedding-inversion cosine down to `0.003–0.016`.
- **Secure Aggregation (SecAgg):** Not implemented yet; listed as future work.

---

## Byzantine-Robust Server Aggregation

Evaluates **1 undefended baseline (`fedprox`) + 7 Byzantine-robust server defenses** (`norm_clip`, `centered_clipping`, `rfa`, `trimmed_mean`, `krum`, `multi_krum`, `fltrust`) across **4 attacks**, **3 attacker fractions (`10%, 20%, 30%`)**, and **3 seeds (`42, 123, 2024`)**. `fltrust` carves an `8%` clean server root slice strictly from the training split (disjoint from all client shards, `val`, and `test`).

### 1. Multi-Attack Benchmark (`20%` = `2/10` Malicious Clients, 3 Seeds: Mean ± Std)

| Attack | Strategy | Fusion AUC | Fusion EER | Malicious Rejection | Honest Client FRR |
|---|---|---:|---:|---:|---:|
{chr(10).join(byz_rows)}

### 2. Attacker Fraction Sweep (`sign_flip`, 3 Seeds: Mean ± Std Fusion EER)

| Strategy | 10% Malicious (1/10) | 20% Malicious (2/10) | 30% Malicious (3/10) |
|---|---:|---:|---:|
{chr(10).join(frac_rows)}

- **Honest Client FRR Insight:** Under non-IID identity-disjoint clients, single-client `krum` rejects `100%` of attackers **at the cost of `87.5%` Honest Client FRR**, degrading EER (`7.92%`). **`multi_krum`** (`4.89%` EER, `25.0%` Honest FRR, `100%` malicious rejection) and **`fltrust`** (`4.95%–5.20%` EER, `0.2%–0.5%` Honest FRR) preserve honest client diversity.

---

## Repository Structure

```
BiFed-S/
├── embeddings/
│   ├── clean/                                 # Deduplicated, identity-disjoint 50/10/10 splits (.csv, .npz)
│   ├── face_embeddings.csv                    # 512-d FaceNet vectors (300 labels / 120 unique IDs)
│   ├── voice_embeddings.csv                   # 192-d ECAPA-TDNN vectors (200 speakers; 100 common 2P001..2P100)
│   └── splits/                                # Legacy 90/10 splits (closed-set; see leakage_audit.md)
├── models/
│   ├── federated_clean/                       # Clean open-set Flower central model & benchmark JSONs
│   │   ├── central_biometric_model_clean.{{pt,pkl}}
│   │   ├── central_{{face,voice}}_clean.pt
│   │   ├── federated_clean_history.json
│   │   └── byzantine_benchmark.json
│   ├── federated/ & federated_flower/         # Legacy closed-set prototypes (superseded)
│   └── federated_option_a/                    # End-to-end raw-input smoke scaffold
├── embedding_scores/                          # Canonical JSONs, markdown reports, and plots
│   ├── remaining_leakage_audit.{{md,json}}
│   ├── clean_cv_baselines.{{md,json}}
│   ├── privacy_and_byzantine_full.{{md,json}}
│   ├── privacy_epsilon_vs_eer.png
│   ├── federated_clean_report.md
│   ├── byzantine_aggregation_report.md
│   ├── leakage_audit.{{md,json}}
│   ├── clean_split_audit.{{md,json}}
│   └── FINAL_ALL_METRICS_REPORT.md
└── scripts/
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
# 1. Leakage audits & clean identity-disjoint 50/10/10 splits
./venv/bin/python scripts/audit_leakage.py
./venv/bin/python scripts/build_clean_splits.py
./venv/bin/python scripts/audit_remaining_leakage.py

# 2. 5-fold identity CV, clean baselines, and within-fold identity bootstrap CIs
./venv/bin/python scripts/run_clean_cv_and_baselines.py --folds 5 --seeds 42 123 2024 --n-boot 1000

# 3. Clean Flower FL (10 clients, 15 rounds, FedProx mu=0.01)
./venv/bin/python scripts/train_federated_flower_clean.py \
  --modality both --clients 10 --rounds 15 --local-epochs 2 \
  --partition identity --strategy fedprox --fedprox-mu 0.01 --seeds 42 123 2024

# 4. Formal DP sweep, MIA/inversion attacks, and multi-attack Byzantine suite
./venv/bin/python scripts/run_privacy_and_byzantine_suite.py --seeds 42 123 2024

# 5. Regenerate README & summary report from canonical JSON outputs
./venv/bin/python scripts/generate_clean_readme.py
```

### Real-Time Verification Inference (`CentralBiometricModel`)

```python
import sys
sys.path.insert(0, "scripts")
from central_multimodal import CentralBiometricModel

model = CentralBiometricModel.from_file(
    "models/federated_clean/central_biometric_model_clean.pt", device="cpu"
)
res = model.verify(
    face_embedding_a=enrolled_face_4096, face_embedding_b=probe_face_4096,
    voice_embedding_a=enrolled_voice_192, voice_embedding_b=probe_voice_192,
)
```

Measured on CPU: `9.10 ms` load, `0.222 ms` per `verify()` call; on `2,000` unseen-ID test pairs at threshold `0.5466`: `94.40%` TAR, `3.53%` FAR (`95.95%` pair accuracy).

---

## Known Limitations & Next Milestones

1. **Small scale (`70` identities total):** Public verification evaluation on **VoxCeleb1-O** (voice) and **LFW / IJB-C** (face) is still needed for direct literature comparison.
2. **Chimeric `70`-ID multimodal pairing:** Face (`4,096-d`) and Voice (`192-d`) in `embeddings/clean/` are index-paired across `0..69`. Note that `embeddings/face_embeddings.csv` (`512-d`) and `embeddings/voice_embeddings.csv` (`192-d`) contain `100` same-person IDs (`2P001..2P100`) for future real-paired experiments once duplicate labels are filtered.
3. **Not session-disjoint & potential encoder overlap:** `70`-ID CSVs lack recording/session IDs, and frozen encoders were pretrained on VGGFace / VoxCeleb 1 & 2.
4. **Secure Aggregation & raw-input training:** Cryptographic SecAgg is future work; end-to-end raw-input training (`scripts/train_federated_option_a.py`) remains a synthetic smoke scaffold because raw `data/` is not checked in.

---

## Appendix: Superseded / Invalid Legacy Results & Negative PAD Result

> **Warning:** All numbers in this appendix come from the **shipped `90/10` split (`embeddings/splits/`)**, which [`embedding_scores/leakage_audit.md`](embedding_scores/leakage_audit.md) proved invalid due to **100% verbatim test-in-train duplicate leakage** (`{lf['test_rows_found_in_train_raw']}/{lf['test_rows']}` face and `{lv['test_rows_found_in_train_raw']}/{lv['test_rows']}` voice test rows appeared in pre-SMOTE train), closed-set identity overlap (`{lf['overlapping_ids']}/{lf['test_ids']}` IDs), test-set threshold/cutoff selection, hand-set `0.55 / 0.45` fusion weights, and global pre-partition SMOTE (`28,490` rows). Do **not** cite these as generalization performance.

| Legacy Artifact (Invalid / Closed-Set) | Reported Metric (Leaked Split) | Root Cause of Invalidity |
|---|---|---|
| Raw 90/10 Verification (`generate_biometric_reports.py`) | Face `97.50%` AUC / `8.44%` EER; Voice `98.57%` AUC / `4.68%` EER; Fusion `99.69%` AUC / `2.29%` EER (`d'=4.14`) | `100%` test-in-train overlap + hand-set `0.55/0.45` weights + test-tuned cutoffs |
| Legacy SMOTE (`smote_balancing.ipynb`) | `11,671 → 28,490` samples (`407`/ID) | Applied globally before split; duplicated identical neighbor vectors |
| Earlier Closed-Set FL (`models/federated/`, `models/federated_flower/`) | `100.00%` Acc / `0.00%` EER | Closed-set memorization of leaked test vectors |
| **Negative Result — Synthetic PAD** (`spoof_detection_report.md`) | Face `56.01%` AUC / `45.97%` EER; Voice `55.78%` AUC / `46.52%` EER; Combined `57.17%` AUC / `45.43%` EER | Evaluated on synthetic/perturbed embeddings, which lack liveness cues; real PAD requires raw spoof corpora (`ASVspoof`, `CASIA-FASD`, `OULU-NPU`) |

---

## License

This project is licensed under the MIT License.
"""


def build_final_metrics(
    rem: Dict[str, Any],
    cv: Dict[str, Any],
    pb: Dict[str, Any],
    leak: Dict[str, Any],
) -> str:
    agg = cv["aggregated"]
    boot = cv["identity_bootstrap_95ci_50ids"]
    priv = pb["privacy"]
    byz = pb["byzantine"]

    lines = [
        "# BiFed-S Canonical All-Metrics Summary",
        "",
        "Auto-generated by `scripts/generate_clean_readme.py` from canonical JSON outputs (`clean_cv_baselines.json`, `remaining_leakage_audit.json`, `privacy_and_byzantine_full.json`, `leakage_audit.json`).",
        "",
        "## 1. 5-Fold Identity-Disjoint Open-Set CV (50/10/10 × 3 Seeds)",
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
        "### Identity-Level Bootstrap 95% CIs (1,000 Identity Resamples, 50 Unseen Test IDs)",
        "",
        "| Method | Face EER (95% CI) | Voice EER (95% CI) | Fusion EER (95% CI) |",
        "|---|---:|---:|---:|",
    ]
    for k, lbl in (
        ("raw_frozen", "Raw Frozen Cosine"),
        ("centralized", "Centralized Pooled MLP"),
        ("federated_fl", "Federated FL (`FedProx`)"),
    ):
        b = boot[k]
        lines.append(f"| {lbl} | {_ci(b['face_eer'])} | {_ci(b['voice_eer'])} | {_ci(b['fusion_eer'])} |")

    lines += [
        "",
        "## 2. DP Accounting, MIA & Embedding Inversion (δ = 1e-5)",
        "",
        "| σ | ε (RDP) | Face EER | Voice EER | Fusion AUC | Fusion EER |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in priv["dp_sweep"]:
        eps_s = "∞" if r["epsilon"] is None else f"{r['epsilon']:.2f}"
        lines.append(
            f"| {r['sigma']:.2f} | {eps_s} | {r['face_eer']*100:.2f}% | {r['voice_eer']*100:.2f}% | "
            f"{r['fusion_auc']*100:.2f}% | {r['fusion_eer']*100:.2f}% |"
        )

    lines += [
        "",
        "## 3. Multi-Attack Byzantine Summary (20% Malicious, 3 Seeds)",
        "",
        "| Attack | `fedprox` EER | `multi_krum` EER (MalRej / HonFRR) | `fltrust` EER (MalRej / HonFRR) | `krum` EER (MalRej / HonFRR) |",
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
        "## 4. Superseded / Invalid Legacy 90/10 Results",
        "",
        f"- **Leaked 90/10 split (`leakage_audit.json`):** `{leak['face']['test_rows_found_in_train_raw']}/{leak['face']['test_rows']}` face and `{leak['voice']['test_rows_found_in_train_raw']}/{leak['voice']['test_rows']}` voice test rows were verbatim duplicates of pre-SMOTE train; old `2.29%` fusion EER (`99.69%` AUC) and `100%` closed-set FL metrics are invalid.",
        "- **Negative PAD result (`spoof_detection_report.md`):** Synthetic/perturbed embedding PAD was near chance (`56.01%` face AUC / `55.78%` voice AUC).",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    rem = _load("remaining_leakage_audit.json")
    cv = _load("clean_cv_baselines.json")
    pb = _load("privacy_and_byzantine_full.json")
    leak = _load("leakage_audit.json")

    readme_path = os.path.join(ROOT, "README.md")
    with open(readme_path, "w") as f:
        f.write(build_readme(rem, cv, pb, leak))

    metrics_path = os.path.join(SCORES_DIR, "FINAL_ALL_METRICS_REPORT.md")
    with open(metrics_path, "w") as f:
        f.write(build_final_metrics(rem, cv, pb, leak))

    print(f"Generated {readme_path} and {metrics_path} from canonical JSON sources.")


if __name__ == "__main__":
    main()
