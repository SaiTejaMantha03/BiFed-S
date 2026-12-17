# BiFed-S: Privacy-Preserving & Byzantine-Robust Federated Biometrics

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Flower](https://img.shields.io/badge/Federated-Flower%201.46-orange.svg)](#)

**BiFed-S** is a Flower-based federated multimodal biometric verification framework spanning:
1. **Primary Real Same-Person Paired Benchmark (`embeddings/clean_paired/`):** **`98` physical subjects** (`P001..P100` minus `P063, P071`) with true same-person `512-d` FaceNet + `192-d` ECAPA-TDNN embeddings and explicit session metadata (`F_S2/F_S4/F_S6` face, `V_S1/V_S2` voice).
2. **High-Dimensional Stress Benchmark (`embeddings/clean/`):** `70` identities with `4,096-d` VGG-Face `fc7` + `192-d` ECAPA-TDNN embeddings (explicitly marked as **chimeric index pairing** `0..69`).

Across **5 non-overlapping folds × 3 seeds**, Federated `FedProx + ArcFace` on the `98` real same-person subjects **outperforms Raw Frozen Cosine on all three streams** — reducing Voice EER from **`18.69%` → `14.67%`** (`21.5%` relative improvement), Face EER from **`0.41%` → `0.37%`**, and True Multimodal Fusion EER from **`0.28%` → `0.21%`** (`100.00%` AUC), while cutting Local-Only client EER by **`91.5%` (`2.47% → 0.21%`)**.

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

- **Forensic Contamination Cleaning (`scripts/build_clean_paired_splits.py`):** Merges session keys (`2P/4P/6P` face; `1P/2P` voice) by physical subject `P001..P100`, deduplicates exact/cross-session repeats (`2,999 → 2,917` face; `30,954 → 13,234` voice), and purges `124` contaminated cross-person voice vectors shared across `P034/P063` and `P071/P074` (dropping `P063` and `P071`, which held `0` exclusive voice clips).
- **Flower Federated Projection (`BiometricProjectionNet`):** Lightweight `LayerNorm` MLP (`512→256→128` or `4096→256→128` face, `192→192→128` voice) + `ArcFaceHead` trained with `FedProx` across `10` identity-disjoint clients (`15` rounds × `2` local epochs).
- **Privacy Protections & RDP Accounting (`scripts/dp_accountant.py`):** Decoupled local ArcFace heads (`FedPer`-style: `0` prototypes ever leave clients by construction) + L2 delta clipping + Gaussian LDP noise with exact Rényi DP $(\varepsilon, \delta)$ accounting, Membership Inference Attack (MIA), and iterative embedding-inversion audits.
- **Byzantine-Robust Server Aggregation (`scripts/byzantine_aggregation.py`):** `1` undefended baseline (`fedprox`) + `7` defenses (`norm_clip`, `centered_clipping`, `rfa`, `trimmed_mean`, `krum`, `multi_krum`, `fltrust`) benchmarked across `4` attacks, `3` attacker fractions (`10%, 20%, 30%`), and Honest Client FRR tracking.

---

## 1. Primary Benchmark: 98 Real Same-Person Paired Subjects (`512-d` Face + `192-d` Voice)

Evaluated across **5 non-overlapping `70 / 14 / 14` identity-disjoint folds** (`70` distinct unseen physical subjects total) × **3 seeds** (`42, 123, 2024`). Generated from [`embedding_scores/clean_paired_cv_baselines.json`](embedding_scores/clean_paired_cv_baselines.json).

### Cross-Fold Open-Set Test Results (Mean ± Std across Folds × Seeds)

| Method | Face AUC | Face EER | Voice AUC | Voice EER | True Fusion AUC | True Fusion EER |
|---|---:|---:|---:|---:|---:|---:|
| Raw Frozen Cosine (`512-d` / `192-d`) | 99.99% ± 0.02% | 0.41% ± 0.26% | 89.70% ± 2.52% | 18.69% ± 2.72% | 99.99% ± 0.01% | 0.28% ± 0.22% |
| Local-Only Client MLP (no FL, ~7 IDs/client) | 99.40% ± 0.32% | 3.66% ± 0.85% | 84.31% ± 1.66% | 23.66% ± 1.60% | 99.71% ± 0.19% | 2.47% ± 0.86% |
| Centralized Pooled MLP + ArcFace | 99.99% ± 0.02% | 0.33% ± 0.35% | 92.86% ± 0.81% | 14.80% ± 1.03% | 100.00% ± 0.01% | 0.20% ± 0.26% |
| Federated FL (`FedProx` MLP + ArcFace) | 99.99% ± 0.02% | 0.37% ± 0.32% | 92.98% ± 0.84% | 14.67% ± 1.09% | 100.00% ± 0.01% | 0.21% ± 0.18% |

### Identity-Level Bootstrap 95% CIs (`1,000` Identity Resamples across 70 Unseen Real Subjects)

| Method | Face EER (95% CI) | Voice EER (95% CI) | Fusion AUC (95% CI) | Fusion EER (95% CI) |
|---|---:|---:|---:|---:|
| Raw Frozen Cosine | 0.46% [0.12%, 0.93%] | 18.86% [16.48%, 21.38%] | 99.99% [99.97%, 100.00%] | 0.39% [0.07%, 0.84%] |
| Centralized Pooled MLP | 0.26% [0.05%, 0.59%] | 14.16% [12.34%, 16.16%] | 100.00% [99.99%, 100.00%] | 0.17% [0.00%, 0.37%] |
| Federated FL (`FedProx`) | 0.34% [0.09%, 0.66%] | 14.23% [12.16%, 16.50%] | 99.99% [99.97%, 100.00%] | 0.25% [0.05%, 0.57%] |

### Cross-Session Face Check & Near-Duplicate Leakage Audit (`embeddings/clean_paired/`)

- **Strict cross-session unseen-ID face verification** (`F_S2 / F_S4 / F_S6` genuine pairs across *different* sessions, `4,480` genuine / `13,440` impostor pairs): Federated FL achieves **`0.27%` EER** (`99.9988%` AUC, `d'=5.64`, `100.00%` TAR@FAR=1%, `99.62%` TAR@FAR=0.1%).
- **Near-duplicate check (`68 / 15 / 15` canonical split):** **`0` (`0.0%`)** cross-split pairs exceed `0.90` cosine in either Face or Voice:

| Modality | Comparison | Query Rows | NN Cos Mean | NN Cos Max | >= 0.90 Cos |
|---|---|---:|---:|---:|---:|
| Face | Test vs Train | 449 | 0.7570 | 0.8947 | 0 (0.0%) |
| Face | Val vs Train | 449 | 0.7118 | 0.8443 | 0 (0.0%) |
| Face | Test vs Val | 449 | 0.6509 | 0.8295 | 0 (0.0%) |
| Voice | Test vs Train | 2060 | 0.6332 | 0.8914 | 0 (0.0%) |
| Voice | Val vs Train | 1900 | 0.6339 | 0.8778 | 0 (0.0%) |
| Voice | Test vs Val | 2060 | 0.5781 | 0.8497 | 0 (0.0%) |

---

## 2. Privacy Accounting & Attacks (98-ID Real Paired)

Generated from [`embedding_scores/clean_paired_privacy_byzantine.json`](embedding_scores/clean_paired_privacy_byzantine.json) (`68/15/15` true paired split, `clip=1.0`, `T=15` rounds, `q=1.0`, `δ=1e-5`).

### Formal (ε, δ)-DP Accounting vs. Open-Set EER (Seed `42`)

| Noise Multiplier σ | ε (RDP Accountant, δ=1e-5) | Face EER | Voice EER | True Fusion AUC | True Fusion EER |
|---:|---:|---:|---:|---:|---:|
| 0.00 | ∞ (no DP) | 0.28% | 14.94% | 100.00% | 0.11% |
| 0.05 | 3371.20 | 0.04% | 15.72% | 100.00% | 0.04% |
| 0.20 | 277.95 | 0.02% | 19.22% | 100.00% | 0.04% |
| 0.50 | 65.43 | 0.04% | 26.12% | 100.00% | 0.06% |
| 1.00 | 24.99 | 0.06% | 26.28% | 100.00% | 0.06% |
| 2.00 | 10.31 | 0.04% | 28.01% | 100.00% | 0.06% |
| 3.00 | 6.36 | 0.34% | 27.94% | 100.00% | 0.31% |

![Clean Paired DP Epsilon vs EER](embedding_scores/clean_paired_privacy_epsilon_vs_eer.png)

### Membership Inference Attack (MIA) & Iterative Embedding Inversion

| Modality | Shared-Head Conf MIA AUC | Decoupled Encoder MIA AUC (`σ = 0 / 0.05 / 1.0 / 2.0`) | Inversion Cosine (`σ = 0 → 0.05 → 1.0 → 2.0`) |
|---|---:|---|---|
| Face | 0.984 | 0.585 / 0.541 / 0.471 / 0.457 | 0.772 → 0.063 → 0.004 → 0.067 |
| Voice | 0.771 | 0.637 / 0.548 / 0.521 / 0.554 | 0.705 → 0.036 → 0.012 → 0.002 |

- **Secure Aggregation (SecAgg):** Not implemented yet; listed as future work (noting the design tension between cryptographic sum-masking and individual-update inspection required by `Krum`/`FLTrust`).

---

## 3. Byzantine-Robust Aggregation (98-ID Real Paired)

Evaluates **1 undefended baseline (`fedprox`) + 7 Byzantine-robust defenses** across **4 attacks**, **3 attacker fractions (`10%, 20%, 30%`)**, and **3 seeds (`42, 123, 2024`)**. `fltrust` uses an `8%` clean server root slice strictly inside `train` (disjoint from client shards, `val`, and `test`).

### Multi-Attack Benchmark (`20%` = `2/10` Malicious Clients, 3 Seeds: Mean ± Std)

| Attack | Strategy | True Fusion AUC | True Fusion EER | Malicious Rejection | Honest Client FRR |
|---|---|---:|---:|---:|---:|
| `sign_flip` | `fedprox` | 100.00% ± 0.00% | 0.11% ± 0.03% | — | — |
| `sign_flip` | `norm_clip` | 100.00% ± 0.00% | 0.10% ± 0.08% | — | — |
| `sign_flip` | `centered_clipping` | 100.00% ± 0.00% | 0.13% ± 0.02% | — | — |
| `sign_flip` | `rfa` | 100.00% ± 0.00% | 0.12% ± 0.03% | — | — |
| `sign_flip` | `trimmed_mean` | 100.00% ± 0.00% | 0.09% ± 0.07% | — | — |
| `sign_flip` | `krum` | 99.98% ± 0.01% | 0.54% ± 0.36% | 100.0% | 87.5% |
| `sign_flip` | `multi_krum` | 100.00% ± 0.00% | 0.13% ± 0.03% | 100.0% | 25.0% |
| `sign_flip` | `fltrust` | 100.00% ± 0.00% | 0.07% ± 0.04% | 100.0% | 1.9% |
| `label_flip` | `fedprox` | 100.00% ± 0.00% | 0.27% ± 0.10% | — | — |
| `label_flip` | `norm_clip` | 100.00% ± 0.00% | 0.08% ± 0.03% | — | — |
| `label_flip` | `centered_clipping` | 100.00% ± 0.00% | 0.07% ± 0.02% | — | — |
| `label_flip` | `rfa` | 100.00% ± 0.00% | 0.10% ± 0.05% | — | — |
| `label_flip` | `trimmed_mean` | 100.00% ± 0.00% | 0.13% ± 0.09% | — | — |
| `label_flip` | `krum` | 99.98% ± 0.01% | 0.54% ± 0.36% | 100.0% | 87.5% |
| `label_flip` | `multi_krum` | 100.00% ± 0.00% | 0.13% ± 0.03% | 100.0% | 25.0% |
| `label_flip` | `fltrust` | 100.00% ± 0.00% | 0.08% ± 0.03% | 30.6% | 1.9% |
| `gaussian_poison` | `fedprox` | 100.00% ± 0.00% | 0.22% ± 0.04% | — | — |
| `gaussian_poison` | `norm_clip` | 100.00% ± 0.00% | 0.06% ± 0.01% | — | — |
| `gaussian_poison` | `centered_clipping` | 100.00% ± 0.00% | 0.04% ± 0.01% | — | — |
| `gaussian_poison` | `rfa` | 100.00% ± 0.00% | 0.05% ± 0.04% | — | — |
| `gaussian_poison` | `trimmed_mean` | 100.00% ± 0.00% | 0.09% ± 0.03% | — | — |
| `gaussian_poison` | `krum` | 99.98% ± 0.01% | 0.54% ± 0.36% | 100.0% | 87.5% |
| `gaussian_poison` | `multi_krum` | 100.00% ± 0.00% | 0.13% ± 0.03% | 100.0% | 25.0% |
| `gaussian_poison` | `fltrust` | 100.00% ± 0.00% | 0.07% ± 0.04% | 43.8% | 1.9% |
| `targeted_backdoor` | `fedprox` | 99.99% ± 0.00% | 0.48% ± 0.12% | — | — |
| `targeted_backdoor` | `norm_clip` | 100.00% ± 0.00% | 0.13% ± 0.06% | — | — |
| `targeted_backdoor` | `centered_clipping` | 100.00% ± 0.00% | 0.14% ± 0.10% | — | — |
| `targeted_backdoor` | `rfa` | 100.00% ± 0.00% | 0.19% ± 0.10% | — | — |
| `targeted_backdoor` | `trimmed_mean` | 100.00% ± 0.00% | 0.18% ± 0.07% | — | — |
| `targeted_backdoor` | `krum` | 99.98% ± 0.01% | 0.54% ± 0.36% | 100.0% | 87.5% |
| `targeted_backdoor` | `multi_krum` | 100.00% ± 0.00% | 0.13% ± 0.03% | 100.0% | 25.0% |
| `targeted_backdoor` | `fltrust` | 100.00% ± 0.00% | 0.07% ± 0.04% | 70.8% | 1.9% |

### Attacker Fraction Sweep (`sign_flip`, 3 Seeds: Mean ± Std True Fusion EER)

| Strategy | 10% Malicious (1/10) | 20% Malicious (2/10) | 30% Malicious (3/10) |
|---|---:|---:|---:|
| `fedprox` | 0.18% ± 0.06% | 0.11% ± 0.03% | 0.17% ± 0.01% |
| `norm_clip` | 0.08% ± 0.03% | 0.10% ± 0.08% | 0.06% ± 0.05% |
| `centered_clipping` | 0.07% ± 0.04% | 0.13% ± 0.02% | 0.10% ± 0.06% |
| `rfa` | 0.06% ± 0.04% | 0.12% ± 0.03% | 0.11% ± 0.02% |
| `trimmed_mean` | 0.11% ± 0.04% | 0.09% ± 0.07% | 0.14% ± 0.14% |
| `krum` | 0.53% ± 0.28% | 0.54% ± 0.36% | 0.54% ± 0.35% |
| `multi_krum` | 0.18% ± 0.03% | 0.13% ± 0.03% | 0.13% ± 0.04% |
| `fltrust` | 0.10% ± 0.05% | 0.07% ± 0.04% | 0.08% ± 0.03% |

- **Honest Client FRR Finding:** Even under real same-person client shards, single-client `krum` rejects `100%` of attackers at **`87.5%` Honest Client FRR** (`0.54%` EER), whereas **`fltrust`** maintains **`0.07%–0.08%` EER** with only **`1.9%` Honest Client FRR** and **`multi_krum`** achieves **`0.13%` EER** (`25.0%` Honest FRR).

---

## 4. Secondary Stress Benchmark: High-Dimensional 4,096-d VGG-Face + 192-d Voice (70 Chimeric IDs)

> **Scope Note:** In `embeddings/clean/`, the `4,096-d` VGG-Face embeddings and `192-d` ECAPA-TDNN embeddings originate from unlinked source corpora paired only by integer index `0..69` (**chimeric pairing**). On `50` training IDs, raw frozen cosine outperforms the learned MLP (`3.12%` raw vs. `4.22%` FL EER), demonstrating **`32x` face dimensionality compression (`4,096-d → 128-d`)**, **`58%` EER gain over isolated local clients (`10.07% → 4.22%`)**, and DP/Byzantine resilience in a harder `4,096-d` regime.

### 5-Fold Identity CV (`50 / 10 / 10`, 50 Unseen IDs × 3 Seeds)

| Method | Face AUC | Face EER | Voice AUC | Voice EER | Fusion AUC (Chimeric) | Fusion EER (Chimeric) |
|---|---:|---:|---:|---:|---:|---:|
| Raw Frozen Cosine (`4096-d` / `192-d`) | 97.26% ± 1.09% | 8.58% ± 2.52% | 98.02% ± 1.34% | 6.14% ± 2.48% | 99.56% ± 0.09% | 3.12% ± 0.51% |
| Local-Only Client MLP (no FL, ~5 IDs/client) | 87.64% ± 2.04% | 20.52% ± 2.00% | 93.25% ± 1.58% | 14.01% ± 2.02% | 96.46% ± 1.21% | 10.07% ± 1.90% |
| Centralized Pooled MLP + ArcFace | 95.31% ± 1.44% | 11.42% ± 2.01% | 97.13% ± 0.96% | 8.36% ± 1.62% | 99.18% ± 0.37% | 4.25% ± 0.89% |
| Federated FL (`FedProx` MLP + ArcFace) | 95.67% ± 1.37% | 10.88% ± 1.77% | 97.13% ± 1.10% | 8.23% ± 1.95% | 99.19% ± 0.29% | 4.22% ± 0.65% |

### Identity-Level Bootstrap 95% CIs (`1,000` Resamples, 50 Unseen IDs)

| Method | Face EER (95% CI) | Voice EER (95% CI) | Fusion AUC (95% CI) | Fusion EER (95% CI) |
|---|---:|---:|---:|---:|
| Raw Frozen Cosine | 8.50% [6.12%, 10.90%] | 5.38% [3.26%, 7.53%] | 99.44% [98.82%, 99.84%] | 3.28% [1.78%, 5.09%] |
| Centralized Pooled MLP | 11.55% [8.79%, 14.48%] | 7.86% [5.76%, 10.06%] | 99.23% [98.63%, 99.68%] | 4.12% [2.57%, 5.75%] |
| Federated FL (`FedProx`) | 11.65% [9.17%, 14.50%] | 7.70% [5.42%, 10.04%] | 99.02% [98.24%, 99.60%] | 4.62% [2.97%, 6.63%] |

*Fixed `50/10/10` single-split Flower FL metrics (`embedding_scores/federated_clean_report.md`): Face `95.17% ± 0.64%` AUC / `11.53% ± 1.13%` EER, Voice `96.81% ± 0.32%` AUC / `8.50% ± 0.59%` EER, Chimeric Fusion `98.60% ± 0.27%` AUC / `5.45% ± 0.65%` EER.*

### Cross-Split Near-Duplicates, Zero-SMOTE & Provenance (`embeddings/clean/`)

| Modality | Comparison | Query Rows | NN Cos Mean | NN Cos Max | >= 0.95 Cos |
|---|---|---:|---:|---:|---:|
| Face | Test vs Train | 1026 | 0.4947 | 0.6890 | 0 (0.0%) |
| Face | Val vs Train | 650 | 0.4484 | 0.7436 | 0 (0.0%) |
| Face | Test vs Val | 1026 | 0.3680 | 0.5654 | 0 (0.0%) |
| Voice | Test vs Train | 607 | 0.4790 | 0.6680 | 0 (0.0%) |
| Voice | Val vs Train | 431 | 0.4455 | 0.6818 | 0 (0.0%) |
| Voice | Test vs Val | 607 | 0.3595 | 0.5459 | 0 (0.0%) |

| Modality | `is_synthetic` Absent | Clean ⊂ Raw Real (`cos >= 0.9999`) | Novel SMOTE Rows in Clean | Status |
|---|---|---|---:|---|
| Face | True | True | 0 | PASS |
| Voice | True | True | 0 | PASS |

### Privacy Accounting, MIA/Inversion & Byzantine Matrix (`4,096-d` Chimeric Split)

| Noise Multiplier σ | ε (RDP Accountant, δ=1e-5) | Face EER | Voice EER | Fusion AUC | Fusion EER |
|---:|---:|---:|---:|---:|---:|
| 0.00 | ∞ (no DP) | 11.28% | 10.56% | 98.44% | 5.69% |
| 0.05 | 3371.20 | 15.82% | 10.98% | 97.79% | 6.78% |
| 0.20 | 277.95 | 15.83% | 10.58% | 97.78% | 6.81% |
| 0.50 | 65.43 | 16.39% | 11.13% | 97.56% | 7.35% |
| 1.00 | 24.99 | 17.86% | 12.00% | 97.35% | 7.97% |
| 2.00 | 10.31 | 17.50% | 12.46% | 97.38% | 7.84% |
| 3.00 | 6.36 | 17.29% | 12.96% | 97.29% | 7.86% |

![DP Epsilon vs EER](embedding_scores/privacy_epsilon_vs_eer.png)

| Modality | Shared-Head Conf MIA AUC | Decoupled Encoder MIA AUC (`σ = 0 / 0.05 / 1.0 / 2.0`) | Inversion Cosine (`σ = 0 → 0.05 → 1.0 → 2.0`) |
|---|---:|---|---|
| Face | 0.889 | 0.743 / 0.471 / 0.484 / 0.483 | 0.378 → 0.016 → 0.012 → 0.003 |
| Voice | 0.923 | 0.698 / 0.553 / 0.547 / 0.551 | 0.846 → 0.155 → 0.077 → 0.016 |

| Attack | Strategy | Fusion AUC | Fusion EER | Malicious Rejection | Honest Client FRR |
|---|---|---:|---:|---:|---:|
| `sign_flip` | `fedprox` | 97.19% ± 0.24% | 8.08% ± 0.38% | — | — |
| `sign_flip` | `norm_clip` | 98.22% ± 0.23% | 6.03% ± 0.52% | — | — |
| `sign_flip` | `centered_clipping` | 98.30% ± 0.13% | 5.89% ± 0.24% | — | — |
| `sign_flip` | `rfa` | 98.27% ± 0.19% | 5.91% ± 0.27% | — | — |
| `sign_flip` | `trimmed_mean` | 97.95% ± 0.42% | 6.41% ± 0.71% | — | — |
| `sign_flip` | `krum` | 97.58% ± 0.38% | 7.92% ± 1.10% | 100.0% | 87.5% |
| `sign_flip` | `multi_krum` | 98.79% ± 0.09% | 4.89% ± 0.49% | 100.0% | 25.0% |
| `sign_flip` | `fltrust` | 98.77% ± 0.07% | 5.06% ± 0.21% | 100.0% | 0.5% |
| `label_flip` | `fedprox` | 97.94% ± 0.12% | 6.34% ± 0.31% | — | — |
| `label_flip` | `norm_clip` | 98.45% ± 0.23% | 5.59% ± 0.36% | — | — |
| `label_flip` | `centered_clipping` | 98.46% ± 0.18% | 5.53% ± 0.34% | — | — |
| `label_flip` | `rfa` | 98.60% ± 0.07% | 5.28% ± 0.11% | — | — |
| `label_flip` | `trimmed_mean` | 98.30% ± 0.10% | 5.87% ± 0.28% | — | — |
| `label_flip` | `krum` | 97.58% ± 0.38% | 7.92% ± 1.10% | 100.0% | 87.5% |
| `label_flip` | `multi_krum` | 98.79% ± 0.09% | 4.89% ± 0.49% | 100.0% | 25.0% |
| `label_flip` | `fltrust` | 98.77% ± 0.19% | 4.95% ± 0.44% | 38.2% | 0.2% |
| `gaussian_poison` | `fedprox` | 98.03% ± 0.29% | 6.44% ± 0.86% | — | — |
| `gaussian_poison` | `norm_clip` | 98.80% ± 0.15% | 4.94% ± 0.59% | — | — |
| `gaussian_poison` | `centered_clipping` | 98.89% ± 0.12% | 4.94% ± 0.44% | — | — |
| `gaussian_poison` | `rfa` | 98.81% ± 0.06% | 5.15% ± 0.21% | — | — |
| `gaussian_poison` | `trimmed_mean` | 98.81% ± 0.13% | 4.96% ± 0.62% | — | — |
| `gaussian_poison` | `krum` | 97.58% ± 0.38% | 7.92% ± 1.10% | 100.0% | 87.5% |
| `gaussian_poison` | `multi_krum` | 98.79% ± 0.09% | 4.89% ± 0.49% | 100.0% | 25.0% |
| `gaussian_poison` | `fltrust` | 98.77% ± 0.07% | 5.05% ± 0.18% | 54.9% | 0.5% |
| `targeted_backdoor` | `fedprox` | 98.03% ± 0.17% | 7.18% ± 0.71% | — | — |
| `targeted_backdoor` | `norm_clip` | 97.99% ± 0.54% | 6.73% ± 1.12% | — | — |
| `targeted_backdoor` | `centered_clipping` | 98.11% ± 0.39% | 6.48% ± 0.80% | — | — |
| `targeted_backdoor` | `rfa` | 97.99% ± 0.44% | 6.83% ± 0.95% | — | — |
| `targeted_backdoor` | `trimmed_mean` | 98.02% ± 0.57% | 6.46% ± 0.80% | — | — |
| `targeted_backdoor` | `krum` | 97.58% ± 0.38% | 7.92% ± 1.10% | 100.0% | 87.5% |
| `targeted_backdoor` | `multi_krum` | 98.79% ± 0.09% | 4.89% ± 0.49% | 100.0% | 25.0% |
| `targeted_backdoor` | `fltrust` | 98.75% ± 0.04% | 5.20% ± 0.11% | 52.1% | 0.2% |

| Strategy | 10% Malicious (1/10) | 20% Malicious (2/10) | 30% Malicious (3/10) |
|---|---:|---:|---:|
| `fedprox` | 7.54% ± 0.30% | 8.08% ± 0.38% | 6.86% ± 1.35% |
| `norm_clip` | 6.09% ± 0.68% | 6.03% ± 0.52% | 5.65% ± 0.77% |
| `centered_clipping` | 5.95% ± 0.66% | 5.89% ± 0.24% | 5.72% ± 0.27% |
| `rfa` | 6.02% ± 0.78% | 5.91% ± 0.27% | 5.82% ± 0.28% |
| `trimmed_mean` | 5.87% ± 1.09% | 6.41% ± 0.71% | 6.17% ± 0.14% |
| `krum` | 7.47% ± 1.86% | 7.92% ± 1.10% | 8.11% ± 0.79% |
| `multi_krum` | 5.10% ± 0.46% | 4.89% ± 0.49% | 5.36% ± 0.56% |
| `fltrust` | 5.15% ± 0.15% | 5.06% ± 0.21% | 5.60% ± 0.58% |

---

## Repository Structure

```
BiFed-S/
├── embeddings/
│   ├── clean_paired/                          # Primary: 98 real same-person paired IDs (512-d FaceNet + 192-d ECAPA)
│   ├── clean/                                 # Secondary: deduplicated 70 chimeric IDs (4096-d VGG-Face + 192-d ECAPA)
│   ├── face_embeddings.{npz,csv}             # 2,999 FaceNet vectors across 3 sessions (2P/4P/6P, 100 subjects)
│   ├── voice_embeddings.{npz,csv}            # 30,954 ECAPA-TDNN vectors across 2 sessions (1P/2P, 100 subjects)
│   └── splits/                                # Legacy 90/10 splits (closed-set; see leakage_audit.md)
├── models/
│   ├── federated_clean_paired/                # Canonical 98-ID real-paired central model (.pt/.pkl) + export_summary.json
│   ├── federated_clean/                       # Clean 70-ID (4096-d) Flower central model & benchmark JSONs
│   ├── federated/ & federated_flower/         # Legacy closed-set prototypes (superseded)
│   └── federated_option_a/                    # End-to-end raw-input smoke scaffold
├── embedding_scores/                          # Canonical JSONs, markdown reports, and plots
│   ├── clean_paired_audit.{md,json}
│   ├── clean_paired_cv_baselines.{md,json}
│   ├── clean_paired_privacy_byzantine.{md,json}
│   ├── clean_paired_privacy_epsilon_vs_eer.png
│   ├── remaining_leakage_audit.{md,json}
│   ├── clean_cv_baselines.{md,json}
│   ├── privacy_and_byzantine_full.{md,json}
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
2. **Voice cross-session repeat sparsity:** In `voice_embeddings.npz`, deduplicating exact/cross-session repeats revealed only `8/100` subjects with unique recordings across both `V_S1` and `V_S2` (`14,855` cross-session rows were exact copies); `Face` retained true multi-session unseen-ID verification (`0.27%` EER across `F_S2/F_S4/F_S6`).
3. **Secure Aggregation & raw-input training:** Cryptographic SecAgg is future work (and requires care alongside Byzantine update filtering); raw-image/audio end-to-end training (`scripts/train_federated_option_a.py`) remains a smoke scaffold because raw `data/` media is not checked in.

---

## Appendix: Superseded / Invalid Legacy Results & Negative PAD Result

> **Warning:** All numbers in this appendix come from the **shipped `90/10` split (`embeddings/splits/`)**, which [`embedding_scores/leakage_audit.md`](embedding_scores/leakage_audit.md) proved invalid due to **100% verbatim test-in-train duplicate leakage** (`1297/1297` face and `1297/1297` voice test rows appeared in pre-SMOTE train), closed-set identity overlap (`68/68` IDs), test-set threshold/cutoff selection, hand-set `0.55 / 0.45` fusion weights, and global pre-partition SMOTE (`28,490` rows). Do **not** cite these as generalization performance.

| Legacy Artifact (Invalid / Closed-Set) | Reported Metric (Leaked Split) | Root Cause of Invalidity |
|---|---|---|
| Raw 90/10 Verification (`generate_biometric_reports.py`) | Face `97.50%` AUC / `8.44%` EER; Voice `98.57%` AUC / `4.68%` EER; Fusion `99.69%` AUC / `2.29%` EER (`d'=4.14`) | `100%` test-in-train overlap + hand-set `0.55/0.45` weights + test-tuned cutoffs |
| Legacy SMOTE (`smote_balancing.ipynb`) | `11,671 → 28,490` samples (`407`/ID) | Applied after 90/10 train/test split on pooled train (before FL client partitioning); duplicated pre-existing neighbor vectors |
| Earlier Closed-Set FL (`models/federated/`, `models/federated_flower/`) | `100.00%` Acc / `0.00%` EER | Closed-set memorization of leaked test vectors |
| **Negative Result — Synthetic PAD** (`spoof_detection_report.md`) | Face `56.01%` AUC / `45.97%` EER; Voice `55.78%` AUC / `46.52%` EER; Combined `57.17%` AUC / `45.43%` EER | Evaluated on synthetic/perturbed embeddings, which lack liveness cues; real PAD requires raw spoof corpora (`ASVspoof`, `CASIA-FASD`, `OULU-NPU`) |

---

## License

This project is licensed under the MIT License.
