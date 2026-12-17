# BiFed-S: Privacy-Preserving & Byzantine-Robust Federated Biometrics

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Flower](https://img.shields.io/badge/Federated-Flower%201.46-orange.svg)](#)

**BiFed-S** is a Flower-based federated biometric verification framework operating over deep facial (`4,096-d` VGG-Face `fc7`) and vocal (`192-d` SpeechBrain ECAPA-TDNN) embeddings. It provides leakage-free identity-disjoint open-set evaluation, decoupled local ArcFace heads (`FedPer`-style), formal $(\varepsilon, \delta)$-DP accounting, empirical membership-inference and embedding-inversion audits, and plug-and-play Byzantine-robust server aggregation (`1` undefended `fedprox` baseline + `7` defenses).

> **Important Scope & Chimeric Pairing Notice:** In the `70`-identity clean benchmark splits (`embeddings/clean/`), the `4,096-d` face embeddings and `192-d` voice embeddings come from separate source corpora paired by integer label `0..69` (**chimeric / synthetic pairing**). Multimodal fusion results on this `70`-ID split serve as a **methodology demonstration**, not a claim over true same-person audiovisual recordings. Additionally, on `50` training identities, a lightweight federated MLP does **not** outperform raw frozen backbones (`3.12%` raw vs. `4.22%` FL EER); the contribution of the federated projection layer is **`32x` face dimensionality compression (`4,096-d → 128-d`)**, a **`58%` EER reduction over isolated local-only clients (`10.07% → 4.22%`) without sharing raw biometrics**, and formal privacy/Byzantine defenses.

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
- **Privacy Protections & RDP Accounting (`scripts/dp_accountant.py`):** Decoupled local ArcFace heads (guarantees `0` prototype columns leave clients by construction) + L2 delta clipping + Gaussian LDP noise with exact Rényi DP $(\varepsilon, \delta)$ accounting, Membership Inference Attack (MIA), and iterative embedding-inversion evaluation.
- **Byzantine-Robust Server Aggregation (`scripts/byzantine_aggregation.py`):** `ByzantineRobustStrategy(FedProx)` supports `norm_clip`, `centered_clipping`, `rfa` (Weiszfeld geometric median), `trimmed_mean`, `krum`, `multi_krum`, and `fltrust` (using an `8%` clean training-only root shard disjoint from client shards and `val`/`test`).

---

## Clean Open-Set Verification (5-Fold Identity CV & Baselines)

Evaluated across **5 non-overlapping `50/10/10` identity-disjoint folds** (`50` distinct unseen test identities total) × **3 seeds** (`42, 123, 2024`), `10` identity-disjoint clients, `15` rounds × `2` local epochs (`FedProx mu=0.01`). Generated from [`embedding_scores/clean_cv_baselines.json`](embedding_scores/clean_cv_baselines.json).

### 1. Cross-Fold Open-Set Test Results (Mean ± Std across Folds × Seeds)

| Method | Face AUC | Face EER | Voice AUC | Voice EER | Fusion AUC (Chimeric) | Fusion EER (Chimeric) |
|---|---:|---:|---:|---:|---:|---:|
| Raw Frozen Cosine (`4096-d` / `192-d`) | 97.26% ± 1.09% | 8.58% ± 2.52% | 98.02% ± 1.34% | 6.14% ± 2.48% | 99.56% ± 0.09% | 3.12% ± 0.51% |
| Local-Only Client MLP (no FL, ~5 IDs/client) | 87.64% ± 2.04% | 20.52% ± 2.00% | 93.25% ± 1.58% | 14.01% ± 2.02% | 96.46% ± 1.21% | 10.07% ± 1.90% |
| Centralized Pooled MLP + ArcFace | 95.31% ± 1.44% | 11.42% ± 2.01% | 97.13% ± 0.96% | 8.36% ± 1.62% | 99.18% ± 0.37% | 4.25% ± 0.89% |
| Federated FL (`FedProx` MLP + ArcFace) | 95.67% ± 1.37% | 10.88% ± 1.77% | 97.13% ± 1.10% | 8.23% ± 1.95% | 99.19% ± 0.29% | 4.22% ± 0.65% |

### 2. Identity-Level Bootstrap 95% CIs (`1,000` Identity Resamples within Folds across 50 Unseen Test IDs)

| Method | Face EER (95% CI) | Voice EER (95% CI) | Fusion AUC (95% CI) | Fusion EER (95% CI) |
|---|---:|---:|---:|---:|
| Raw Frozen Cosine | 8.50% [6.12%, 10.90%] | 5.38% [3.26%, 7.53%] | 99.44% [98.82%, 99.84%] | 3.28% [1.78%, 5.09%] |
| Centralized Pooled MLP | 11.55% [8.79%, 14.48%] | 7.86% [5.76%, 10.06%] | 99.23% [98.63%, 99.68%] | 4.12% [2.57%, 5.75%] |
| Federated FL (`FedProx`) | 11.65% [9.17%, 14.50%] | 7.70% [5.42%, 10.04%] | 99.02% [98.24%, 99.60%] | 4.62% [2.97%, 6.63%] |

*Single fixed `50/10/10` split (`embeddings/clean/`, seed `42, 123, 2024`) Flower FL results in [`embedding_scores/federated_clean_report.md`](embedding_scores/federated_clean_report.md): Face `95.17% ± 0.64%` AUC / `11.53% ± 1.13%` EER, Voice `96.81% ± 0.32%` AUC / `8.50% ± 0.59%` EER, Chimeric Fusion `98.60% ± 0.27%` AUC / `5.45% ± 0.65%` EER.*

---

## Leakage & Provenance Audits

Generated from [`scripts/audit_remaining_leakage.py`](scripts/audit_remaining_leakage.py) → [`embedding_scores/remaining_leakage_audit.json`](embedding_scores/remaining_leakage_audit.json).

### 1. Cross-Split Near-Duplicate Check (`embeddings/clean/`)

| Modality | Comparison | Query Rows | NN Cos Mean | NN Cos Max | >= 0.95 Cos |
|---|---|---:|---:|---:|---:|
| Face | Test vs Train | 1026 | 0.4947 | 0.6890 | 0 (0.0%) |
| Face | Val vs Train | 650 | 0.4484 | 0.7436 | 0 (0.0%) |
| Face | Test vs Val | 1026 | 0.3680 | 0.5654 | 0 (0.0%) |
| Voice | Test vs Train | 607 | 0.4790 | 0.6680 | 0 (0.0%) |
| Voice | Val vs Train | 431 | 0.4455 | 0.6818 | 0 (0.0%) |
| Voice | Test vs Val | 607 | 0.3595 | 0.5459 | 0 (0.0%) |

### 2. Zero-SMOTE & 512-d Group-Isolation Verification

| Modality | `is_synthetic` Absent | Clean ⊂ Raw Real (`cos >= 0.9999`) | Novel SMOTE Rows in Clean | Status |
|---|---|---|---:|---|
| Face | True | True | 0 | PASS |
| Voice | True | True | 0 | PASS |

- **512-d label-group isolation:** `embeddings/face_embeddings.csv` contains `8` multi-label duplicate groups across `300` labels (`120` unique IDs). `embeddings/clean/` uses `4096-d` embeddings (`clean_split_uses_512d=False`), so none of those groups enter the clean FL pipeline.
- **Session-disjointness & frozen-encoder caveats:** The `70`-ID CSVs carry no recording/session IDs (`Face=['identity']`, `Voice=['identity', 'source_file']`), so `embeddings/clean/` is **identity-disjoint** and near-duplicate-free (`0` pairs `>= 0.90` cosine), **not guaranteed session-disjoint**. Furthermore, because original subject names are absent, pretraining overlap with ECAPA-TDNN (`VoxCeleb 1 & 2`) or VGG-Face (`VGGFace`) cannot be ruled out.

---

## Privacy Accounting & Empirical Attacks

Generated from [`scripts/run_privacy_and_byzantine_suite.py`](scripts/run_privacy_and_byzantine_suite.py) → [`embedding_scores/privacy_and_byzantine_full.json`](embedding_scores/privacy_and_byzantine_full.json). Uses **Decoupled Local ArcFace Heads (`FedPer`)** (guaranteeing **by construction** that `head.weight` prototypes never leave clients) + L2 delta clipping (`clip=1.0`) + Gaussian noise (`T=15` rounds, `q=1.0`, `δ=1e-5`).

### 1. Formal (ε, δ)-DP Accounting vs. Open-Set EER (Seed `42`)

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

### 2. Membership Inference Attack (MIA) & Iterative Embedding Inversion

| Modality | Shared-Head Conf MIA AUC | Decoupled Encoder MIA AUC (`σ = 0 / 0.05 / 1.0 / 2.0`) | Inversion Cosine (`σ = 0 → 0.05 → 1.0 → 2.0`) |
|---|---:|---|---|
| Face | 0.889 | 0.743 / 0.471 / 0.484 / 0.483 | 0.378 → 0.016 → 0.012 → 0.003 |
| Voice | 0.923 | 0.698 / 0.553 / 0.547 / 0.551 | 0.846 → 0.155 → 0.077 → 0.016 |

- Formal DP accounting shows that small heuristic noise (`σ=0.05`) corresponds to `ε=3,371.20` (effectively non-private formally), whereas `σ=2.0` (`ε=10.31`) and `σ=3.0` (`ε=6.36`) preserve `~7.84%–7.86%` fusion EER while driving MIA to chance (`~0.48–0.55`) and embedding-inversion cosine down to `0.003–0.016`.
- **Secure Aggregation (SecAgg):** Not implemented yet; listed as future work.

---

## Byzantine-Robust Server Aggregation

Evaluates **1 undefended baseline (`fedprox`) + 7 Byzantine-robust server defenses** (`norm_clip`, `centered_clipping`, `rfa`, `trimmed_mean`, `krum`, `multi_krum`, `fltrust`) across **4 attacks**, **3 attacker fractions (`10%, 20%, 30%`)**, and **3 seeds (`42, 123, 2024`)**. `fltrust` carves an `8%` clean server root slice strictly from the training split (disjoint from all client shards, `val`, and `test`).

### 1. Multi-Attack Benchmark (`20%` = `2/10` Malicious Clients, 3 Seeds: Mean ± Std)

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

### 2. Attacker Fraction Sweep (`sign_flip`, 3 Seeds: Mean ± Std Fusion EER)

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
│   │   ├── central_biometric_model_clean.{pt,pkl}
│   │   ├── central_{face,voice}_clean.pt
│   │   ├── federated_clean_history.json
│   │   └── byzantine_benchmark.json
│   ├── federated/ & federated_flower/         # Legacy closed-set prototypes (superseded)
│   └── federated_option_a/                    # End-to-end raw-input smoke scaffold
├── embedding_scores/                          # Canonical JSONs, markdown reports, and plots
│   ├── remaining_leakage_audit.{md,json}
│   ├── clean_cv_baselines.{md,json}
│   ├── privacy_and_byzantine_full.{md,json}
│   ├── privacy_epsilon_vs_eer.png
│   ├── federated_clean_report.md
│   ├── byzantine_aggregation_report.md
│   ├── leakage_audit.{md,json}
│   ├── clean_split_audit.{md,json}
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
./venv/bin/python scripts/train_federated_flower_clean.py   --modality both --clients 10 --rounds 15 --local-epochs 2   --partition identity --strategy fedprox --fedprox-mu 0.01 --seeds 42 123 2024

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

> **Warning:** All numbers in this appendix come from the **shipped `90/10` split (`embeddings/splits/`)**, which [`embedding_scores/leakage_audit.md`](embedding_scores/leakage_audit.md) proved invalid due to **100% verbatim test-in-train duplicate leakage** (`1297/1297` face and `1297/1297` voice test rows appeared in pre-SMOTE train), closed-set identity overlap (`68/68` IDs), test-set threshold/cutoff selection, hand-set `0.55 / 0.45` fusion weights, and global pre-partition SMOTE (`28,490` rows). Do **not** cite these as generalization performance.

| Legacy Artifact (Invalid / Closed-Set) | Reported Metric (Leaked Split) | Root Cause of Invalidity |
|---|---|---|
| Raw 90/10 Verification (`generate_biometric_reports.py`) | Face `97.50%` AUC / `8.44%` EER; Voice `98.57%` AUC / `4.68%` EER; Fusion `99.69%` AUC / `2.29%` EER (`d'=4.14`) | `100%` test-in-train overlap + hand-set `0.55/0.45` weights + test-tuned cutoffs |
| Legacy SMOTE (`smote_balancing.ipynb`) | `11,671 → 28,490` samples (`407`/ID) | Applied globally before split; duplicated identical neighbor vectors |
| Earlier Closed-Set FL (`models/federated/`, `models/federated_flower/`) | `100.00%` Acc / `0.00%` EER | Closed-set memorization of leaked test vectors |
| **Negative Result — Synthetic PAD** (`spoof_detection_report.md`) | Face `56.01%` AUC / `45.97%` EER; Voice `55.78%` AUC / `46.52%` EER; Combined `57.17%` AUC / `45.43%` EER | Evaluated on synthetic/perturbed embeddings, which lack liveness cues; real PAD requires raw spoof corpora (`ASVspoof`, `CASIA-FASD`, `OULU-NPU`) |

---

## License

This project is licensed under the MIT License.
