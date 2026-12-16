# BiFed-S Leakage-Free Flower Federated Learning Report

> Replaces the earlier leaked-split report (`federated_flower_report.md`, marked invalid).

## Protocol

- **Data:** deduplicated unique embeddings; identity-disjoint train/val/test split.
- **Train IDs (50), Val IDs (10, unseen), Test IDs (10, unseen):** see `embedding_scores/clean_split_audit.md`.
- **SMOTE:** removed. Clients use class-weighted cross-entropy on their local shards only.
- **Client partitioning:** identity-disjoint (each client owns whole training identities)`;
  Dirichlet/IID also supported via `--partition`.
- **Model selection:** best round selected on **validation** open-set verification metrics only.
- **Thresholds & fusion:** calibrated on validation only; test evaluated once at the end.
- **Rounds / local epochs / clients:** 15 / 2 / 10
- **Strategy:** fedprox (FedProx mu=0.01)
- **Seeds:** 42, 123, 2024

## Validation (used for selection/calibration) and Test (single-touch) Results

Metrics are open-set verification on unseen identities; values are mean +/- std across seeds.

| Stream / Method | Split | ROC-AUC | EER | TAR@FAR=1% | TAR@FAR=0.1% | d' |
|---|---|---:|---:|---:|---:|---:|
| Face Raw Frozen | val | 96.10% | 11.75% | 73.54% | 62.86% | 2.34 |
| Face Raw Frozen | test | 97.12% | 8.78% | 50.06% | 34.74% | 2.60 |
| Face Centralized Baseline | val | 95.99% ± 1.20% | 10.76% ± 1.56% | 64.49% ± 4.25% | 41.82% ± 5.34% | 2.63 ± 0.21 |
| Face Centralized Baseline | test | 95.07% ± 0.76% | 11.78% ± 0.52% | 47.09% ± 5.15% | 29.25% ± 4.79% | 2.52 ± 0.15 |
| Face Flower FL | val | 96.29% ± 0.48% | 10.66% ± 0.53% | 65.65% ± 2.75% | 45.47% ± 4.01% | 2.60 ± 0.09 |
| Face Flower FL | test | 95.17% ± 0.64% | 11.53% ± 1.13% | 37.47% ± 1.15% | 21.42% ± 2.15% | 2.52 ± 0.18 |
| Voice Raw Frozen | val | 99.68% | 2.19% | 96.66% | 87.42% | 4.31 |
| Voice Raw Frozen | test | 97.97% | 5.91% | 74.48% | 36.10% | 3.39 |
| Voice Centralized Baseline | val | 99.25% ± 0.06% | 3.77% ± 0.16% | 88.84% ± 2.06% | 66.98% ± 7.42% | 3.82 ± 0.05 |
| Voice Centralized Baseline | test | 96.79% ± 0.04% | 8.30% ± 0.58% | 58.32% ± 4.77% | 23.25% ± 6.28% | 2.94 ± 0.08 |
| Voice Flower FL | val | 99.04% ± 0.07% | 4.51% ± 0.26% | 86.91% ± 1.04% | 72.11% ± 2.19% | 3.59 ± 0.03 |
| Voice Flower FL | test | 96.81% ± 0.32% | 8.50% ± 0.59% | 60.15% ± 3.54% | 25.11% ± 6.66% | 2.88 ± 0.13 |
| Multimodal Centralized Fusion | val | 99.82% ± 0.04% | 1.99% ± 0.35% | 96.36% ± 1.06% | 87.07% ± 4.22% | 4.51 ± 0.07 |
| Multimodal Centralized Fusion | test | 98.79% ± 0.07% | 5.21% ± 0.14% | 74.81% ± 2.85% | 37.56% ± 1.85% | 3.65 ± 0.04 |
| Multimodal Flower FL Fusion | val | 99.77% ± 0.02% | 2.29% ± 0.15% | 95.43% ± 1.02% | 86.88% ± 1.91% | 4.27 ± 0.13 |
| Multimodal Flower FL Fusion | test | 98.60% ± 0.27% | 5.45% ± 0.65% | 66.68% ± 8.24% | 26.23% ± 9.02% | 3.53 ± 0.13 |

## Validation-Learned Fusion Weights

- Flower FL learned face weight per seed: `[0.35, 0.45, 0.4]` (mean `0.400`), voice weight = `1 - w_face`.
- Min-max calibration ranges and fused EER thresholds were fit on validation and applied to test.

## Fixed Operating Points on Test (threshold selected on validation)

| Stream | Threshold Source | FAR on Test | FRR on Test |
|---|---|---:|---:|
| Face (Flower FL) | val EER threshold | 18.424% | 5.147% |
| Voice (Flower FL) | val EER threshold | 6.196% | 11.447% |
| Multimodal Fusion (Flower FL) | val EER threshold | 6.584% | 4.167% |

## Experimental Leakage & Privacy Audits

### 1. Identity-Disjointness Assertion (`set(train_ids).isdisjoint(set(test_ids))`)

| Modality | Train IDs | Val IDs | Test IDs | Train∩Val | Train∩Test | Val∩Test |
|---|---:|---:|---:|---|---|---|
| Face | 50 | 10 | 10 | ∅ (PASS) | ∅ (PASS) | ∅ (PASS) |
| Voice | 50 | 10 | 10 | ∅ (PASS) | ∅ (PASS) | ∅ (PASS) |

### 2. Decoupled Local ArcFace Head + LDP Flower FL (Seed 42, clip=1.0, sigma=0.05)

| Stream | Split | ROC-AUC | EER | TAR@FAR=1% | TAR@FAR=0.1% | d' |
|---|---|---:|---:|---:|---:|---:|
| Face (Decoupled + LDP) | val | 93.92% | 13.86% | 51.70% | 31.62% | 2.16 |
| Face (Decoupled + LDP) | test | 92.94% | 14.48% | 45.58% | 29.34% | 2.09 |
| Voice (Decoupled + LDP) | val | 98.35% | 5.71% | 87.00% | 73.86% | 3.24 |
| Voice (Decoupled + LDP) | test | 96.45% | 9.54% | 65.76% | 31.90% | 2.72 |
| Multimodal Fusion (Decoupled + LDP) | val | 99.52% | 3.04% | 94.18% | 83.06% | 3.87 |
| Multimodal Fusion (Decoupled + LDP) | test | 98.62% | 5.48% | 80.76% | 46.10% | 3.40 |

### 3. Template / Input Reconstruction Privacy Audit

| Modality | Shared-Head Prototype Cosine (Mean / Max) | Decoupled-Head Prototypes Exposed | Unprotected ΔW₀ SVD Match | LDP-Protected ΔW₀ SVD Match |
|---|---:|---:|---:|---:|
| Face | 0.7808 / 0.7992 | 0 | 0.5841 | 0.0106 |
| Voice | 0.6593 / 0.6693 | 0 | 0.2179 | 0.0178 |

## Leakage / Rigor Changes Implemented

1. Identity-disjoint train/val/test with zero ID or embedding overlap (`scripts/build_clean_splits.py`).
2. Duplicate embeddings removed before splitting.
3. No global SMOTE; per-client class-weighted loss instead.
4. Validation-only best-round selection; test evaluated once.
5. Fusion weight and min-max calibration learned on validation only.
6. Centralized upper bound trained with the same architecture/optimizer for comparison.
7. Multiple seeds reported with mean ± std.
8. Decoupled local ArcFace heads (FedPer style) + LDP gradient clipping/noise + template reconstruction audit.

## Remaining Limitations (not yet addressed)

- No session/recording IDs exist in the CSV splits, so session-disjoint splitting
  could not be enforced; if session metadata becomes available, split by session too.
- Dataset has only 70 identities (50 train / 10 val / 10 test), so confidence intervals
  are wide; a public benchmark (e.g., VoxCeleb1 test protocol) is still needed.
- Secure aggregation (cryptographic masking) and Byzantine-robust aggregation (Krum/Median)
  are planned next.
- Only one α/client-count setting was run here (see CLI options for sweeps).
- Raw-input Option A remains a smoke-tested scaffold; no raw data is present.

