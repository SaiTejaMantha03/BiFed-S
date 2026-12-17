# BiFed-S 5-Fold Identity-Disjoint CV & Clean Baselines Report

- **Protocol:** 5 non-overlapping 50/10/10 identity folds (50 distinct unseen test IDs total) × 3 seeds (`[42, 123, 2024]`), 10 identity-disjoint clients, 15 rounds × 2 local epochs, `FedProx mu=0.01`.
- **Note:** Multimodal fusion across the 70-ID splits uses chimeric index-paired identities (methodology demo only).

## 1. Cross-Fold Open-Set Test Results (Mean ± Std across Folds × Seeds)

| Method | Face AUC | Face EER | Voice AUC | Voice EER | Fusion AUC | Fusion EER |
|---|---:|---:|---:|---:|---:|---:|
| Raw Frozen Cosine (4096-d / 192-d) | 97.26% ± 1.09% | 8.58% ± 2.52% | 98.02% ± 1.34% | 6.14% ± 2.48% | 99.56% ± 0.09% | 3.12% ± 0.51% |
| Local-Only Client MLP (no FL) | 87.64% ± 2.04% | 20.52% ± 2.00% | 93.25% ± 1.58% | 14.01% ± 2.02% | 96.46% ± 1.21% | 10.07% ± 1.90% |
| Centralized Pooled MLP + ArcFace | 95.31% ± 1.44% | 11.42% ± 2.01% | 97.13% ± 0.96% | 8.36% ± 1.62% | 99.18% ± 0.37% | 4.25% ± 0.89% |
| Federated FL (`FedProx` MLP + ArcFace) | 95.67% ± 1.37% | 10.88% ± 1.77% | 97.13% ± 1.10% | 8.23% ± 1.95% | 99.19% ± 0.29% | 4.22% ± 0.65% |

## 2. Identity-Level Bootstrap 95% CIs (1000 Identity Resamples across 50 Out-of-Fold Test IDs)

| Method | Face EER (95% CI) | Voice EER (95% CI) | Fusion AUC (95% CI) | Fusion EER (95% CI) |
|---|---:|---:|---:|---:|
| Raw Frozen Cosine | 8.50% [6.12%, 10.90%] | 5.38% [3.26%, 7.53%] | 99.44% [98.82%, 99.84%] | 3.28% [1.78%, 5.09%] |
| Centralized MLP | 11.55% [8.79%, 14.48%] | 7.86% [5.76%, 10.06%] | 99.23% [98.63%, 99.68%] | 4.12% [2.57%, 5.75%] |
| Federated FL (`FedProx`) | 11.65% [9.17%, 14.50%] | 7.70% [5.42%, 10.04%] | 99.02% [98.24%, 99.60%] | 4.62% [2.97%, 6.63%] |
