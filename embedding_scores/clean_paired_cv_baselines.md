# BiFed-S Real Same-Person Paired 5-Fold CV & Baselines Report (98 IDs)

- **Protocol:** `5` non-overlapping `70 / 14 / 14` identity-disjoint folds (`70` distinct real unseen test subjects total from `98` physical subjects `P001..P100` minus `P063, P071`) × `3` seeds (`42, 123, 2024`), `10` identity-disjoint clients, `15` rounds × `2` local epochs, `FedProx mu=0.01`.
- **True Multimodal Pairing:** Every label `0..97` links the same physical person's Face (`512-d` FaceNet) and Voice (`192-d` ECAPA-TDNN) recordings (`chimeric_pairing = False`).

## 1. Cross-Fold Open-Set Test Results (Mean ± Std across Folds × Seeds)

| Method | Face AUC | Face EER | Voice AUC | Voice EER | True Fusion AUC | True Fusion EER |
|---|---:|---:|---:|---:|---:|---:|
| Raw Frozen Cosine (`512-d` / `192-d`) | 99.99% ± 0.02% | 0.41% ± 0.26% | 89.70% ± 2.52% | 18.69% ± 2.72% | 99.99% ± 0.01% | 0.28% ± 0.22% |
| Local-Only Client MLP (no FL, ~7 IDs/client) | 99.40% ± 0.32% | 3.66% ± 0.85% | 84.31% ± 1.66% | 23.66% ± 1.60% | 99.71% ± 0.19% | 2.47% ± 0.86% |
| Centralized Pooled MLP + ArcFace | 99.99% ± 0.02% | 0.33% ± 0.35% | 92.86% ± 0.81% | 14.80% ± 1.03% | 100.00% ± 0.01% | 0.20% ± 0.26% |
| Federated FL (`FedProx` MLP + ArcFace) | 99.99% ± 0.02% | 0.37% ± 0.32% | 92.98% ± 0.84% | 14.67% ± 1.09% | 100.00% ± 0.01% | 0.21% ± 0.18% |

## 2. Identity-Level Bootstrap 95% CIs (`1,000` Identity Resamples across 70 Unseen Test Subjects)

| Method | Face EER (95% CI) | Voice EER (95% CI) | Fusion AUC (95% CI) | Fusion EER (95% CI) |
|---|---:|---:|---:|---:|
| Raw Frozen Cosine | 0.46% [0.12%, 0.93%] | 18.86% [16.48%, 21.38%] | 99.99% [99.97%, 100.00%] | 0.39% [0.07%, 0.84%] |
| Centralized MLP | 0.26% [0.05%, 0.59%] | 14.16% [12.34%, 16.16%] | 100.00% [99.99%, 100.00%] | 0.17% [0.00%, 0.37%] |
| Federated FL (`FedProx`) | 0.34% [0.09%, 0.66%] | 14.23% [12.16%, 16.50%] | 99.99% [99.97%, 100.00%] | 0.25% [0.05%, 0.57%] |
