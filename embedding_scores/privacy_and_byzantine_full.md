# BiFed-S Formal DP Accounting, Privacy Attacks & Multi-Attack Byzantine Report

Runtime: `1517.69s` | Clean splits: `embeddings/clean/` (50 train / 10 val / 10 test IDs).

## 1. Formal (ε, δ)-DP Accounting vs. Open-Set Verification EER (Decoupled Head + LDP, δ = 1e-5)

| Noise Multiplier σ | ε (RDP Accountant) | Face EER | Voice EER | Fusion AUC | Fusion EER |
|---:|---:|---:|---:|---:|---:|
| 0.00 | ∞ (no DP) | 11.28% | 10.56% | 98.44% | 5.69% |
| 0.05 | 3371.20 | 15.82% | 10.98% | 97.79% | 6.78% |
| 0.20 | 277.95 | 15.83% | 10.58% | 97.78% | 6.81% |
| 0.50 | 65.43 | 16.39% | 11.13% | 97.56% | 7.35% |
| 1.00 | 24.99 | 17.86% | 12.00% | 97.35% | 7.97% |
| 2.00 | 10.31 | 17.50% | 12.46% | 97.38% | 7.84% |
| 3.00 | 6.36 | 17.29% | 12.96% | 97.29% | 7.86% |

![DP Epsilon vs EER](privacy_epsilon_vs_eer.png)

## 2. Membership Inference Attack (MIA) & Embedding Inversion Attack

- Note: Decoupled local ArcFace heads expose **0** class prototypes by construction (no `head.weight` uploaded).

| Modality | Shared-Head MIA AUC | Decoupled Encoder MIA AUC (σ=0 / σ=0.05 / σ=1.0 / σ=2.0) | Inversion Cosine (σ=0 → σ=0.05 → σ=1.0 → σ=2.0) |
|---|---:|---|---|
| Face | 0.889 | 0.743 / 0.471 / 0.484 / 0.483 | 0.378 → 0.016 → 0.012 → 0.003 |
| Voice | 0.923 | 0.698 / 0.553 / 0.547 / 0.551 | 0.846 → 0.155 → 0.077 → 0.016 |

## 3. Multi-Attack Byzantine Evaluation (20% = 2/10 Malicious Clients, 3 Seeds: Mean ± Std)

Evaluates 1 undefended baseline (`fedprox`) + 7 Byzantine-robust defenses (`norm_clip`, `centered_clipping`, `rfa`, `trimmed_mean`, `krum`, `multi_krum`, `fltrust`). `fltrust` uses an 8% clean training-only root shard disjoint from client shards and val/test.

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

## 4. Attacker Fraction Sweep (10%, 20%, 30% on `sign_flip`, 3 Seeds: Mean ± Std Fusion EER)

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
