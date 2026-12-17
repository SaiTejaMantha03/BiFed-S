# BiFed-S Formal DP Accounting, Privacy Attacks & Multi-Attack Byzantine Report

Runtime: `4081.19s` | Clean real-paired splits: `embeddings/clean_paired/` (68 train / 15 val / 15 test true same-person IDs; 512-d FaceNet + 192-d ECAPA-TDNN).

## 1. Formal (ε, δ)-DP Accounting vs. Open-Set Verification EER (Decoupled Head + LDP, δ = 1e-5)

| Noise Multiplier σ | ε (RDP Accountant) | Face EER | Voice EER | Fusion AUC | Fusion EER |
|---:|---:|---:|---:|---:|---:|
| 0.00 | ∞ (no DP) | 0.28% | 14.94% | 100.00% | 0.11% |
| 0.05 | 3371.20 | 0.04% | 15.72% | 100.00% | 0.04% |
| 0.20 | 277.95 | 0.02% | 19.22% | 100.00% | 0.04% |
| 0.50 | 65.43 | 0.04% | 26.12% | 100.00% | 0.06% |
| 1.00 | 24.99 | 0.06% | 26.28% | 100.00% | 0.06% |
| 2.00 | 10.31 | 0.04% | 28.01% | 100.00% | 0.06% |
| 3.00 | 6.36 | 0.34% | 27.94% | 100.00% | 0.31% |

![DP Epsilon vs EER](clean_paired_privacy_epsilon_vs_eer.png)

## 2. Membership Inference Attack (MIA) & Embedding Inversion Attack

- Note: Decoupled local ArcFace heads expose **0** class prototypes by construction (no `head.weight` uploaded).

| Modality | Shared-Head MIA AUC | Decoupled Encoder MIA AUC (σ=0 / σ=0.05 / σ=1.0 / σ=2.0) | Inversion Cosine (σ=0 → σ=0.05 → σ=1.0 → σ=2.0) |
|---|---:|---|---|
| Face | 0.984 | 0.585 / 0.541 / 0.471 / 0.457 | 0.772 → 0.063 → 0.004 → 0.067 |
| Voice | 0.771 | 0.637 / 0.548 / 0.521 / 0.554 | 0.705 → 0.036 → 0.012 → 0.002 |

## 3. Multi-Attack Byzantine Evaluation (20% = 2/10 Malicious Clients, 3 Seeds: Mean ± Std)

Evaluates 1 undefended baseline (`fedprox`) + 7 Byzantine-robust defenses (`norm_clip`, `centered_clipping`, `rfa`, `trimmed_mean`, `krum`, `multi_krum`, `fltrust`). `fltrust` uses an 8% clean training-only root shard disjoint from client shards and val/test.

| Attack | Strategy | Fusion AUC | Fusion EER | Malicious Rejection | Honest Client FRR |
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

## 4. Attacker Fraction Sweep (10%, 20%, 30% on `sign_flip`, 3 Seeds: Mean ± Std Fusion EER)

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
