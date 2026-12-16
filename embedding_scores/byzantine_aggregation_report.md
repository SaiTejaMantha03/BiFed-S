# BiFed-S Byzantine-Robust Aggregation Benchmark Report

## Attack & Defense Configuration
- **Dataset:** Clean identity-disjoint open-set splits (`embeddings/clean/`, 50 train / 10 val / 10 test IDs)
- **Clients / Rounds / Local Epochs:** `10` (`identity` partition) / `15` / `2`
- **Adversary:** `2/10` malicious clients (`cids=[0, 1]`), attack=`sign_flip`, scale=`5.0`
- **Defenses tested:** `fedprox` (undefended), `norm_clip` (`tau=0.0`), `centered_clipping` (`iters=3`), `rfa` (Weiszfeld `iters=5`), `trimmed_mean` (`beta=2`), `krum` (`f=2`), `multi_krum` (`f=2`, `m=auto (n-f-2)`), `fltrust` (`root_frac=0.08`)

## Open-Set Test Results Under Attack (Seed 42)

| Strategy | Stream | Test ROC-AUC | Test EER | TAR@FAR=1% | d' | Defense Signal |
|---|---|---:|---:|---:|---:|---:|
| `fedprox` | Face | 93.93% | 13.82% | 50.74% | 2.17 | — |
| `fedprox` | Voice | 94.11% | 13.09% | 58.28% | 2.30 | — |
| `fedprox` | **Multimodal Fusion** | **98.33%** | **6.08%** | **78.70%** | **3.20** | — |
| `norm_clip` | Face | 95.61% | 11.05% | 41.54% | 2.52 | — |
| `norm_clip` | Voice | 96.34% | 9.07% | 51.56% | 2.72 | — |
| `norm_clip` | **Multimodal Fusion** | **98.73%** | **4.98%** | **65.76%** | **3.57** | — |
| `centered_clipping` | Face | 95.36% | 11.82% | 45.02% | 2.53 | — |
| `centered_clipping` | Voice | 96.38% | 9.11% | 51.82% | 2.73 | — |
| `centered_clipping` | **Multimodal Fusion** | **98.45%** | **5.76%** | **64.48%** | **3.48** | — |
| `rfa` | Face | 96.15% | 10.70% | 47.84% | 2.70 | mal_w=2.8% |
| `rfa` | Voice | 96.36% | 9.10% | 52.46% | 2.72 | mal_w=3.9% |
| `rfa` | **Multimodal Fusion** | **98.71%** | **5.06%** | **67.42%** | **3.62** | — |
| `trimmed_mean` | Face | 95.76% | 11.37% | 47.46% | 2.67 | — |
| `trimmed_mean` | Voice | 96.25% | 9.16% | 47.60% | 2.72 | — |
| `trimmed_mean` | **Multimodal Fusion** | **98.52%** | **5.41%** | **64.10%** | **3.59** | — |
| `krum` | Face | 88.73% | 20.37% | 25.10% | 1.63 | 100.0% rejected |
| `krum` | Voice | 94.31% | 11.76% | 65.52% | 2.37 | 100.0% rejected |
| `krum` | **Multimodal Fusion** | **97.43%** | **8.51%** | **69.36%** | **2.73** | — |
| `multi_krum` | Face | 95.88% | 10.27% | 39.62% | 2.74 | 100.0% rejected |
| `multi_krum` | Voice | 96.61% | 8.91% | 59.76% | 2.79 | 100.0% rejected |
| `multi_krum` | **Multimodal Fusion** | **99.09%** | **3.80%** | **74.16%** | **3.83** | — |
| `fltrust` | Face | 95.30% | 11.32% | 37.42% | 2.55 | TS hon=0.09, mal=0.00 |
| `fltrust` | Voice | 96.42% | 9.30% | 59.80% | 2.73 | TS hon=0.11, mal=0.00 |
| `fltrust` | **Multimodal Fusion** | **98.71%** | **5.02%** | **68.12%** | **3.61** | — |

