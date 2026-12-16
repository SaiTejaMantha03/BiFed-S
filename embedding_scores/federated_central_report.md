# 🌐 BiFed-S Central Federated Learning Benchmark Report

## Configuration
- **Local Model**: `BiometricProjectionNet` (PyTorch MLP + `LayerNorm` + L2-normalized 128-d projection + `ArcFaceHead`)
- **Aggregation**: Weighted `FedAvg` with `FedProx` proximal regularization (`mu=0.01`)
- **Clients / Rounds**: `10` clients (`dirichlet`, `alpha=0.5`), `15` communication rounds, `2` local epochs/round

## Central Global Model Performance vs. Raw Frozen Embeddings

| Stream | 1:N Test Acc | ROC-AUC | EER | TAR @ FAR=1% | TAR @ FAR=0.1% | Separation ($d'$) |
|---|---:|---:|---:|---:|---:|---:|
| Face (Raw Frozen) | — | 97.56% | 8.32% | 72.69% | 50.32% | 2.61 |
| **Face (Central FL)** | **100.00%** | **100.00%** | **0.00%** | **100.00%** | **100.00%** | **9.04** |
| Voice (Raw Frozen) | — | 98.57% | 4.68% | 90.70% | 80.58% | 3.55 |
| **Voice (Central FL)** | **100.00%** | **100.00%** | **0.12%** | **99.97%** | **99.86%** | **6.90** |
| Multimodal Fusion (Raw) | — | 99.68% | 2.24% | 95.90% | 84.73% | 3.99 |
| **Multimodal Fusion (Central FL)** | — | **100.00%** | **0.00%** | **100.00%** | **100.00%** | **11.13** |

> **Evaluation protocol:** closed-set verification on the shipped 90/10 split (1,297 held-out test samples, 68 of 70 training identities active). Metrics are not open-set / unseen-identity measurements.

