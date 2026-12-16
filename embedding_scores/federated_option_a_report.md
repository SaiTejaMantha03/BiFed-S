# 🧠 BiFed-S Option A — End-to-End Federated Learning Report

## Architecture
- **Client/global model**: `ClientModelA` = trainable embedding front (raw input → features) + projection MLP + L2-normalized embedding + `ArcFaceHead`.
- **Raw inputs**: face = 160×160 RGB images; voice = 16 kHz mono waveforms (3 s).
- **Aggregation**: size-weighted `FedAvg` with `FedProx` proximal term.
- **Clients / Rounds**: `2` clients (`dirichlet`, alpha=0.5), `2` rounds, `1` local epochs/round.
- **Front**: trainable = `True`.
- **Mode**: synthetic smoke run.

## Results (best round per modality)

| Modality | Front | Params (trainable) | 1:N Acc | ROC-AUC | EER | TAR@FAR=1% | TAR@FAR=0.1% | d' |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Face | smallcnn (trainable) | 556,416 | 25.00% | 100.00% | 0.00% | 100.00% | 100.00% | 2.39 |
| Voice | smallcnn (trainable) | 119,328 | 50.00% | 100.00% | 0.00% | 100.00% | 100.00% | 3.27 |

## Training history

### Face — per-round metrics

| Round | Train Loss | Test Acc | ROC-AUC | EER | TAR@1%FAR | Round (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 13.5572 | 25.00% | 100.00% | 0.00% | 100.00% | 0.51 |
| 2 | 11.3994 | 25.00% | 100.00% | 0.00% | 100.00% | 0.08 |

### Voice — per-round metrics

| Round | Train Loss | Test Acc | ROC-AUC | EER | TAR@1%FAR | Round (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10.3379 | 50.00% | 100.00% | 0.00% | 100.00% | 0.13 |
| 2 | 9.3323 | 25.00% | 100.00% | 0.00% | 100.00% | 0.12 |

> ⚠️ Smoke run uses synthetic class-patterned data only to validate the federated pipeline; numbers are not meaningful biometric results.

