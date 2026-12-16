# 📋 FINAL ALL-METRICS REPORT — BiFed-S Multimodal Biometric Suite

Consolidated single-document compilation of every metric, benchmark, and result published across the repository's reports (`embedding_scores/`). Sources: `biometric_benchmark_master_report.md`, `face_verification_report.md`, `voice_verification_report.md`, `multimodal_verification_report.md`, `spoof_detection_report.md`, `VTU-DTU/embedding_accuracy_report.md`, `VTU-DTU/embedding_accuracy_report_face.md`.

---

## 1. Encoding Models & Feature Spaces

| Modality | Architecture | Pretraining | Dim | Normalization |
|---|---|---|---|---|
| Face (High-Dim) | DeepFace / VGG-Face CNN | VGGFace | 4,096-d | L2 unit sphere |
| Face (Compact) | Inception-ResNet-v1 (FaceNet) | VGGFace2 (3.31M img, 9,131 IDs) | 512-d | MTCNN align, L2 |
| Voice | SpeechBrain ECAPA-TDNN | VoxCeleb 1&2 (>1M utt, >7k spk) | 192-d | 16kHz, 80-dim log-mel, L2 |
| Multimodal | Weighted Score-Level Fusion | Aligned identities | Score | Min-Max, w_face=0.55, w_voice=0.45 |

---

## 2. SMOTE Class Balancing (Before vs After)

| Attribute | Face Before | Face After | Voice Before | Voice After |
|---|---|---|---|---|
| File | train_data_face.csv | smote_face_train.csv | train_voice.csv | smote_voice_train.csv |
| Total Samples | 11,671 | **28,490** (+16,819) | 11,671 | **28,490** (+16,819) |
| Identities | 70 | 70 | 70 | 70 |
| Min Samples/ID | 4 | **407** | 4 | **407** |
| Max Samples/ID | 407 | 407 | 407 | 407 |
| Distribution | Skewed (σ=112.4) | **Uniform 407/ID (σ=0)** | Skewed (σ=112.4) | **Uniform 407/ID (σ=0)** |
| L2 Norm Mean | 1.0000±0.0000 | **0.9998±0.0014** | 1.0000±0.0000 | **0.9996±0.0019** |
| Separation d' | 2.44 | **2.61** | 3.28 | **3.55** |

---

## 3. Verification Performance (held-out test, 68 subjects, 15,347 genuine / 46,041 impostor pairs)

| Modality | ROC-AUC | EER | Optimal Cutoff | TAR@FAR=1% | TAR@FAR=0.1% | TAR@FAR=0.01% | d' |
|---|---|---|---|---|---|---|---|
| Face Only (4096-d) | 97.50% | 8.44% | 0.2574 | 71.47% | 50.79% | 37.30% | 2.61 |
| Voice Only (192-d) | 98.57% | 4.68% | 0.2859 | 90.80% | 80.02% | 61.37% | 3.55 |
| Multimodal Fusion | **99.69%** | **2.29%** | 0.3727 | **96.33%** | **86.91%** | **72.87%** | **4.14** |

Fusion: 51.1% EER reduction vs voice; +58.6% discriminability.

### Score distributions
- Face: genuine μ=0.5257±0.1957; impostor μ=0.1350±0.0811
- Voice: genuine μ=0.6051±0.1724; impostor μ=0.0929±0.1088
- Fused: genuine μ=0.6974±0.1211; impostor μ=0.1982±0.0683

---

## 4. VTU-DTU Dataset Benchmarks

| Set | Architecture | Scope | ROC-AUC | EER | Threshold | Gen Sim | Imp Sim |
|---|---|---|---|---|---|---|---|
| VTU-DTU Face | FaceNet Inception-ResNet-v1 (512-d) | 300 labels→120 unique IDs, 2,999 vec | 99.73% | 0.78% | 0.7787 | μ=0.9427±0.041 | μ=0.3909±0.180 |
| VTU-DTU Voice | SpeechBrain ECAPA-TDNN (192-d) | 200 speakers, 30,954 vec | 88.61% | 19.82% | 0.3748 | μ=0.4994±0.178 | μ=0.2435±0.112 |
| Face (dedup) | — | 120 IDs | 99.91% | 0.59% | — | TAR@FAR0.1%=59.50% | — |

---

## 5. Presentation Attack Detection (ISO/IEC 30107-3)

| Modality PAD | PAD ROC-AUC | EER (APCER=BPCER) | Min ACER | APCER@BPCER=1% | APCER@BPCER=5% |
|---|---|---|---|---|---|
| Face Anti-Spoof | 56.01% | 45.97% | 44.57% | 99.40% | 95.97% |
| Voice Anti-Spoof | 55.78% | 46.52% | 45.77% | 98.53% | 92.13% |
| Combined Multimodal PAD | 57.17% | 45.43% | 44.88% | 95.80% | 89.97% |

PAD thresholds: Face 0.4970, Voice 0.6413, Combined 0.5644. Note: PAD is near chance (do not claim anti-spoof capability).

---

## 6. Compact FaceNet (512-d) Benchmarks
- ROC-AUC 99.73%, EER 0.78%, Threshold 0.7787 (300 identities).

---

## 7. Key Counts
- Genuine pairs: 15,347; Impostor pairs: 46,041 (test, 68 subjects)
- Multimodal pairs: 15,000 genuine / 30,000 impostor (68 subjects)
- Training: 11,671 raw → 28,490 SMOTE-balanced (70 IDs)
- Face embeddings file: 300 IDs, 2,999 vectors (512-d); 70 IDs, 11,671 (4096-d)
- Voice embeddings file: 200 speakers, 30,954 vectors (192-d)

---

## 8. Known Issues
1. Split is 90/10 (11,671/1,297), not 80/20; IDs 13 & 44 have no test images → 68/70 evaluated.
2. 4096-d fc7 export not unit length (norm 119.1±19.4, 88.9% zeros); 1.0000 refers to post-normalization.
3. SMOTE scale repaired (mixed_scale.bak preserved; scripts/14_fix_smote_scale.py).
4. 512-d labels duplicated (300→120 IDs); use dedup benchmark.
5. 512-d test CSV unusable (6,854 rows, 4,864 unique paths, no identity col); use embeddings/face_embeddings.csv.
6. PAD near chance (AUC 56.01%, EER 45.97%).
7. Federated layer implemented (Flower `FedAvg`/`FedProx`, identity-disjoint clean splits `embeddings/clean/`, Decoupled ArcFace Heads + LDP, and 7 Byzantine aggregators in `scripts/byzantine_aggregation.py`); remaining gaps are cryptographic SecAgg and session IDs.
8. Shipped 90/10 split (`embeddings/splits/`) has 100% duplicate test-in-train leakage (`embedding_scores/leakage_audit.md`); use `embeddings/clean/` and `embedding_scores/federated_clean_report.md` / `embedding_scores/byzantine_aggregation_report.md` for valid open-set FL results.

---

## 9. Leakage-Free Open-Set Flower FL, Privacy & Byzantine Benchmarks

- **Clean Open-Set Flower FL (10 identity-disjoint clients, 15 rounds, FedProx `mu=0.01`, seeds `42, 123, 2024`):**
  - Face test: **95.17% ± 0.64% ROC-AUC / 11.53% ± 1.13% EER**
  - Voice test: **96.81% ± 0.32% ROC-AUC / 8.50% ± 0.59% EER**
  - Multimodal Fusion test: **98.60% ± 0.27% ROC-AUC / 5.45% ± 0.65% EER** (2,000 live `verify()` test: **94.40% TAR / 3.53% FAR / 95.95% Acc** @ threshold `0.5466`, `0.222 ms/call`)
- **Decoupled Local ArcFace Head + LDP (`clip=1.0, sigma=0.05`, seed `42`):**
  - Multimodal Fusion test: **98.62% ROC-AUC / 5.48% EER**; `0` prototypes exposed; $\Delta W_0$ SVD input reconstruction cosine dropped `0.5841 → 0.0106` (face) and `0.2179 → 0.0178` (voice).
- **Byzantine Aggregation under `2/10` `sign_flip` x`5.0` attack (seed `42`):**
  - Undefended `fedprox`: Fusion **98.33% AUC / 6.08% EER**
  - `norm_clip` (`tau=0.0`): **98.73% AUC / 4.98% EER**
  - `fltrust` (`root=8%`): **98.71% AUC / 5.02% EER** (`TS mal=0.00`)
  - `rfa` (Weiszfeld `5`): **98.71% AUC / 5.06% EER** (mal weight `2.8%`/`3.9%`)
  - `trimmed_mean` (`beta=2`): **98.52% AUC / 5.41% EER**
  - `centered_clipping`: **98.45% AUC / 5.76% EER**
  - `krum` (`f=2`): **97.43% AUC / 8.51% EER** (`100.0%` rejected)
  - **`multi_krum` (`f=2, m=6`)**: **99.09% AUC / 3.80% EER** (**`100.0%` rejected**)

---
*Generated from repository reports.*