# 🤖 Local Training Model Recommendation — BiFed-S Biometric Data

## Data Profile
- Type: L2-normalized dense embedding vectors (face 4,096-d / 512-d, voice 192-d) + identity label.
- Train: 28,490 SMOTE-balanced samples, 70 identities (smote_*_train.csv).
- Test: 1,297 samples, 68 identities (test_*_4096dim.csv / test_voice.csv).
- Task: identity classification (1:N) and verification (1:1 cosine similarity).
- Hardware target: local CPU/GPU, no cloud.

## Recommended Model for Local Training

### Primary (tabular embeddings, no GPU needed): scikit-learn HistGradientBoostingClassifier
- Why: handles high-dim dense features, fast on CPU, built into sklearn (already installed), robust to class imbalance, outputs calibrated probabilities usable as verification scores.
- Use for: identity classification on face/voice embeddings; combine with cosine-similarity verification.
- Alternative classical: RandomForestClassifier, SVC (RBF) — but SVC is slow on 4,096-d × 28k.

### Secondary (metric learning / verification): ArcFace head in PyTorch
- Model: Additive Angular Margin (ArcFace) fully-connected head on top of frozen embeddings.
- Reference implementation: InsightFace `arcface_torch` / `buffalo_l` (w600k_r50) head; train with `PartialFC` for many classes.
- Why: state-of-the-art for biometric verification; directly optimizes angular margin on the unit sphere, matching the L2-normalized embedding geometry of this data.
- Local: trains on a single GPU/CPU with torch 2.9 (already installed).

### For Anti-Spoofing (PAD) improvement (currently near chance, AUC 56%)
- Embeddings alone lack liveness cues. Train on raw images/audio instead.
- Recommended: DINOFAS (DINOv3-based, LoRA) for face PAD; or FAS-R1 (Qwen-VL MLLM) for reasoning-based FAS.
- Voice PAD: use raw spectrograms with an ECAPA-TDNN + binary head, or AASIST.

## Quick Start (local, sklearn only)
See `scripts/train_local_model.py`.

## Notes
- Keep L2 normalization; use cosine similarity for verification thresholding.
- Use stratified splits; SMOTE already balances training.
- For verification, prefer metric learning (ArcFace) over plain classification for better TAR@FAR.
path">
/Users/saitejamantha/Documents/bifed-s/LOCAL_TRAINING_MODEL_RECOMMENDATION.md