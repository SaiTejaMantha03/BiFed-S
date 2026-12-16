# BiFed-S Leakage Audit

Automated audit of the shipped train/test split files and SMOTE artifacts.
Source: `scripts/audit_leakage.py`.

## Summary

### Face

| Check | Result |
|---|---:|
| Pre-SMOTE train rows | 11,671 |
| Pre-SMOTE train unique embeddings | 6,040 |
| Test rows (valid) | 1,297 |
| Test unique embeddings | 1,273 |
| Test rows found verbatim in train | **1,297 / 1,297** (100.0%) |
| Test unique embeddings found in train | **1,273 / 1,273** (100.0%) |
| Train IDs / Test IDs / Overlapping IDs | 70 / 68 / **68** |
| Test rows whose identity appears in train | **100.0%** |
| SMOTE rows (real / synthetic / synthetic %) | 28,490 / 11,671 / 16,819 (59.03%) |
| Sampled test→SMOTE nearest-neighbour cosine (min / mean / median) | 1.0000 / 1.0000 / 1.0000 |
| Sampled test rows with NN cosine ≥ 0.999 | **100.0%** |

### Voice

| Check | Result |
|---|---:|
| Pre-SMOTE train rows | 11,671 |
| Pre-SMOTE train unique embeddings | 4,029 |
| Test rows (valid) | 1,297 |
| Test unique embeddings | 1,127 |
| Test rows found verbatim in train | **1,297 / 1,297** (100.0%) |
| Test unique embeddings found in train | **1,127 / 1,127** (100.0%) |
| Train IDs / Test IDs / Overlapping IDs | 70 / 68 / **68** |
| Test rows whose identity appears in train | **100.0%** |
| SMOTE rows (real / synthetic / synthetic %) | 28,490 / 11,671 / 16,819 (59.03%) |
| Sampled test→SMOTE nearest-neighbour cosine (min / mean / median) | 1.0000 / 1.0000 / 1.0000 |
| Sampled test rows with NN cosine ≥ 0.999 | **100.0%** |

## Conclusion

The current split is **not a valid held-out evaluation**.

1. **Exact duplicate leakage:** 100% of unique test embeddings also appear in the
   pre-SMOTE training file (verified as rounded feature-row matches and via
   cosine nearest-neighbour ≈ 1.0 into the SMOTE file). The shipped test rows
   are therefore contained in training.
2. **Identity leakage / closed-set split:** the split is a row-wise stratified
   train/test split by `sklearn.model_selection.train_test_split`
   (`scripts/13_train_test_split.py`), so the same 68 identities appear in both
   train and test.
3. **Leave-one-out impossible:** because every test sample is present in train,
   any model can score 100% accuracy / 0% EER by memorisation. Reported FL
   metrics cannot be interpreted as generalisation or open-set biometric
   performance.
4. **Threshold/calibration leakage:** EER thresholds, fusion min-max ranges and
   best-round selection were all computed on this same test set.
5. **Federated SMOTE:** SMOTE was applied globally before partitioning; even after
   fixing the split, synthetic samples should be generated per-client (or replaced
   with class-weighted / margin losses).

## Required next step

- Build an **identity-disjoint** train / validation / test split (unseen test IDs
  for open-set evaluation) and remove duplicates before splitting.
  Note: the current CSVs have no session/recording IDs, so session-disjoint
  splitting cannot be verified from these files alone; if session metadata
  exists in the raw dataset it must be included in the split key.
- Freeze thresholds, fusion weights and model selection on validation; touch test
  once.
- Remove global SMOTE; use local per-client oversampling or cost-sensitive losses.

