#!/usr/bin/env python3
"""
Step 13: Stratified and Synchronized 90/10 Train-Test Split for Face and Voice Embeddings.
Outputs to embeddings/splits/:
  - train_data_face.csv (11,671 samples x 4,098 cols)
  - test_face_4096dim.csv (1,297 samples x 4,098 cols)
  - train_voice.csv (same identities as the face train split)
  - test_voice.csv  (same identities as the face test split)

Usage: python scripts/13_train_test_split.py [--test-size 0.1]
"""

import os
import argparse
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.join(os.path.dirname(__file__), '..')
FACE_CSV = os.path.join(BASE_DIR, 'data', 'train_set', 'features', 'faces', 'train_English_faces.csv')
VOICE_CSV = os.path.join(BASE_DIR, 'data', 'train_set', 'features', 'voices', 'train_English_voices.csv')
SPLIT_DIR = os.path.join(BASE_DIR, 'embeddings', 'splits')


def main():
    parser = argparse.ArgumentParser(description="Synchronized Train-Test Split for Face and Voice Embeddings")
    parser.add_argument('--test-size', type=float, default=0.1, help="Test set ratio (default: 0.1 for 90/10 split, matching the shipped CSVs)")
    parser.add_argument('--random-state', type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    os.makedirs(SPLIT_DIR, exist_ok=True)

    print("=" * 60)
    print(f"✂️  Synchronized Train-Test Split ({int((1-args.test_size)*100)}% Train / {int(args.test_size*100)}% Test)")
    print("=" * 60)

    # 1. Load Face and Voice CSVs
    print("📖 Loading datasets...")
    df_face = _ensure_identity_col(pd.read_csv(FACE_CSV))
    df_voice = _ensure_identity_col(pd.read_csv(VOICE_CSV))

    print(f"  • Face Features: {df_face.shape[0]:,} samples × {df_face.shape[1]} columns")
    print(f"  • Voice Features: {df_voice.shape[0]:,} samples × {df_voice.shape[1]} columns")

    # Verify matching length
    assert len(df_face) == len(df_voice), "Error: Face and Voice dataset lengths do not match!"
    if 'identity' not in df_face.columns:
        raise ValueError("Face CSV has no identity column; cannot stratify safely.")

    # 2. Extract labels and generate synchronized stratified indices
    labels = df_face['identity'].values
    indices = list(range(len(df_face)))

    print("\n🔄 Performing synchronized stratified split...")
    idx_train, idx_test = train_test_split(
        indices,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=labels
    )

    # 3. Split Face Data
    face_train = df_face.iloc[idx_train]
    face_test = df_face.iloc[idx_test]

    # 4. Split Voice Data
    voice_train = df_voice.iloc[idx_train]
    voice_test = df_voice.iloc[idx_test]

    # 5. Save Split CSV Files (canonical names + schema)
    print("\n💾 Saving split CSV files to embeddings/splits/...")
    
    f_train_path = os.path.join(SPLIT_DIR, 'train_data_face.csv')
    f_test_path = os.path.join(SPLIT_DIR, 'test_face_4096dim.csv')
    v_train_path = os.path.join(SPLIT_DIR, 'train_voice.csv')
    v_test_path = os.path.join(SPLIT_DIR, 'test_voice.csv')

    for df in (face_train, face_test, voice_train, voice_test):
        # ensure canonical identity column
        if 'identity' not in df.columns and '61' in df.columns:
            df.rename(columns={'61': 'identity'}, inplace=True)

    face_train.to_csv(f_train_path, index=False)
    face_test.to_csv(f_test_path, index=False)
    voice_train.to_csv(v_train_path, index=False)
    voice_test.to_csv(v_test_path, index=False)

    print(f"  ✅ Saved: {f_train_path} ({face_train.shape[0]:,} rows × {face_train.shape[1]} cols)")
    print(f"  ✅ Saved: {f_test_path} ({face_test.shape[0]:,} rows × {face_test.shape[1]} cols)")
    print(f"  ✅ Saved: {v_train_path} ({voice_train.shape[0]:,} rows × {voice_train.shape[1]} cols)")
    print(f"  ✅ Saved: {v_test_path} ({voice_test.shape[0]:,} rows × {voice_test.shape[1]} cols)")

    print(f"\n{'='*60}")
    print("🎉 TRAIN-TEST SPLIT COMPLETE!")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
