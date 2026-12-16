#!/usr/bin/env python3
"""Run inference with the unified Flower central multimodal model.

The central model expects precomputed embeddings from the same encoders used
during training:

    face  : 4096-d VGG-Face / DeepFace fc7 embedding
    voice :  192-d ECAPA-TDNN embedding

Examples
--------
Identify (1:N) with one face embedding and one voice embedding:
    ./venv/bin/python scripts/predict_central.py identify \\
        --face my_face.npy --voice my_voice.npy

Verify (1:1) a face pair and/or a voice pair:
    ./venv/bin/python scripts/predict_central.py verify \\
        --face-a a_face.npy --face-b b_face.npy \\
        --voice-a a_voice.npy --voice-b b_voice.npy

Both commands accept either a 1-D vector or a 2-D batch (.npy) file.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from central_multimodal import CentralBiometricModel  # noqa: E402


def _load_vec(path: str | None) -> np.ndarray | None:
    if not path:
        return None
    arr = np.load(path).astype(np.float32)
    if arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def cmd_identify(args: argparse.Namespace) -> None:
    model = CentralBiometricModel.from_file(args.model, device=args.device)
    out = model.identify(
        face_embedding=_load_vec(args.face),
        voice_embedding=_load_vec(args.voice),
        reject_threshold=args.reject_threshold,
    )
    # Keep the output compact: one summary per batch item.
    print(
        json.dumps(
            {
                "modalities_used": out["modalities_used"],
                "results": out["results"],
            },
            indent=2,
            default=_json_default,
        )
    )


def cmd_verify(args: argparse.Namespace) -> None:
    model = CentralBiometricModel.from_file(args.model, device=args.device)
    out = model.verify(
        face_embedding_a=_load_vec(args.face_a),
        face_embedding_b=_load_vec(args.face_b),
        voice_embedding_a=_load_vec(args.voice_a),
        voice_embedding_b=_load_vec(args.voice_b),
        threshold=args.threshold,
    )
    print(json.dumps(out, indent=2, default=_json_default))


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified central multimodal biometric inference")
    ap.add_argument(
        "--model",
        default=os.path.join(
            ROOT, "models", "federated_flower", "central_biometric_model.pkl"
        ),
        help="Path to central_biometric_model.pkl or .pt",
    )
    ap.add_argument("--device", default="cpu")
    sub = ap.add_subparsers(dest="command", required=True)

    p_id = sub.add_parser("identify", help="Fused 1:N identity decision")
    p_id.add_argument("--face", help="Path to 4096-d face embedding .npy")
    p_id.add_argument("--voice", help="Path to 192-d voice embedding .npy")
    p_id.add_argument(
        "--reject-threshold",
        type=float,
        default=None,
        help="Optional confidence threshold below which decision becomes 'unknown'",
    )
    p_id.set_defaults(func=cmd_identify)

    p_v = sub.add_parser("verify", help="Genuine/impostor decision for a subject pair")
    p_v.add_argument("--face-a", help="Subject A 4096-d face embedding .npy")
    p_v.add_argument("--face-b", help="Subject B 4096-d face embedding .npy")
    p_v.add_argument("--voice-a", help="Subject A 192-d voice embedding .npy")
    p_v.add_argument("--voice-b", help="Subject B 192-d voice embedding .npy")
    p_v.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override the calibrated decision threshold",
    )
    p_v.set_defaults(func=cmd_verify)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
