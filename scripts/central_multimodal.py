#!/usr/bin/env python3
"""Unified central multimodal biometric model (Face + Voice + Fusion).

This wrapper turns the two modality-specific Flower central models into a
single callable model:

    face embedding (4096-d)  -> Face BiometricProjectionNet  -> 128-d + logits
    voice embedding (192-d)  -> Voice BiometricProjectionNet -> 128-d + logits
                                  |
                                  v
                    weighted score/probability fusion (0.55 / 0.45)
                                  |
                                  v
                 final identity / verification decision

Raw face/voice data is NOT fed directly here; the inputs are the precomputed
embeddings produced by the same encoders used during training:
    face : VGG-Face / DeepFace fc7 (4096-d)
    voice: ECAPA-TDNN (192-d)

The wrapper also supports missing modalities (face-only or voice-only) by
falling back to the available model.
"""
from __future__ import annotations

import os
import pickle
import sys
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from fl_models import BiometricProjectionNet  # noqa: E402


def _build_projection_model(mod: Dict[str, Any], device: str = "cpu") -> BiometricProjectionNet:
    cfg = mod["config"]
    model = BiometricProjectionNet(
        in_dim=cfg["in_dim"],
        num_classes=cfg["num_classes"],
        hidden_dim=cfg["hidden_dim"],
        emb_dim=cfg["emb_dim"],
        dropout=cfg["dropout"],
        scale=cfg["arcface_scale"],
        margin=cfg["arcface_margin"],
    ).to(device)
    model.load_state_dict(mod["model_state_dict"], strict=True)
    model.eval()
    return model


def _as_batch(x: Any, expected_dim: int, name: str) -> torch.Tensor:
    if x is None:
        raise ValueError(f"{name} embedding is required")
    t = torch.as_tensor(x, dtype=torch.float32)
    if t.dim() == 1:
        t = t.unsqueeze(0)
    if t.dim() != 2:
        raise ValueError(f"{name} embedding must have shape (D,) or (B, D), got {tuple(t.shape)}")
    if t.shape[1] != expected_dim:
        raise ValueError(
            f"{name} embedding dim mismatch: expected {expected_dim}, got {t.shape[1]}"
        )
    return t


class CentralBiometricModel(nn.Module):
    """Single central model wrapping face + voice projection nets and fusion."""

    def __init__(
        self,
        face_model: BiometricProjectionNet,
        voice_model: BiometricProjectionNet,
        face_classes: list,
        voice_classes: list,
        fusion_weights: Optional[Dict[str, float]] = None,
        calibration: Optional[Dict[str, float]] = None,
        thresholds: Optional[Dict[str, float]] = None,
    ) -> None:
        super().__init__()
        self.face_model = face_model
        self.voice_model = voice_model
        self.face_classes = [str(c) for c in face_classes]
        self.voice_classes = [str(c) for c in voice_classes]
        self.face_dim = face_model.in_dim
        self.voice_dim = voice_model.in_dim
        self.fusion_weights = fusion_weights or {"face": 0.55, "voice": 0.45}
        self.calibration = calibration or {}
        self.thresholds = thresholds or {}

        if self.face_classes != self.voice_classes:
            # Keep face class order as canonical and map voice probabilities.
            if set(self.face_classes) != set(self.voice_classes):
                raise ValueError("Face and voice class label sets do not match")
            idx = [self.voice_classes.index(c) for c in self.face_classes]
            self._voice_class_perm = torch.tensor(idx, dtype=torch.long)
        else:
            self._voice_class_perm = None

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    @classmethod
    def from_bundle(cls, bundle: Dict[str, Any], device: str = "cpu") -> "CentralBiometricModel":
        face_mod = bundle["modalities"]["face"]
        voice_mod = bundle["modalities"]["voice"]
        fusion = bundle.get("fusion", {})
        calibration = fusion.get("calibration") or bundle.get("calibration") or {}
        thresholds = fusion.get("thresholds") or bundle.get("thresholds") or {}
        return cls(
            face_model=_build_projection_model(face_mod, device=device),
            voice_model=_build_projection_model(voice_mod, device=device),
            face_classes=face_mod["classes"],
            voice_classes=voice_mod["classes"],
            fusion_weights=fusion.get("weights", {"face": 0.55, "voice": 0.45}),
            calibration=calibration,
            thresholds=thresholds,
        ).to(device)

    @classmethod
    def from_file(cls, path: str, device: str = "cpu") -> "CentralBiometricModel":
        """Load from a .pkl/.pt bundle or a pickled CentralBiometricModel object."""
        if path.lower().endswith(".pkl"):
            with open(path, "rb") as f:
                obj = pickle.load(f)
        else:
            obj = torch.load(path, map_location=device, weights_only=False)
        if isinstance(obj, CentralBiometricModel):
            return obj.to(device).eval()
        if isinstance(obj, dict):
            return cls.from_bundle(obj, device=device)
        raise TypeError(f"Unsupported central model file content: {type(obj)}")

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------
    def encode(
        self,
        face_embedding: Any = None,
        voice_embedding: Any = None,
    ) -> Dict[str, Any]:
        """Encode raw precomputed embeddings into 128-d embeddings and logits."""
        device = next(self.parameters()).device
        out: Dict[str, Any] = {}
        with torch.no_grad():
            if face_embedding is not None:
                xf = _as_batch(face_embedding, self.face_dim, "face").to(device)
                logits_f, z_f = self.face_model(xf, labels=None)
                out["face"] = {
                    "embedding": z_f,
                    "logits": logits_f,
                    "probs": F.softmax(logits_f, dim=1),
                }
            if voice_embedding is not None:
                xv = _as_batch(voice_embedding, self.voice_dim, "voice").to(device)
                logits_v, z_v = self.voice_model(xv, labels=None)
                probs_v = F.softmax(logits_v, dim=1)
                if self._voice_class_perm is not None:
                    probs_v = probs_v[:, self._voice_class_perm.to(probs_v.device)]
                out["voice"] = {
                    "embedding": z_v,
                    "logits": logits_v,
                    "probs": probs_v,
                }
            if not out:
                raise ValueError("Provide at least one of face_embedding or voice_embedding")
        return out

    # ------------------------------------------------------------------
    # Identification / final decision
    # ------------------------------------------------------------------
    def identify(
        self,
        face_embedding: Any = None,
        voice_embedding: Any = None,
        reject_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Fuse face + voice probabilities and return a final identity decision."""
        enc = self.encode(face_embedding, voice_embedding)
        wf = float(self.fusion_weights.get("face", 0.55))
        wv = float(self.fusion_weights.get("voice", 0.45))
        probs = None
        used = []
        if "face" in enc:
            probs = wf * enc["face"]["probs"]
            used.append("face")
        if "voice" in enc:
            if probs is None:
                probs = wv * enc["voice"]["probs"]
            else:
                probs = probs + wv * enc["voice"]["probs"]
            used.append("voice")
        # If only one modality is available, renomalize to its own weight.
        if len(used) == 1:
            probs = probs / (wf if used[0] == "face" else wv)
        probs = probs / probs.sum(dim=1, keepdim=True).clamp(min=1e-12)
        top_prob, top_idx = probs.max(dim=1)
        results = []
        result: Dict[str, Any] = {
            "modalities_used": used,
            "fused_probs": probs.detach().cpu().numpy(),
        }
        for i in range(probs.shape[0]):
            idx = int(top_idx[i].item())
            conf = float(top_prob[i].item())
            label = self.face_classes[idx]
            decision = label
            if reject_threshold is not None and conf < reject_threshold:
                decision = "unknown"
            item = {
                "identity": label,
                "decision": decision,
                "confidence": conf,
                "class_index": idx,
            }
            if "face" in enc:
                fp = enc["face"]["probs"][i]
                f_idx = int(fp.argmax().item())
                item["face_top"] = self.face_classes[f_idx]
                item["face_confidence"] = float(fp[f_idx].item())
            if "voice" in enc:
                vp = enc["voice"]["probs"][i]
                v_idx = int(vp.argmax().item())
                item["voice_top"] = self.face_classes[v_idx] if self._voice_class_perm is not None else self.voice_classes[v_idx]
                item["voice_confidence"] = float(vp[v_idx].item())
            results.append(item)
        result["results"] = results
        return result

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------
    def _cosine_one(self, modality: str, a: Any, b: Any) -> float:
        model = self.face_model if modality == "face" else self.voice_model
        dim = self.face_dim if modality == "face" else self.voice_dim
        xa = _as_batch(a, dim, modality)
        xb = _as_batch(b, dim, modality)
        if xa.shape[0] != 1 or xb.shape[0] != 1:
            raise ValueError("verify currently expects one pair at a time")
        with torch.no_grad():
            _, za = model(xa.to(next(model.parameters()).device), labels=None)
            _, zb = model(xb.to(next(model.parameters()).device), labels=None)
            return float(F.cosine_similarity(za, zb, dim=-1).item())

    def _normalize_score(self, modality: str, raw: float) -> float:
        lo = self.calibration.get(f"{modality}_min")
        hi = self.calibration.get(f"{modality}_max")
        if lo is None or hi is None or hi <= lo:
            return float(raw)
        return float((raw - lo) / (hi - lo))

    def verify(
        self,
        face_embedding_a: Any = None,
        face_embedding_b: Any = None,
        voice_embedding_a: Any = None,
        voice_embedding_b: Any = None,
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Compare two subjects using face and/or voice and return genuine/impostor."""
        have_face = face_embedding_a is not None and face_embedding_b is not None
        have_voice = voice_embedding_a is not None and voice_embedding_b is not None
        if not have_face and not have_voice:
            raise ValueError(
                "Provide a face pair (face_embedding_a/b) or voice pair (voice_embedding_a/b)"
            )
        result: Dict[str, Any] = {}
        fused = 0.0
        total_w = 0.0
        if have_face:
            raw_f = self._cosine_one("face", face_embedding_a, face_embedding_b)
            norm_f = self._normalize_score("face", raw_f)
            w = float(self.fusion_weights.get("face", 0.55))
            result["face_cosine"] = raw_f
            result["face_normalized"] = norm_f
            fused += w * norm_f
            total_w += w
        if have_voice:
            raw_v = self._cosine_one("voice", voice_embedding_a, voice_embedding_b)
            norm_v = self._normalize_score("voice", raw_v)
            w = float(self.fusion_weights.get("voice", 0.45))
            result["voice_cosine"] = raw_v
            result["voice_normalized"] = norm_v
            fused += w * norm_v
            total_w += w
        if have_face and have_voice:
            score = fused / max(total_w, 1e-12)
            if threshold is None:
                threshold = float(self.thresholds.get("fused_eer", 0.5))
        elif have_face:
            # Single-modality thresholds are calibrated on raw cosine similarity.
            score = float(result["face_cosine"])
            if threshold is None:
                threshold = float(self.thresholds.get("face_eer", 0.5))
        else:
            score = float(result["voice_cosine"])
            if threshold is None:
                threshold = float(self.thresholds.get("voice_eer", 0.5))
        genuine = bool(score >= threshold)
        result.update(
            {
                "score": float(score),
                "threshold": float(threshold),
                "genuine": genuine,
                "decision": "genuine" if genuine else "impostor",
            }
        )
        return result

    def predict(
        self,
        face_embedding: Any = None,
        voice_embedding: Any = None,
        reject_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Alias for identify(): gives the final fused identity decision."""
        return self.identify(face_embedding, voice_embedding, reject_threshold=reject_threshold)
