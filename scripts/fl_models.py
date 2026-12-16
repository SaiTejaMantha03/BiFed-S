"""PyTorch models and biometric verification helpers for BiFed-S Federated Learning.

Architecture rationale:
- Tree-based sklearn models (HistGradientBoostingClassifier, RandomForestClassifier)
  in `train_local_model.py` are effective standalone local baselines, but cannot be
  weight-averaged across clients in Federated Learning (FedAvg / FedProx).
- `BiometricProjectionNet` is a lightweight parametric neural network operating on
  L2-normalized embeddings (4096-d face / 192-d voice). It uses LayerNorm (no
  batch-dependent running stats that drift under non-IID FL) and an ArcFace
  angular-margin head matching the unit-hypersphere geometry of BiFed-S embeddings.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import auc, roc_curve


class ArcFaceHead(nn.Module):
    """Additive Angular Margin (ArcFace) classification head on unit-norm embeddings."""

    def __init__(
        self,
        emb_dim: int,
        num_classes: int,
        scale: float = 30.0,
        margin: float = 0.20,
    ) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.num_classes = num_classes
        self.scale = scale
        self.margin = margin

        self.weight = nn.Parameter(torch.empty(num_classes, emb_dim))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(
        self, embeddings: torch.Tensor, labels: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        w_norm = F.normalize(self.weight, p=2, dim=1)
        cos_theta = F.linear(embeddings, w_norm).clamp(-1.0 + 1e-6, 1.0 - 1e-6)

        if labels is None or self.margin <= 0.0:
            return cos_theta * self.scale

        sin_theta = torch.sqrt((1.0 - cos_theta.pow(2)).clamp(min=1e-8))
        phi = cos_theta * self.cos_m - sin_theta * self.sin_m
        phi = torch.where(cos_theta > self.th, phi, cos_theta - self.mm)

        one_hot = torch.zeros_like(cos_theta)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)

        logits = torch.where(one_hot.bool(), phi, cos_theta) * self.scale
        return logits


class BiometricProjectionNet(nn.Module):
    """Federated local/central embedding projection + ArcFace identity model.

    Uses LayerNorm instead of BatchNorm so federated aggregation (FedAvg/FedProx)
    stays numerically consistent under non-IID client identity distributions.
    """

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        hidden_dim: int = 256,
        emb_dim: int = 128,
        dropout: float = 0.2,
        scale: float = 30.0,
        margin: float = 0.20,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.emb_dim = emb_dim

        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, emb_dim),
        )
        self.head = ArcFaceHead(
            emb_dim=emb_dim,
            num_classes=num_classes,
            scale=scale,
            margin=margin,
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = F.normalize(x, p=2, dim=-1)
        z = self.encoder(x)
        return F.normalize(z, p=2, dim=-1)

    def forward(
        self, x: torch.Tensor, labels: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        logits = self.head(z, labels=labels)
        return logits, z


def compute_verification_metrics(
    genuine_scores: np.ndarray, impostor_scores: np.ndarray
) -> Dict[str, float]:
    """Compute ROC-AUC, EER, d-prime, and TAR @ FAR benchmarks."""
    y_true = np.concatenate(
        [np.ones_like(genuine_scores), np.zeros_like(impostor_scores)]
    )
    y_scores = np.concatenate([genuine_scores, impostor_scores])

    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1.0 - tpr
    eer_idx = int(np.nanargmin(np.abs(fpr - fnr)))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    eer_thresh = float(thresholds[eer_idx])
    roc_auc = float(auc(fpr, tpr))

    def _tar_at_far(target_far: float) -> float:
        valid = np.where(fpr <= target_far)[0]
        return float(tpr[valid[-1]]) if len(valid) > 0 else 0.0

    gen_mean, gen_std = float(np.mean(genuine_scores)), float(np.std(genuine_scores))
    imp_mean, imp_std = float(np.mean(impostor_scores)), float(np.std(impostor_scores))
    denom = math.sqrt(0.5 * (gen_std ** 2 + imp_std ** 2)) + 1e-12
    d_prime = abs(gen_mean - imp_mean) / denom

    return {
        "roc_auc": roc_auc,
        "eer": eer,
        "eer_threshold": eer_thresh,
        "tar_at_far_1pct": _tar_at_far(0.01),
        "tar_at_far_01pct": _tar_at_far(0.001),
        "tar_at_far_001pct": _tar_at_far(0.0001),
        "d_prime": float(d_prime),
        "gen_mean": gen_mean,
        "imp_mean": imp_mean,
        "n_gen": int(len(genuine_scores)),
        "n_imp": int(len(impostor_scores)),
    }


def evaluate_cosine_verification(
    embeddings: np.ndarray,
    labels: np.ndarray,
    seed: int = 42,
    max_genuine: int = 20000,
) -> Dict[str, float]:
    """Build genuine & impostor cosine similarity trials on L2-normalized embeddings."""
    rng = np.random.default_rng(seed)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    embs = embeddings / norms

    by_id = {pid: embs[labels == pid] for pid in np.unique(labels)}
    gen_scores = []
    for pid, vecs in by_id.items():
        if len(vecs) >= 2:
            sims = np.dot(vecs, vecs.T)[np.triu_indices(len(vecs), k=1)]
            gen_scores.extend(sims.tolist())

    if len(gen_scores) > max_genuine:
        gen_scores = rng.choice(gen_scores, size=max_genuine, replace=False).tolist()

    pids = list(by_id.keys())
    imp_scores = []
    for _ in range(len(gen_scores) * 3):
        p1, p2 = rng.choice(pids, size=2, replace=False)
        e1 = by_id[p1][rng.integers(len(by_id[p1]))]
        e2 = by_id[p2][rng.integers(len(by_id[p2]))]
        imp_scores.append(float(np.dot(e1, e2)))

    return compute_verification_metrics(
        np.asarray(gen_scores, dtype=np.float64),
        np.asarray(imp_scores, dtype=np.float64),
    )


def evaluate_multimodal_fusion(
    face_embs: np.ndarray,
    face_labels: np.ndarray,
    voice_embs: np.ndarray,
    voice_labels: np.ndarray,
    w_face: float = 0.55,
    w_voice: float = 0.45,
    n_trials: int = 15000,
    seed: int = 42,
) -> Dict[str, float]:
    """Evaluate weighted min-max score-level fusion across aligned test identities."""
    rng = np.random.default_rng(seed)

    def _norm(arr: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(arr, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return arr / n

    f_embs = _norm(face_embs)
    v_embs = _norm(voice_embs)
    f_by_id = {pid: f_embs[face_labels == pid] for pid in np.unique(face_labels)}
    v_by_id = {pid: v_embs[voice_labels == pid] for pid in np.unique(voice_labels)}
    common = sorted(set(f_by_id.keys()) & set(v_by_id.keys()))
    eligible = [pid for pid in common if len(f_by_id[pid]) >= 2 and len(v_by_id[pid]) >= 2]

    gen_f, gen_v = [], []
    for _ in range(n_trials):
        pid = rng.choice(eligible)
        i_f = rng.choice(len(f_by_id[pid]), size=2, replace=False)
        i_v = rng.choice(len(v_by_id[pid]), size=2, replace=False)
        gen_f.append(float(np.dot(f_by_id[pid][i_f[0]], f_by_id[pid][i_f[1]])))
        gen_v.append(float(np.dot(v_by_id[pid][i_v[0]], v_by_id[pid][i_v[1]])))

    imp_f, imp_v = [], []
    for _ in range(n_trials * 2):
        p1, p2 = rng.choice(common, size=2, replace=False)
        e1_f = f_by_id[p1][rng.integers(len(f_by_id[p1]))]
        e2_f = f_by_id[p2][rng.integers(len(f_by_id[p2]))]
        e1_v = v_by_id[p1][rng.integers(len(v_by_id[p1]))]
        e2_v = v_by_id[p2][rng.integers(len(v_by_id[p2]))]
        imp_f.append(float(np.dot(e1_f, e2_f)))
        imp_v.append(float(np.dot(e1_v, e2_v)))

    gen_f_arr = np.asarray(gen_f, dtype=np.float64)
    imp_f_arr = np.asarray(imp_f, dtype=np.float64)
    gen_v_arr = np.asarray(gen_v, dtype=np.float64)
    imp_v_arr = np.asarray(imp_v, dtype=np.float64)

    f_all = np.concatenate([gen_f_arr, imp_f_arr])
    v_all = np.concatenate([gen_v_arr, imp_v_arr])
    f_span = max(float(f_all.max() - f_all.min()), 1e-12)
    v_span = max(float(v_all.max() - v_all.min()), 1e-12)

    f_min, f_max = float(f_all.min()), float(f_all.max())
    v_min, v_max = float(v_all.min()), float(v_all.max())
    gen_fused = w_face * ((gen_f_arr - f_min) / f_span) + w_voice * (
        (gen_v_arr - v_min) / v_span
    )
    imp_fused = w_face * ((imp_f_arr - f_min) / f_span) + w_voice * (
        (imp_v_arr - v_min) / v_span
    )
    metrics = compute_verification_metrics(gen_fused, imp_fused)
    metrics.update(
        {
            "w_face": float(w_face),
            "w_voice": float(w_voice),
            "face_min": f_min,
            "face_max": f_max,
            "voice_min": v_min,
            "voice_max": v_max,
        }
    )
    return metrics
