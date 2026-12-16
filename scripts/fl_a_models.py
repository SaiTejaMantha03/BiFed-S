"""Option A (end-to-end) client models for BiFed-S federated learning.

Each client model is a single trainable network that maps raw inputs to a
biometric embedding and then to identity logits via an ArcFace head:

    raw face image / raw voice waveform
        -> FRONT (trainable embedding backbone)
        -> projection MLP (LayerNorm/GELU)
        -> L2-normalized embedding
        -> ArcFace head (training only; drop at inference)

Fronts
------
Face:
  * ``smallcnn`` : lightweight CNN for CPU / smoke runs (160x160 RGB).
  * ``facenet``  : InceptionResnetV1 (VGGFace2) from facenet-pytorch, trainable.
Voice:
  * ``smallcnn`` : log-mel front-end + small CNN (CPUn friendly).
  * ``ecapa``    : SpeechBrain ECAPA-TDNN encoder (192-d), trainable.

The federated server only exchanges model weights; raw data stays on clients.
"""
from __future__ import annotations

import os
import warnings
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # reuse the existing ArcFace head
    from fl_models import ArcFaceHead
except Exception:  # pragma: no cover
    from scripts.fl_models import ArcFaceHead


# ---------------------------------------------------------------------------
# Small CPU-friendly fronts
# ---------------------------------------------------------------------------
class SmallFaceNet(nn.Module):
    """Tiny CNN front for 160x160 RGB faces -> 256-d embedding."""

    def __init__(self, emb_dim: int = 256) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, stride=1, padding=1),
            nn.GroupNorm(8, 256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(256, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x).flatten(1)
        return self.fc(x)


class FacenetFront(nn.Module):
    """Trainable InceptionResnetV1 (VGGFace2) front from facenet-pytorch."""

    def __init__(self, emb_dim: int = 512, pretrained: bool = True) -> None:
        super().__init__()
        try:
            from facenet_pytorch import InceptionResnetV1
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "facenet-pytorch is required for --face-backbone facenet. "
                "Install it in the project venv (`pip install facenet-pytorch`)."
            ) from e
        self.emb_dim = emb_dim
        # classify=False: forward() returns the L2-normalized 512-d embedding
        # after last_linear(1792->512) + last_bn (no classification logits).
        self.net = InceptionResnetV1(
            pretrained="vggface2" if pretrained else None,
            classify=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # facenet expects 160x160; call forward directly on the backbone
        return self.net(x)


class SmallVoiceNet(nn.Module):
    """Log-mel spectrogram front + small CNN -> 192-d embedding.

    Accepts waveforms shaped ``(B, T)`` (16 kHz, mono) or ``(B, 1, T)``.
    """

    def __init__(self, emb_dim: int = 192, sample_rate: int = 16000) -> None:
        super().__init__()
        try:
            import torchaudio
        except Exception as e:  # pragma: no cover
            raise ImportError("torchaudio is required for the voice front.") from e
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=400,
            hop_length=160,
            n_mels=80,
        )
        self.db = torchaudio.transforms.AmplitudeToDB()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.GroupNorm(4, 32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(64, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.squeeze(1)  # (B, T)
        spec = self.db(self.mel(x)).unsqueeze(1)  # (B, 1, n_mels, frames)
        feat = self.features(spec).flatten(1)
        return self.fc(feat)


class EcapaFront(nn.Module):
    """Trainable SpeechBrain ECAPA-TDNN front -> 192-d embedding.

    Uses the locally cached ``pretrained_models/spkrec-ecapa-voxceleb`` files
    (downloaded by ``scripts/06_embed_voice.py``).
    """

    def __init__(
        self,
        savedir: str,
        source: str = "speechbrain/spkrec-ecapa-voxceleb",
        emb_dim: int = 192,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "speechbrain is required for --voice-backbone ecapa."
            ) from e
        if not os.path.isdir(savedir):
            raise FileNotFoundError(
                f"ECAPA pretrained dir not found: {savedir}. "
                "Run scripts/06_embed_voice.py once to download it."
            )
        self.emb_dim = emb_dim
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.classifier = EncoderClassifier.from_hparams(
                source=source,
                savedir=savedir,
                run_opts={"device": device},
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.squeeze(1)  # (B, T)
        wavs = x.float()
        lens = torch.ones(wavs.shape[0], device=wavs.device)
        mods = self.classifier.mods
        feats = mods.compute_features(wavs)
        feats = mods.mean_var_norm(feats, lens)
        emb = mods.embedding_model(feats, lens)
        if emb.dim() == 3:
            emb = emb.squeeze(1)
        return emb


# ---------------------------------------------------------------------------
# Full client model = front + projection + ArcFace head
# ---------------------------------------------------------------------------
class ClientModelA(nn.Module):
    """End-to-end client model: raw input -> front -> projection -> ArcFace."""

    def __init__(
        self,
        front: nn.Module,
        front_dim: int,
        num_classes: int,
        hidden_dim: int = 256,
        emb_dim: int = 128,
        dropout: float = 0.2,
        scale: float = 30.0,
        margin: float = 0.20,
    ) -> None:
        super().__init__()
        self.front = front
        self.front_dim = front_dim
        self.proj = nn.Sequential(
            nn.Linear(front_dim, hidden_dim),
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
        f = F.normalize(self.front(x), p=2, dim=-1)
        z = self.proj(f)
        return F.normalize(z, p=2, dim=-1)

    def forward(
        self, x: torch.Tensor, labels: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        logits = self.head(z, labels=labels)
        return logits, z


def set_trainable(module: nn.Module, trainable: bool) -> None:
    for p in module.parameters():
        p.requires_grad_(trainable)


def build_client_model(
    modality: str,
    num_classes: int,
    *,
    face_backbone: str = "smallcnn",
    voice_backbone: str = "smallcnn",
    trainable_front: bool = True,
    pretrained_face: bool = True,
    pretrained_dir: Optional[str] = None,
    hidden_dim: int = 256,
    emb_dim: int = 128,
    dropout: float = 0.2,
    arcface_scale: float = 30.0,
    arcface_margin: float = 0.20,
    device: str = "cpu",
) -> ClientModelA:
    """Build the Option-A client model for face or voice."""
    modality = modality.lower()
    if modality == "face":
        if face_backbone == "facenet":
            front = FacenetFront(pretrained=pretrained_face)
            front_dim = 512
        elif face_backbone == "smallcnn":
            front = SmallFaceNet(emb_dim=256)
            front_dim = 256
        else:
            raise ValueError(f"Unknown face backbone: {face_backbone}")
    elif modality == "voice":
        if voice_backbone == "ecapa":
            pretrained_dir = pretrained_dir or os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "pretrained_models",
                "spkrec-ecapa-voxceleb",
            )
            front = EcapaFront(savedir=pretrained_dir, device=device)
            front_dim = 192
        elif voice_backbone == "smallcnn":
            front = SmallVoiceNet(emb_dim=192)
            front_dim = 192
        else:
            raise ValueError(f"Unknown voice backbone: {voice_backbone}")
    else:
        raise ValueError(f"Unknown modality: {modality}")

    set_trainable(front, trainable_front)

    model = ClientModelA(
        front=front,
        front_dim=front_dim,
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        emb_dim=emb_dim,
        dropout=dropout,
        scale=arcface_scale,
        margin=arcface_margin,
    )
    return model.to(device)
