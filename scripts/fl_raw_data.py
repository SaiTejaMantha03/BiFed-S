"""Raw dataset loaders for Option A (end-to-end) federated training.

Face data: ``data/FaceDB/<session>/*.jpg`` with filenames like ``2P001M101.jpg``
  -> person id = part before M/E/K (``2P001``).
Voice data: ``data/VoiceDB/English/<session>/*.WAV`` with filenames like
  ``1P001E100.WAV`` -> person id = part before E (``1P001``).

Both loaders return fixed-shape tensors:
  * face  : float32 ``(3, 160, 160)`` normalized to [-1, 1]
  * voice : float32 ``(T,)`` at 16 kHz, padded/truncated to ``max_seconds``

Synthetic generators are included so the federated loop can be smoke-tested
on any machine without the raw datasets.
"""
from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

IMG_SIZE = 160
SAMPLE_RATE = 16000
MAX_SECONDS = 3.0
MAX_SAMPLES = int(SAMPLE_RATE * MAX_SECONDS)


# ---------------------------------------------------------------------------
# Filename -> person id
# ---------------------------------------------------------------------------
def face_person_id(filename: str) -> str:
    base = os.path.splitext(os.path.basename(filename))[0]
    for i, c in enumerate(base):
        if c in ("M", "E", "K") and i > 0:
            return base[:i]
    return base


def voice_person_id(filename: str) -> str:
    base = os.path.splitext(os.path.basename(filename))[0]
    m = re.match(r"^(.+?)E\d+", base)
    if m:
        return m.group(1)
    return base.split("E")[0]


# ---------------------------------------------------------------------------
# File indexing
# ---------------------------------------------------------------------------
def index_face_files(root: str) -> List[Tuple[str, str]]:
    """Return list of (path, person_id) for all face images under root."""
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Face data directory not found: {root}")
    out: List[Tuple[str, str]] = []
    for dirpath, _, filenames in os.walk(root):
        for f in sorted(filenames):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                out.append((os.path.join(dirpath, f), face_person_id(f)))
    if not out:
        raise FileNotFoundError(f"No face images found under {root}")
    return out


def index_voice_files(root: str) -> List[Tuple[str, str]]:
    """Return list of (path, person_id) for all WAV files under root."""
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Voice data directory not found: {root}")
    out: List[Tuple[str, str]] = []
    for dirpath, _, filenames in os.walk(root):
        for f in sorted(filenames):
            if f.upper().endswith(".WAV"):
                out.append((os.path.join(dirpath, f), voice_person_id(f)))
    if not out:
        raise FileNotFoundError(f"No WAV files found under {root}")
    return out


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
def _load_face(path: str, img_size: int = IMG_SIZE) -> torch.Tensor:
    from PIL import Image

    img = Image.open(path).convert("RGB").resize((img_size, img_size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5  # [-1, 1]
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _load_voice(path: str, target_sr: int = SAMPLE_RATE, max_samples: int = MAX_SAMPLES) -> torch.Tensor:
    import soundfile as sf

    data, sr = sf.read(path, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    wav = torch.from_numpy(np.asarray(data, dtype=np.float32))
    if sr != target_sr:
        import torchaudio.functional as AF

        wav = AF.resample(wav, orig_freq=sr, new_freq=target_sr)
    if wav.numel() >= max_samples:
        wav = wav[:max_samples]
    else:
        wav = torch.nn.functional.pad(wav, (0, max_samples - wav.numel()))
    return wav


class RawFaceDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Tuple[str, str]],
        label_map: Dict[str, int],
        img_size: int = IMG_SIZE,
        augment: bool = False,
    ) -> None:
        self.samples = list(samples)
        self.label_map = label_map
        self.img_size = img_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, pid = self.samples[idx]
        x = _load_face(path, self.img_size)
        if self.augment and torch.rand(1).item() < 0.5:
            x = torch.flip(x, dims=[2])  # horizontal flip
        return x, int(self.label_map[pid])


class RawVoiceDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Tuple[str, str]],
        label_map: Dict[str, int],
        target_sr: int = SAMPLE_RATE,
        max_samples: int = MAX_SAMPLES,
    ) -> None:
        self.samples = list(samples)
        self.label_map = label_map
        self.target_sr = target_sr
        self.max_samples = max_samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, pid = self.samples[idx]
        x = _load_voice(path, self.target_sr, self.max_samples)
        return x, int(self.label_map[pid])


# ---------------------------------------------------------------------------
# Splitting / label mapping / partitioning helpers
# ---------------------------------------------------------------------------
def stratified_split(
    samples: Sequence[Tuple[str, str]],
    test_size: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """Sample-level stratified split by identity (matches shipped 90/10 setup)."""
    samples = list(samples)
    labels = [pid for _, pid in samples]
    idx = np.arange(len(samples))
    counts: Dict[str, int] = {}
    for lab in labels:
        counts[lab] = counts.get(lab, 0) + 1
    can_stratify = min(counts.values()) >= 2 and len(counts) >= 2
    try:
        tr_idx, te_idx = train_test_split(
            idx,
            test_size=test_size,
            random_state=seed,
            stratify=labels if can_stratify else None,
        )
    except ValueError:
        tr_idx, te_idx = train_test_split(idx, test_size=test_size, random_state=seed)
    return [samples[i] for i in tr_idx], [samples[i] for i in te_idx]


def build_label_map(*sample_lists: Sequence[Tuple[str, str]]) -> Dict[str, int]:
    pids = sorted({pid for samples in sample_lists for _, pid in samples})
    return {pid: i for i, pid in enumerate(pids)}


def partition_indices(
    labels: np.ndarray,
    num_clients: int,
    strategy: str = "dirichlet",
    alpha: float = 0.5,
    seed: int = 42,
) -> List[np.ndarray]:
    """Reuse the same partitioning logic as the embedding-based FL trainer."""
    try:
        from train_federated_central import partition_clients
    except Exception:
        from scripts.train_federated_central import partition_clients
    return partition_clients(
        labels, num_clients=num_clients, strategy=strategy, alpha=alpha, seed=seed
    )


# ---------------------------------------------------------------------------
# Synthetic datasets (for smoke tests)
# ---------------------------------------------------------------------------
class SyntheticFaceDataset(Dataset):
    """Class-patterned synthetic images to exercise the face model/FL loop."""

    def __init__(
        self,
        num_classes: int,
        n_per_class: int,
        img_size: int = IMG_SIZE,
        seed: int = 0,
    ) -> None:
        self.num_classes = num_classes
        self.n_per_class = n_per_class
        self.img_size = img_size
        self.seed = seed
        self.samples: List[Tuple[int, int]] = []
        for c in range(num_classes):
            for j in range(n_per_class):
                self.samples.append((c, j))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        c, j = self.samples[idx]
        rng = np.random.default_rng(self.seed + idx * 7919 + c * 131)
        base = np.zeros((3, self.img_size, self.img_size), dtype=np.float32)
        # class-specific colour + spatial pattern
        colour = np.array(
            [
                (c % 3) / 2.0,
                ((c // 3) % 3) / 2.0,
                ((c // 9) % 3) / 2.0,
            ],
            dtype=np.float32,
        )
        base += colour[:, None, None] - 0.5
        cy = int(rng.integers(40, self.img_size - 40))
        cx = int(rng.integers(40, self.img_size - 40))
        base[:, cy - 12 : cy + 12, cx - 12 : cx + 12] += 0.6
        base += rng.normal(0, 0.15, size=base.shape).astype(np.float32)
        base = np.clip(base, -1, 1)
        return torch.from_numpy(base), int(c)


class SyntheticVoiceDataset(Dataset):
    """Class-patterned synthetic waveforms (distinct tone + amplitude bumps)."""

    def __init__(
        self,
        num_classes: int,
        n_per_class: int,
        n_samples: int = MAX_SAMPLES,
        seed: int = 0,
    ) -> None:
        self.num_classes = num_classes
        self.n_per_class = n_per_class
        self.n_samples = n_samples
        self.seed = seed

    def __len__(self) -> int:
        return self.num_classes * self.n_per_class

    def __getitem__(self, idx: int):
        c = idx // self.n_per_class
        rng = np.random.default_rng(self.seed + idx * 104729 + c * 17)
        t = torch.arange(self.n_samples, dtype=torch.float32) / SAMPLE_RATE
        freq = 120.0 + 55.0 * (c % self.num_classes)
        phase = float(rng.uniform(0, 2 * np.pi))
        wav = 0.4 * torch.sin(2 * np.pi * freq * t + phase)
        wav += 0.15 * torch.sin(2 * np.pi * (2 * freq) * t)
        # class-specific envelope bump
        centre = int((0.2 + 0.6 * ((c * 37) % 10) / 10.0) * self.n_samples)
        wav[max(0, centre - 800) : min(self.n_samples, centre + 800)] += 0.3
        wav = wav + torch.from_numpy(
            rng.normal(0, 0.03, size=self.n_samples).astype(np.float32)
        )
        return wav, int(c)
