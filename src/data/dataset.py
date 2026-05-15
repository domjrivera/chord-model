"""
PyTorch Dataset for chord recognition.

Reads a CSV manifest with columns: audio_path, label_path
Label files are Mirex-format .lab files: start_time end_time chord_label
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import librosa

from .vocab import chord_to_idx, NUM_CLASSES
from .features import extract_cqt, make_context_windows


def parse_lab_file(lab_path: str) -> list[tuple[float, float, str]]:
    """Parse a .lab annotation file into (start, end, chord) tuples."""
    segments = []
    with open(lab_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 3:
                segments.append((float(parts[0]), float(parts[1]), parts[2]))
    return segments


def align_labels(
    segments: list[tuple[float, float, str]],
    n_frames: int,
    sr: int = 22050,
    hop_length: int = 512,
) -> np.ndarray:
    """Assign a chord index to each CQT frame based on annotation segments."""
    labels = np.zeros(n_frames, dtype=np.int64)
    for start, end, chord in segments:
        start_frame = int(librosa.time_to_frames(start, sr=sr, hop_length=hop_length))
        end_frame = int(librosa.time_to_frames(end, sr=sr, hop_length=hop_length))
        start_frame = max(0, start_frame)
        end_frame = min(n_frames, end_frame)
        labels[start_frame:end_frame] = chord_to_idx(chord)
    return labels


class ChordDataset(Dataset):
    """Frame-level chord dataset.

    Each item is a context window (1, n_bins, context_frames) with a single label.
    """

    def __init__(
        self,
        manifest_csv: str,
        sr: int = 22050,
        hop_length: int = 512,
        n_bins: int = 84,
        context: int = 21,
        augment: bool = False,
        pitch_shift_range: tuple[int, int] = (-2, 2),
    ):
        self.df = pd.read_csv(manifest_csv)
        self.sr = sr
        self.hop_length = hop_length
        self.n_bins = n_bins
        self.context = context
        self.augment = augment
        self.pitch_shift_range = pitch_shift_range
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        # Pre-compute cumulative frame counts for __len__ and __getitem__
        self._frame_offsets: list[int] = []
        self._total_frames = 0
        for idx, row in self.df.iterrows():
            self._frame_offsets.append(self._total_frames)
            cqt, labels = self._load_item(int(idx))
            self._total_frames += len(labels)
            self._cache[int(idx)] = (cqt, labels)

    def _load_item(self, row_idx: int) -> tuple[np.ndarray, np.ndarray]:
        if row_idx in self._cache:
            return self._cache[row_idx]
        row = self.df.iloc[row_idx]
        shift = 0
        if self.augment:
            shift = np.random.randint(self.pitch_shift_range[0], self.pitch_shift_range[1] + 1)
        cqt = extract_cqt(
            row["audio_path"],
            sr=self.sr,
            hop_length=self.hop_length,
            n_bins=self.n_bins,
        )
        if shift != 0:
            # Pitch shift by rolling CQT bins (approximation, avoids re-loading audio)
            bins_per_semitone = self.n_bins // 84  # typically 1
            cqt = np.roll(cqt, shift * bins_per_semitone, axis=0)

        n_frames = cqt.shape[1]
        segments = parse_lab_file(row["label_path"])
        labels = align_labels(segments, n_frames, self.sr, self.hop_length)
        return cqt, labels

    def __len__(self) -> int:
        return self._total_frames

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Find which song and which frame within that song
        row_idx = np.searchsorted(self._frame_offsets, idx, side="right") - 1
        frame_idx = idx - self._frame_offsets[row_idx]
        cqt, labels = self._cache[row_idx]

        windows = make_context_windows(cqt, self.context)
        x = torch.from_numpy(windows[frame_idx])
        y = torch.tensor(labels[frame_idx], dtype=torch.long)
        return x, y


class SongDataset(Dataset):
    """Sequence-level dataset — one full song per item (for BiLSTM+CRF).

    Each item is (T, 1, n_bins, context), labels (T,).
    """

    def __init__(
        self,
        manifest_csv: str,
        sr: int = 22050,
        hop_length: int = 512,
        n_bins: int = 84,
        context: int = 21,
        augment: bool = False,
        pitch_shift_range: tuple[int, int] = (-2, 2),
    ):
        self.df = pd.read_csv(manifest_csv)
        self.sr = sr
        self.hop_length = hop_length
        self.n_bins = n_bins
        self.context = context
        self.augment = augment
        self.pitch_shift_range = pitch_shift_range

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        shift = 0
        if self.augment:
            shift = np.random.randint(self.pitch_shift_range[0], self.pitch_shift_range[1] + 1)

        cqt = extract_cqt(row["audio_path"], sr=self.sr, hop_length=self.hop_length,
                           n_bins=self.n_bins)
        if shift != 0:
            bins_per_semitone = self.n_bins // 84
            cqt = np.roll(cqt, shift * bins_per_semitone, axis=0)

        n_frames = cqt.shape[1]
        segments = parse_lab_file(row["label_path"])
        labels = align_labels(segments, n_frames, self.sr, self.hop_length)

        windows = make_context_windows(cqt, self.context)
        x = torch.from_numpy(windows)       # (T, 1, n_bins, context)
        y = torch.tensor(labels, dtype=torch.long)  # (T,)
        return x, y
