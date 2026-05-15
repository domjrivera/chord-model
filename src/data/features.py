"""
Audio feature extraction: log-CQT spectrogram.

Output shape per frame context window: (1, cqt_bins, context_frames)
"""

import numpy as np
import librosa


def extract_cqt(
    audio_path: str,
    sr: int = 22050,
    hop_length: int = 512,
    n_bins: int = 84,
    bins_per_octave: int = 12,
) -> np.ndarray:
    """Load audio and return log-magnitude CQT.

    Returns shape: (n_bins, n_frames)
    """
    y, _ = librosa.load(audio_path, sr=sr, mono=True)
    cqt = librosa.cqt(y, sr=sr, hop_length=hop_length, n_bins=n_bins,
                      bins_per_octave=bins_per_octave)
    log_cqt = librosa.amplitude_to_db(np.abs(cqt), ref=np.max)
    # Normalize to [0, 1]
    log_cqt = (log_cqt - log_cqt.min()) / (log_cqt.max() - log_cqt.min() + 1e-8)
    return log_cqt.astype(np.float32)


def frame_to_time(frame_idx: int, sr: int = 22050, hop_length: int = 512) -> float:
    return librosa.frames_to_time(frame_idx, sr=sr, hop_length=hop_length)


def make_context_windows(
    cqt: np.ndarray, context: int = 21
) -> np.ndarray:
    """Pad CQT and return sliding context windows.

    Input: (n_bins, n_frames)
    Output: (n_frames, 1, n_bins, context)
    """
    pad = context // 2
    padded = np.pad(cqt, ((0, 0), (pad, pad)), mode="edge")
    n_frames = cqt.shape[1]
    windows = np.stack(
        [padded[:, i : i + context] for i in range(n_frames)], axis=0
    )  # (n_frames, n_bins, context)
    return windows[:, np.newaxis, :, :]  # add channel dim
