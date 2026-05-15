"""
Chord evaluation metrics.

Primary metric: Weighted Chord Symbol Recall (WCSR) — the standard
MIREX metric. Measures fraction of audio duration correctly labeled.
"""

import numpy as np
from ..data.vocab import normalize_chord, chord_to_idx, idx_to_chord


def chord_symbol_recall(
    ref_labels: list[int],
    est_labels: list[int],
    hop_length: int = 512,
    sr: int = 22050,
) -> float:
    """Frame-level WCSR (each frame weighted equally, proportional to duration)."""
    assert len(ref_labels) == len(est_labels), "Label sequences must match in length"
    if len(ref_labels) == 0:
        return 0.0
    correct = sum(r == e for r, e in zip(ref_labels, est_labels))
    return correct / len(ref_labels)


def root_recall(ref_labels: list[int], est_labels: list[int]) -> float:
    """Fraction of frames where root note matches (ignoring quality)."""
    def root_of(idx: int) -> str:
        chord = idx_to_chord(idx)
        return chord.split(":")[0] if ":" in chord else chord

    if len(ref_labels) == 0:
        return 0.0
    correct = sum(root_of(r) == root_of(e) for r, e in zip(ref_labels, est_labels))
    return correct / len(ref_labels)


def thirds_recall(ref_labels: list[int], est_labels: list[int]) -> float:
    """Fraction of frames where root + third match (maj vs min distinction)."""
    def thirds_of(idx: int) -> tuple[str, str]:
        chord = idx_to_chord(idx)
        if ":" not in chord:
            return chord, "maj"
        root, qual = chord.split(":", 1)
        third = "min" if qual in ("min", "min7", "dim") else "maj"
        return root, third

    if len(ref_labels) == 0:
        return 0.0
    correct = sum(thirds_of(r) == thirds_of(e) for r, e in zip(ref_labels, est_labels))
    return correct / len(ref_labels)


def evaluate_song(
    ref_labels: list[int], est_labels: list[int]
) -> dict[str, float]:
    return {
        "wcsr": chord_symbol_recall(ref_labels, est_labels),
        "root_recall": root_recall(ref_labels, est_labels),
        "thirds_recall": thirds_recall(ref_labels, est_labels),
    }


def evaluate_dataset(
    results: list[dict[str, float]]
) -> dict[str, float]:
    """Average per-song metrics across the dataset."""
    if not results:
        return {}
    keys = results[0].keys()
    return {k: float(np.mean([r[k] for r in results])) for k in keys}
