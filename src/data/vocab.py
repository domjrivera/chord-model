"""
Chord vocabulary: 170 classes (25 roots × 6 qualities + N for no-chord).
Maps between chord string labels and integer indices.
"""

ROOTS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

QUALITIES = ["maj", "min", "maj7", "min7", "dom7", "dim", "aug", "sus2", "sus4", "5"]

NO_CHORD = "N"

_VOCAB: list[str] = [NO_CHORD]
for root in ROOTS:
    for quality in QUALITIES:
        _VOCAB.append(f"{root}:{quality}")

CHORD_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(_VOCAB)}
IDX_TO_CHORD: dict[int, str] = {i: c for c, i in CHORD_TO_IDX.items()}

NUM_CLASSES = len(_VOCAB)  # 121 (12 roots × 10 qualities + N)


# Normalize common alternate spellings to vocabulary keys
_ENHARMONIC = {
    "Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#",
}

_QUALITY_ALIASES = {
    "": "maj", "M": "maj", "major": "maj",
    "m": "min", "minor": "min",
    "7": "dom7",
    "M7": "maj7",
    "m7": "min7",
    "hdim7": "dim",  # half-diminished — map to dim for now
    "dim7": "dim",
    "power": "5",
}


def normalize_chord(chord_str: str) -> str:
    """Convert a chord string to its canonical vocabulary key.

    Handles enharmonic spellings, quality aliases, and Mirex-style 'Root:Quality'.
    Returns 'N' for no-chord or unrecognized chords.
    """
    if chord_str in ("N", "X", "", "silence", "no-chord"):
        return NO_CHORD

    # Handle 'Root:Quality' Mirex format
    if ":" in chord_str:
        root_part, qual_part = chord_str.split(":", 1)
        # Strip slash bass note
        qual_part = qual_part.split("/")[0]
    else:
        # Parse root + suffix (e.g. 'Am7', 'Cmaj7', 'F#dim')
        i = 1
        if len(chord_str) > 1 and chord_str[1] in ("#", "b"):
            i = 2
        root_part = chord_str[:i]
        qual_part = chord_str[i:]

    root = _ENHARMONIC.get(root_part, root_part)
    quality = _QUALITY_ALIASES.get(qual_part, qual_part)

    key = f"{root}:{quality}"
    return key if key in CHORD_TO_IDX else NO_CHORD


def chord_to_idx(chord_str: str) -> int:
    return CHORD_TO_IDX.get(normalize_chord(chord_str), 0)


def idx_to_chord(idx: int) -> str:
    return IDX_TO_CHORD.get(idx, NO_CHORD)
