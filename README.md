# chord-model

A trained chord recognition model targeting commercial-grade accuracy (competitive with Chordify).

## Architecture

CNN + BiLSTM + CRF pipeline:
- **Input**: log-magnitude CQT spectrogram (84 bins, 6 octaves, hop=512)
- **CNN**: 3 conv layers extract local timbral patterns
- **BiLSTM**: 2 layers capture temporal chord context
- **CRF**: sequence-level decoding enforces musically valid transitions

Output: one of 170 chord classes (25 majors/minors × qualities + no-chord)

## Chord Vocabulary

Root notes × {maj, min, maj7, min7, dom7, dim, aug, sus2, sus4, power} + N (no chord) = ~170 classes

## Datasets

| Dataset | Size | Format | Notes |
|---------|------|--------|-------|
| McGill Billboard | ~890 songs | `.lab` annotations | Mix of genres, beat-level labels |
| Isophonics | ~200 songs | `.lab` annotations | Beatles, Queen, Carole King |
| Synthesized MIDI | variable | generated | Augmentation via chord progressions |

## Setup

```bash
# Clone and install
git clone https://github.com/domjrivera/chord-model.git
cd chord-model
pip install -r requirements.txt

# Download datasets (see scripts/download_data.sh)
bash scripts/download_data.sh

# Train
python src/train/train.py --config configs/default.yaml

# Export to ONNX
python scripts/export_onnx.py --checkpoint checkpoints/best.pt --output exports/chord_model.onnx
```

## Training

Recommended: AWS g4dn.xlarge (T4 GPU, ~$0.16/hr spot)

```bash
# Estimated cost per full training run
# ~5–15 epochs × ~30 min/epoch = 2.5–7.5 hrs ≈ $0.40–$1.20 spot
```

## Inference

The exported ONNX model runs on CPU for server-side inference in Dissect Studio's `chordService.ts`.

```python
import onnxruntime as ort
session = ort.InferenceSession("exports/chord_model.onnx")
```

## Evaluation

Target: **MIREX chord recognition metric ≥ 75% weighted chord symbol recall (WCSR)**
Baseline (current librosa pipeline): ~55–60% estimated

## Project Structure

```
chord-model/
├── configs/         # Training hyperparameters (YAML)
├── data/
│   ├── raw/         # Downloaded datasets (gitignored)
│   ├── processed/   # Preprocessed CQT frames + labels
│   └── splits/      # train/val/test CSV manifests
├── exports/         # ONNX exports for deployment
├── notebooks/       # EDA and experiment notebooks
├── scripts/         # Data download, preprocessing, export
├── src/
│   ├── data/        # Dataset classes, augmentation
│   ├── eval/        # Evaluation metrics (WCSR, chord accuracy)
│   ├── models/      # CNN, BiLSTM, CRF model definitions
│   └── train/       # Training loop, checkpointing
└── checkpoints/     # Saved model weights (gitignored)
```
