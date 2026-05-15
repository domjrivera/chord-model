#!/usr/bin/env bash
# Download and organize chord recognition datasets.
# Run from the repo root: bash scripts/download_data.sh
set -euo pipefail

DATA_DIR="data/raw"
mkdir -p "$DATA_DIR/billboard" "$DATA_DIR/isophonics"

echo "=== McGill Billboard Dataset ==="
echo "Manual download required (license requires registration):"
echo "  1. Visit https://ddmal.music.mcgill.ca/research/The_McGill_Billboard_Project_(Chord_Analysis_Dataset)/"
echo "  2. Download chord annotations (*.lab files)"
echo "  3. Place audio files under: $DATA_DIR/billboard/audio/"
echo "  4. Place .lab annotations under: $DATA_DIR/billboard/annotations/"
echo ""

echo "=== Isophonics Dataset ==="
echo "Manual download required:"
echo "  1. Visit http://isophonics.net/datasets"
echo "  2. Download Beatles, Queen, Carole King annotations"
echo "  3. Place audio under: $DATA_DIR/isophonics/audio/"
echo "  4. Place .lab files under: $DATA_DIR/isophonics/annotations/"
echo ""

echo "=== Preprocessing ==="
echo "After placing datasets, run:"
echo "  python scripts/preprocess.py --dataset billboard"
echo "  python scripts/preprocess.py --dataset isophonics"
echo "  python scripts/build_splits.py"
