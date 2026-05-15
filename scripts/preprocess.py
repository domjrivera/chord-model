"""
Preprocess a dataset: validate audio/label pairs exist, write a manifest CSV.

Usage:
    python scripts/preprocess.py --dataset billboard
    python scripts/preprocess.py --dataset isophonics
"""

import argparse
import os
import csv
import glob


DATASETS = {
    "billboard": {
        "audio_dir": "data/raw/billboard/audio",
        "label_dir": "data/raw/billboard/annotations",
        "audio_ext": ".mp3",
        "label_ext": ".lab",
    },
    "isophonics": {
        "audio_dir": "data/raw/isophonics/audio",
        "label_dir": "data/raw/isophonics/annotations",
        "audio_ext": ".mp3",
        "label_ext": ".lab",
    },
}


def build_manifest(dataset: str) -> str:
    cfg = DATASETS[dataset]
    audio_dir = cfg["audio_dir"]
    label_dir = cfg["label_dir"]
    aext = cfg["audio_ext"]
    lext = cfg["label_ext"]

    audio_files = sorted(glob.glob(os.path.join(audio_dir, f"**/*{aext}"), recursive=True))
    print(f"Found {len(audio_files)} audio files in {audio_dir}")

    rows = []
    missing = 0
    for audio_path in audio_files:
        stem = os.path.splitext(os.path.basename(audio_path))[0]
        # Search label dir recursively for matching stem
        matches = glob.glob(os.path.join(label_dir, f"**/{stem}{lext}"), recursive=True)
        if not matches:
            print(f"  MISSING label for: {stem}")
            missing += 1
            continue
        rows.append({"audio_path": audio_path, "label_path": matches[0]})

    out_path = f"data/raw/{dataset}_manifest.csv"
    os.makedirs("data/raw", exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["audio_path", "label_path"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} pairs to {out_path} ({missing} missing labels)")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=list(DATASETS.keys()), required=True)
    args = parser.parse_args()
    build_manifest(args.dataset)
