"""
Merge dataset manifests and create train/val/test CSV splits.

Usage:
    python scripts/build_splits.py --val-ratio 0.1 --test-ratio 0.1 --seed 42
"""

import argparse
import os
import glob
import pandas as pd
from sklearn.model_selection import train_test_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifests = glob.glob("data/raw/*_manifest.csv")
    if not manifests:
        print("No manifests found. Run preprocess.py first.")
        return

    dfs = [pd.read_csv(m) for m in manifests]
    df = pd.concat(dfs, ignore_index=True)
    print(f"Total pairs: {len(df)}")

    train_val, test = train_test_split(df, test_size=args.test_ratio, random_state=args.seed)
    val_ratio_adj = args.val_ratio / (1.0 - args.test_ratio)
    train, val = train_test_split(train_val, test_size=val_ratio_adj, random_state=args.seed)

    os.makedirs("data/splits", exist_ok=True)
    train.to_csv("data/splits/train.csv", index=False)
    val.to_csv("data/splits/val.csv", index=False)
    test.to_csv("data/splits/test.csv", index=False)

    print(f"train: {len(train)}, val: {len(val)}, test: {len(test)}")


if __name__ == "__main__":
    main()
