"""
Training script for ChordNet.

Usage:
    python src/train/train.py --config configs/default.yaml
    python src/train/train.py --config configs/default.yaml --resume checkpoints/last.pt
"""

import argparse
import os
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

from ..data.dataset import SongDataset
from ..models.chord_net import ChordNet
from ..eval.metrics import evaluate_song, evaluate_dataset


def collate_songs(batch):
    """Pad variable-length songs to the longest in the batch."""
    xs, ys = zip(*batch)
    lengths = [x.shape[0] for x in xs]
    max_len = max(lengths)

    xs_padded = pad_sequence(
        [x for x in xs], batch_first=True
    )  # (B, T_max, 1, H, W)
    ys_padded = pad_sequence(
        [y for y in ys], batch_first=True, padding_value=0
    )  # (B, T_max)

    # Mask: True for real frames, False for padding
    mask = torch.zeros(len(batch), max_len, dtype=torch.bool)
    for i, l in enumerate(lengths):
        mask[i, :l] = True

    return xs_padded, ys_padded, mask


def train_epoch(model, loader, optimizer, device, grad_clip):
    model.train()
    total_loss = 0.0
    for x, y, mask in tqdm(loader, desc="train", leave=False):
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        optimizer.zero_grad()
        loss = model(x, y, mask=mask)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def val_epoch(model, loader, device):
    model.eval()
    total_loss = 0.0
    song_results = []
    for x, y, mask in tqdm(loader, desc="val  ", leave=False):
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        loss = model(x, y, mask=mask)
        total_loss += loss.item()

        preds = model.decode(x, mask=mask)
        for i, pred_seq in enumerate(preds):
            true_len = int(mask[i].sum().item())
            ref = y[i, :true_len].cpu().tolist()
            est = pred_seq[:true_len]
            from ..eval.metrics import evaluate_song
            song_results.append(evaluate_song(ref, est))

    avg_loss = total_loss / len(loader)
    metrics = evaluate_dataset(song_results)
    return avg_loss, metrics


def save_checkpoint(state, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Dataset
    train_ds = SongDataset(
        "data/splits/train.csv",
        sr=cfg["audio"]["sample_rate"],
        hop_length=cfg["model"]["cqt_hop"],
        n_bins=cfg["model"]["cqt_bins"],
        context=cfg["audio"]["context_frames"],
        augment=cfg["data"]["augmentation"].get("pitch_shift", False),
    )
    val_ds = SongDataset(
        "data/splits/val.csv",
        sr=cfg["audio"]["sample_rate"],
        hop_length=cfg["model"]["cqt_hop"],
        n_bins=cfg["model"]["cqt_bins"],
        context=cfg["audio"]["context_frames"],
        augment=False,
    )

    train_loader = DataLoader(
        train_ds, batch_size=cfg["training"]["batch_size"],
        shuffle=True, collate_fn=collate_songs, num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["training"]["batch_size"],
        shuffle=False, collate_fn=collate_songs, num_workers=4, pin_memory=True,
    )

    # Model
    model = ChordNet(
        n_bins=cfg["model"]["cqt_bins"],
        context=cfg["audio"]["context_frames"],
        cnn_channels=cfg["model"]["cnn_channels"],
        lstm_hidden=cfg["model"]["lstm_hidden"],
        lstm_layers=cfg["model"]["lstm_layers"],
        lstm_dropout=cfg["model"]["lstm_dropout"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["training"]["epochs"]
    )

    start_epoch = 1
    best_wcsr = 0.0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_wcsr = ckpt.get("best_wcsr", 0.0)
        print(f"Resumed from epoch {ckpt['epoch']}")

    ckpt_dir = cfg["checkpoint"]["dir"]

    for epoch in range(start_epoch, cfg["training"]["epochs"] + 1):
        train_loss = train_epoch(
            model, train_loader, optimizer, device,
            cfg["training"]["gradient_clip"]
        )
        val_loss, val_metrics = val_epoch(model, val_loader, device)
        scheduler.step()

        wcsr = val_metrics.get("wcsr", 0.0)
        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"WCSR={wcsr:.4f} | "
            f"root={val_metrics.get('root_recall', 0):.4f}"
        )

        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_wcsr": best_wcsr,
            "config": cfg,
        }
        save_checkpoint(state, os.path.join(ckpt_dir, "last.pt"))

        if wcsr > best_wcsr:
            best_wcsr = wcsr
            state["best_wcsr"] = best_wcsr
            save_checkpoint(state, os.path.join(ckpt_dir, "best.pt"))
            print(f"  -> New best WCSR: {best_wcsr:.4f}")


if __name__ == "__main__":
    main()
