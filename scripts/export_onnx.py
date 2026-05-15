"""
Export trained ChordNet to ONNX for CPU inference in Dissect Studio.

Usage:
    python scripts/export_onnx.py --checkpoint checkpoints/best.pt --output exports/chord_model.onnx
"""

import argparse
import os
import torch
import yaml

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.chord_net import ChordNet
from src.data.vocab import NUM_CLASSES


def export(checkpoint_path: str, output_path: str, opset: int = 17):
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    cfg = ckpt.get("config", {})

    model_cfg = cfg.get("model", {})
    audio_cfg = cfg.get("audio", {})

    model = ChordNet(
        n_bins=model_cfg.get("cqt_bins", 84),
        context=audio_cfg.get("context_frames", 21),
        cnn_channels=model_cfg.get("cnn_channels", [32, 64, 128]),
        lstm_hidden=model_cfg.get("lstm_hidden", 256),
        lstm_layers=model_cfg.get("lstm_layers", 2),
        lstm_dropout=0.0,  # disable dropout for inference
    )
    model.load_state_dict(ckpt["model"])
    model.eval()

    # Trace just the CNN+LSTM portion (CRF decoding handled separately in Python)
    # Input: (batch, T, 1, n_bins, context)
    n_bins = model_cfg.get("cqt_bins", 84)
    context = audio_cfg.get("context_frames", 21)
    dummy_input = torch.zeros(1, 50, 1, n_bins, context)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    torch.onnx.export(
        model.cnn_lstm.__func__.__get__(model),  # bound method
        dummy_input,
        output_path,
        opset_version=opset,
        input_names=["frames"],
        output_names=["emissions"],
        dynamic_axes={
            "frames": {0: "batch", 1: "seq_len"},
            "emissions": {0: "batch", 1: "seq_len"},
        },
    )
    print(f"Exported to {output_path}")
    print(f"  Input shape: (batch, T, 1, {n_bins}, {context})")
    print(f"  Output shape: (batch, T, {NUM_CLASSES})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="exports/chord_model.onnx")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    export(args.checkpoint, args.output, args.opset)
