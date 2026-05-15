"""
ChordNet: CNN + BiLSTM + CRF chord recognition model.

Input per frame: (batch, 1, n_bins, context_frames)
Output: sequence of chord class indices
"""

import torch
import torch.nn as nn
from torchcrf import CRF

from ..data.vocab import NUM_CLASSES


class CNNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel, padding=kernel // 2),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),  # pool frequency axis, not time
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ChordNet(nn.Module):
    """
    Processes one context window at a time through CNN, then sequences through BiLSTM.
    The CRF layer decodes the full sequence.

    Usage:
        model = ChordNet()
        # Training (sequence mode):
        emissions = model.cnn_lstm(x_seq)  # (batch, T, num_classes)
        loss = -model.crf(emissions, labels, mask)
        # Inference:
        preds = model.decode(x_seq)  # list of lists of ints
    """

    def __init__(
        self,
        n_bins: int = 84,
        context: int = 21,
        cnn_channels: list[int] = None,
        lstm_hidden: int = 256,
        lstm_layers: int = 2,
        lstm_dropout: float = 0.3,
        num_classes: int = NUM_CLASSES,
    ):
        super().__init__()
        cnn_channels = cnn_channels or [32, 64, 128]

        # CNN: reduces (1, n_bins, context) → (cnn_channels[-1], n_bins/8, context)
        layers: list[nn.Module] = []
        in_ch = 1
        for out_ch in cnn_channels:
            layers.append(CNNBlock(in_ch, out_ch))
            in_ch = out_ch
        self.cnn = nn.Sequential(*layers)

        # Compute flattened CNN output size
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_bins, context)
            cnn_out = self.cnn(dummy)
            cnn_flat = cnn_out.view(1, -1).shape[1]

        self.flatten = nn.Flatten(start_dim=1)

        self.lstm = nn.LSTM(
            input_size=cnn_flat,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout if lstm_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(lstm_hidden * 2, num_classes)
        self.crf = CRF(num_classes, batch_first=True)

    def _cnn_features(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch * T, 1, n_bins, context) → (batch * T, cnn_flat)"""
        return self.flatten(self.cnn(x))

    def cnn_lstm(self, x_seq: torch.Tensor) -> torch.Tensor:
        """x_seq: (batch, T, 1, n_bins, context) → emissions (batch, T, num_classes)"""
        batch, T, C, H, W = x_seq.shape
        x_flat = x_seq.view(batch * T, C, H, W)
        features = self._cnn_features(x_flat)         # (batch*T, cnn_flat)
        features = features.view(batch, T, -1)        # (batch, T, cnn_flat)
        lstm_out, _ = self.lstm(features)             # (batch, T, lstm_hidden*2)
        emissions = self.fc(lstm_out)                 # (batch, T, num_classes)
        return emissions

    def forward(
        self,
        x_seq: torch.Tensor,
        labels: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns negative log-likelihood (scalar) for training."""
        emissions = self.cnn_lstm(x_seq)
        return -self.crf(emissions, labels, mask=mask, reduction="mean")

    def decode(
        self,
        x_seq: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> list[list[int]]:
        """Viterbi decode. Returns list of label sequences."""
        emissions = self.cnn_lstm(x_seq)
        return self.crf.decode(emissions, mask=mask)
