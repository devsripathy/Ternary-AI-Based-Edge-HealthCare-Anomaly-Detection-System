import torch
import torch.nn as nn


class MultiVitalFP32Net(nn.Module):
    """
    Lightweight temporal 1D-CNN FP32 baseline operating directly on
    prepared window sequences X of shape (B, seq_len, num_features).
    Designed for straightforward {-1, 0, +1} ternary conversion in Step 6.
    """

    def __init__(
        self,
        num_features: int,
        num_classes: int = 5,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()

        # First layer stays FP32 even after ternary conversion
        self.stem = nn.Sequential(
            nn.Conv1d(num_features, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )

        # Hidden temporal conv blocks (candidates for ternary weight quantization)
        self.encoder = nn.Sequential(
            nn.Conv1d(32, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(48),
            nn.ReLU(inplace=True),
            nn.Conv1d(48, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )

        # Classification head (kept FP32 in TNNs to preserve logit dynamic range)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(64, 32, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, seq_len, num_features) -> transpose to (B, num_features, seq_len)
        h = x.transpose(1, 2)
        h = self.stem(h)
        h = self.encoder(h).squeeze(-1)
        return self.classifier(h)
