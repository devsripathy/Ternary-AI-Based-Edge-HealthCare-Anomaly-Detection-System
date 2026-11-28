import torch
import torch.nn as nn


class MultiVitalLoss(nn.Module):
    """Multi-label BCE loss with per-class positive weighting and sensor-fault emphasis."""

    def __init__(
        self,
        pos_weight: torch.Tensor | None = None,
        fault_class_idx: int = 4,
        fault_weight_multiplier: float = 1.5,
    ) -> None:
        super().__init__()
        self.fault_class_idx = fault_class_idx
        self.fault_weight_multiplier = fault_weight_multiplier
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")

    @staticmethod
    def compute_pos_weights(y_train: torch.Tensor, max_weight: float = 20.0) -> torch.Tensor:
        """Compute neg/pos ratio per class from training labels (N, C)."""
        pos_counts = y_train.sum(dim=0).clamp(min=1.0)
        neg_counts = (y_train.shape[0] - pos_counts).clamp(min=1.0)
        return (neg_counts / pos_counts).clamp(max=max_weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss_matrix = self.bce(logits, targets.float())
        loss_matrix[:, self.fault_class_idx] *= self.fault_weight_multiplier
        return loss_matrix.mean()
