from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class TernaryQuantizeSTE(torch.autograd.Function):
    """
    Trained Ternary Quantization (TWN) forward pass with Straight-Through Estimator (STE).
    Maps full-precision latent weights W -> alpha * W_ternary, where W_ternary in {-1, 0, +1}.
    """

    @staticmethod
    def forward(ctx, weight: torch.Tensor, threshold_factor: float = 0.7) -> torch.Tensor:
        # Per-output-channel threshold: delta = 0.7 * mean(|W|)
        dims = tuple(range(1, weight.ndim))
        delta = threshold_factor * weight.abs().mean(dim=dims, keepdim=True)

        pos_mask = weight > delta
        neg_mask = weight < -delta
        nonzero_mask = pos_mask | neg_mask

        w_ternary = pos_mask.to(weight.dtype) - neg_mask.to(weight.dtype)

        # Optimal per-channel scaling factor alpha = mean(|W| where W_t != 0)
        nonzero_count = nonzero_mask.sum(dim=dims, keepdim=True).clamp(min=1)
        alpha = (weight.abs() * nonzero_mask).sum(dim=dims, keepdim=True) / nonzero_count

        ctx.save_for_backward(weight)
        return alpha * w_ternary

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (weight,) = ctx.saved_tensors
        # Clipped STE: pass gradients through for weights in [-1, 1]
        grad_input = grad_output.clone()
        grad_input[weight.abs() > 1.0] = 0.0
        return grad_input, None


def quantize_weights_ternary(
    weight: torch.Tensor, threshold_factor: float = 0.7
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return discrete {-1, 0, +1} int8 tensor and per-channel FP32 scaling factors alpha."""
    with torch.no_grad():
        dims = tuple(range(1, weight.ndim))
        delta = threshold_factor * weight.abs().mean(dim=dims, keepdim=True)
        pos_mask = weight > delta
        neg_mask = weight < -delta
        nonzero_mask = pos_mask | neg_mask

        w_int8 = (pos_mask.to(torch.int8) - neg_mask.to(torch.int8)).cpu()
        nonzero_count = nonzero_mask.sum(dim=dims, keepdim=True).clamp(min=1)
        alpha = ((weight.abs() * nonzero_mask).sum(dim=dims, keepdim=True) / nonzero_count).squeeze().cpu()
        return w_int8, alpha


class TernaryConv1d(nn.Conv1d):
    """1D Convolution with {-1, 0, +1} ternary weights during forward pass."""

    def __init__(self, *args, threshold_factor: float = 0.7, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.threshold_factor = threshold_factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q = TernaryQuantizeSTE.apply(self.weight, self.threshold_factor)
        return F.conv1d(
            x, w_q, self.bias, self.stride, self.padding, self.dilation, self.groups
        )


class TernaryLinear(nn.Linear):
    """Linear layer with {-1, 0, +1} ternary weights during forward pass."""

    def __init__(self, *args, threshold_factor: float = 0.7, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.threshold_factor = threshold_factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q = TernaryQuantizeSTE.apply(self.weight, self.threshold_factor)
        return F.linear(x, w_q, self.bias)


class MultiVitalTernaryNet(nn.Module):
    """
    Ternary Neural Network (TNN) counterpart to MultiVitalFP32Net.
    - First stem conv and final logit projection remain FP32.
    - Hidden temporal convolutions and dense feature layer use {-1, 0, +1} weights.
    """

    def __init__(
        self,
        num_features: int,
        num_classes: int = 5,
        dropout: float = 0.15,
        threshold_factor: float = 0.7,
    ) -> None:
        super().__init__()

        # FP32 input stem
        self.stem = nn.Sequential(
            nn.Conv1d(num_features, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )

        # Ternary hidden temporal encoder
        self.encoder = nn.Sequential(
            TernaryConv1d(32, 48, kernel_size=3, padding=1, bias=False, threshold_factor=threshold_factor),
            nn.BatchNorm1d(48),
            nn.ReLU(inplace=True),
            TernaryConv1d(48, 64, kernel_size=3, padding=1, bias=False, threshold_factor=threshold_factor),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )

        # Ternary hidden dense + FP32 output classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            TernaryLinear(64, 32, bias=False, threshold_factor=threshold_factor),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.transpose(1, 2)
        h = self.stem(h)
        h = self.encoder(h).squeeze(-1)
        return self.classifier(h)

    @classmethod
    def from_fp32(cls, fp32_model: nn.Module, num_features: int, num_classes: int = 5) -> "MultiVitalTernaryNet":
        """Initialize latent QAT weights directly from a trained MultiVitalFP32Net."""
        tnn = cls(num_features=num_features, num_classes=num_classes)
        tnn.load_state_dict(fp32_model.state_dict(), strict=True)
        return tnn


def pack_ternary_2bit(w_int8: torch.Tensor) -> bytes:
    """
    Pack {-1, 0, +1} int8 tensor into 2 bits per weight (4 weights per byte).
    Encoding: 0 -> 0b00, +1 -> 0b01, -1 -> 0b10.
    """
    flat = w_int8.flatten().tolist()
    code_map = {0: 0, 1: 1, -1: 2}
    codes = [code_map[int(v)] for v in flat]

    pad_len = (-len(codes)) % 4
    codes.extend([0] * pad_len)

    packed = bytearray(len(codes) // 4)
    for i in range(0, len(codes), 4):
        packed[i // 4] = (
            (codes[i] & 0x03)
            | ((codes[i + 1] & 0x03) << 2)
            | ((codes[i + 2] & 0x03) << 4)
            | ((codes[i + 3] & 0x03) << 6)
        )
    return bytes(packed)


def summarize_ternary_model(model: MultiVitalTernaryNet) -> dict[str, float]:
    """Compute sparsity (% zeros), FP32 vs 2-bit packed memory, and MAC reduction."""
    fp32_bytes = 0
    packed_bytes = 0
    ternary_total = 0
    ternary_zeros = 0

    for module in model.modules():
        if isinstance(module, (TernaryConv1d, TernaryLinear)):
            w_int8, alpha = quantize_weights_ternary(module.weight, module.threshold_factor)
            numel = w_int8.numel()
            ternary_total += numel
            ternary_zeros += int((w_int8 == 0).sum().item())
            fp32_bytes += numel * 4
            packed_bytes += len(pack_ternary_2bit(w_int8)) + alpha.numel() * 4
        elif isinstance(module, (nn.Conv1d, nn.Linear)):
            numel = module.weight.numel()
            fp32_bytes += numel * 4
            packed_bytes += numel * 4
            if module.bias is not None:
                fp32_bytes += module.bias.numel() * 4
                packed_bytes += module.bias.numel() * 4

    sparsity = ternary_zeros / max(ternary_total, 1)
    compression_ratio = fp32_bytes / max(packed_bytes, 1)
    return {
        "ternary_weight_count": float(ternary_total),
        "ternary_sparsity_zero_ratio": float(sparsity),
        "fp32_weight_bytes": float(fp32_bytes),
        "packed_tnn_bytes": float(packed_bytes),
        "memory_compression_ratio": float(compression_ratio),
    }
