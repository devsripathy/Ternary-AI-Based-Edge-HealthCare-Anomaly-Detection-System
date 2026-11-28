from pathlib import Path
import sys

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _module_root in (_PROJECT_ROOT, _PROJECT_ROOT / "src"):
    if _module_root.is_dir() and str(_module_root) not in sys.path:
        sys.path.insert(0, str(_module_root))

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.tnnvitals.models.fp32 import MultiVitalFP32Net
from src.tnnvitals.models.ternary import (
    MultiVitalTernaryNet,
    TernaryConv1d,
    TernaryLinear,
    pack_ternary_2bit,
    quantize_weights_ternary,
    summarize_ternary_model,
)
from src.tnnvitals.train import TrainConfig, train_fp32_model


def test_ternary_quantization_values_and_ste_gradients():
    layer = TernaryConv1d(16, 32, kernel_size=3, padding=1, bias=False)
    x = torch.randn(4, 16, 6, requires_grad=True)
    out = layer(x)
    out.sum().backward()

    assert layer.weight.grad is not None
    assert torch.isfinite(layer.weight.grad).all()

    w_int8, alpha = quantize_weights_ternary(layer.weight)
    unique_vals = set(w_int8.unique().tolist())
    assert unique_vals.issubset({-1, 0, 1})
    assert alpha.shape == (32,)
    assert (alpha >= 0).all()


def test_2bit_packing_and_compression_stats():
    w = torch.tensor([-1, 0, 1, -1, 1, 0, 0, 1], dtype=torch.int8)
    packed = pack_ternary_2bit(w)
    assert len(packed) == 2  # 8 weights * 2 bits = 16 bits = 2 bytes

    tnn = MultiVitalTernaryNet(num_features=24, num_classes=6)
    stats = summarize_ternary_model(tnn)
    assert stats["ternary_weight_count"] > 0
    assert 0.0 <= stats["ternary_sparsity_zero_ratio"] <= 1.0
    assert stats["memory_compression_ratio"] > 2.5


def test_fp32_to_tnn_warm_start_and_qat(tmp_path: Path):
    fp32 = MultiVitalFP32Net(num_features=24, num_classes=6)
    tnn = MultiVitalTernaryNet.from_fp32(fp32, num_features=24, num_classes=6)

    for m in tnn.modules():
        if isinstance(m, (TernaryConv1d, TernaryLinear)):
            w_int8, _ = quantize_weights_ternary(m.weight)
            assert set(w_int8.unique().tolist()).issubset({-1, 0, 1})

    x = torch.randn(48, 6, 24)
    y = torch.zeros(48, 6)
    y[:24, 0] = 1.0
    y[24:, 1] = 1.0

    loader = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=True)
    cfg = TrainConfig(epochs=2, lr=1e-3, checkpoint_path=tmp_path / "tnn.pt", device="cpu")
    trained_tnn, history = train_fp32_model(tnn, loader, loader, y, config=cfg)

    assert (tmp_path / "tnn.pt").exists()
    assert len(history.train_loss) == 2
    trained_tnn.eval()
