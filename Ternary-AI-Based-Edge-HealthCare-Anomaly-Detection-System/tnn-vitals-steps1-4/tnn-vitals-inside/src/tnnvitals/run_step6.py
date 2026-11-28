from __future__ import annotations

import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from tnnvitals.config import PROCESSED_DIR, ROOT, load_config
from tnnvitals.metrics import evaluate_multilabel
from tnnvitals.models.fp32 import MultiVitalFP32Net
from tnnvitals.models.ternary import MultiVitalTernaryNet, summarize_ternary_model
from tnnvitals.train import TrainConfig, predict_loader, train_fp32_model


def _benchmark_latency_ms(model: torch.nn.Module, sample_x: torch.Tensor, runs: int = 200) -> float:
    model.eval()
    with torch.no_grad():
        for _ in range(20):
            _ = model(sample_x)
        start = time.perf_counter()
        for _ in range(runs):
            _ = model(sample_x)
        elapsed = time.perf_counter() - start
    return (elapsed / runs) * 1000.0


def main() -> None:
    cfg = load_config()
    results_dir = ROOT / "results"
    fp32_ckpt_path = results_dir / "fp32_best.pt"

    splits = {}
    for name in ("train", "val", "test"):
        d = np.load(PROCESSED_DIR / f"{name}.npz", allow_pickle=True)
        y_key = next(k for k in ("y", "Y", "labels") if k in d)
        splits[name] = (d["X"].astype(np.float32), d[y_key].astype(np.float32))

    x_train, y_train = splits["train"]
    x_val, y_val = splits["val"]
    x_test, y_test = splits["test"]

    num_features = x_train.shape[2]
    num_classes = y_train.shape[1]

    # Load trained Step 5 FP32 model to warm-start QAT
    fp32_model = MultiVitalFP32Net(num_features=num_features, num_classes=num_classes)
    if fp32_ckpt_path.exists():
        ckpt = torch.load(fp32_ckpt_path, map_location="cpu", weights_only=False)
        fp32_model.load_state_dict(ckpt["model_state_dict"])

    tnn_model = MultiVitalTernaryNet.from_fp32(
        fp32_model, num_features=num_features, num_classes=num_classes
    )

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=cfg.get("train", {}).get("batch_size", 64),
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val)),
        batch_size=128,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_test), torch.from_numpy(y_test)),
        batch_size=128,
        shuffle=False,
    )

    qat_cfg = TrainConfig(
        epochs=cfg.get("qat", {}).get("epochs", 20),
        lr=cfg.get("qat", {}).get("lr", 5e-4),
        patience=5,
        checkpoint_path=results_dir / "tnn_best.pt",
    )

    tnn_model, history = train_fp32_model(
        model=tnn_model,
        train_loader=train_loader,
        val_loader=val_loader,
        y_train_all=torch.from_numpy(y_train),
        config=qat_cfg,
    )

    test_true, test_probs, _ = predict_loader(
        tnn_model, test_loader, torch.device(qat_cfg.device)
    )
    tnn_metrics = evaluate_multilabel(test_true, test_probs, thresholds=history.best_thresholds)
    compression_stats = summarize_ternary_model(tnn_model)

    sample_window = torch.from_numpy(x_test[:1])
    fp32_latency_ms = _benchmark_latency_ms(fp32_model.cpu(), sample_window)
    tnn_latency_ms = _benchmark_latency_ms(tnn_model.cpu(), sample_window)

    report = {
        "tnn_test_metrics": tnn_metrics,
        "tuned_thresholds": history.best_thresholds.tolist(),
        "compression": compression_stats,
        "single_window_latency_ms": {
            "fp32_sim": fp32_latency_ms,
            "tnn_sim": tnn_latency_ms,
        },
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    report_path = results_dir / "step6_tnn_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"Saved Step 6 TNN report to {report_path}")
    print(
        f"TNN Macro F1: {tnn_metrics['macro/f1']:.4f} | "
        f"Macro PR-AUC: {tnn_metrics['macro/pr_auc']:.4f} | "
        f"Fault->Clinical FAR: {tnn_metrics['safety/fault_to_clinical_far']:.4f}"
    )
    print(
        f"Ternary Sparsity (zeros): {compression_stats['ternary_sparsity_zero_ratio']:.2%} | "
        f"Memory Compression: {compression_stats['memory_compression_ratio']:.2f}x "
        f"({int(compression_stats['fp32_weight_bytes'])} B -> {int(compression_stats['packed_tnn_bytes'])} B)"
    )


if __name__ == "__main__":
    main()
