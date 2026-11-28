from __future__ import annotations

import json
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from tnnvitals.config import PROCESSED_DIR, ROOT, load_config
from tnnvitals.metrics import evaluate_multilabel
from tnnvitals.models.ternary import (
    MultiVitalTernaryNet,
    TernaryConv1d,
    TernaryLinear,
    pack_ternary_2bit,
    quantize_weights_ternary,
    summarize_ternary_model,
)
from tnnvitals.train import TrainConfig, predict_loader, train_fp32_model


def export_packed_tnn(model: MultiVitalTernaryNet, out_path) -> None:
    """Export discrete {-1, 0, +1} packed weights, alpha scales, and FP32 stem/head."""
    payload = {}
    for name, module in model.named_modules():
        if isinstance(module, (TernaryConv1d, TernaryLinear)):
            w_int8, alpha = quantize_weights_ternary(module.weight, module.threshold_factor)
            payload[f"{name}.packed_2bit"] = np.frombuffer(pack_ternary_2bit(w_int8), dtype=np.uint8)
            payload[f"{name}.shape"] = np.array(w_int8.shape, dtype=np.int32)
            payload[f"{name}.alpha"] = alpha.numpy().astype(np.float32)
        elif isinstance(module, (torch.nn.Conv1d, torch.nn.Linear, torch.nn.BatchNorm1d)):
            for param_name, tensor in module.state_dict().items():
                payload[f"{name}.{param_name}"] = tensor.detach().cpu().numpy()

    np.savez_compressed(out_path, **payload)


def main() -> None:
    cfg = load_config()
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load train / val / test sequence splits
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

    # 2. Initialize Ternary Neural Network directly from scratch (no FP32 pretraining)
    tnn_model = MultiVitalTernaryNet(
        num_features=num_features,
        num_classes=num_classes,
        dropout=cfg.get("model", {}).get("dropout", 0.15),
        threshold_factor=cfg.get("model", {}).get("threshold_factor", 0.7),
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

    # 3. Train directly with Quantization-Aware Training (STE)
    # Slightly higher lr (1.5e-3) helps shadow weights cross +-delta thresholds from scratch
    qat_cfg = TrainConfig(
        epochs=cfg.get("train", {}).get("epochs", 35),
        lr=cfg.get("train", {}).get("lr", 1.5e-3),
        weight_decay=cfg.get("train", {}).get("weight_decay", 1e-4),
        patience=cfg.get("train", {}).get("patience", 7),
        checkpoint_path=results_dir / "tnn_scratch_best.pt",
    )

    tnn_model, history = train_fp32_model(
        model=tnn_model,
        train_loader=train_loader,
        val_loader=val_loader,
        y_train_all=torch.from_numpy(y_train),
        config=qat_cfg,
    )

    # 4. Evaluate on test split & export 2-bit packed weights for Raspberry Pi 4
    test_true, test_probs, _ = predict_loader(
        tnn_model, test_loader, torch.device(qat_cfg.device)
    )
    test_metrics = evaluate_multilabel(test_true, test_probs, thresholds=history.best_thresholds)
    compression = summarize_ternary_model(tnn_model)

    packed_path = results_dir / "tnn_packed_weights.npz"
    export_packed_tnn(tnn_model, packed_path)

    report = {
        "training_mode": "ternary_qat_from_scratch",
        "test_metrics": test_metrics,
        "tuned_thresholds": history.best_thresholds.tolist(),
        "compression": compression,
    }
    report_path = results_dir / "tnn_scratch_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"Training complete. Checkpoint saved to {qat_cfg.checkpoint_path}")
    print(f"Packed 2-bit ternary weights exported to {packed_path}")
    print(
        f"Test Macro F1: {test_metrics['macro/f1']:.4f} | "
        f"Macro PR-AUC: {test_metrics['macro/pr_auc']:.4f} | "
        f"Fault->Clinical FAR: {test_metrics['safety/fault_to_clinical_far']:.4f}"
    )
    print(
        f"Sparsity (zeros): {compression['ternary_sparsity_zero_ratio']:.2%} | "
        f"Compression: {compression['memory_compression_ratio']:.2f}x"
    )


if __name__ == "__main__":
    main()

