from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from tnnvitals.losses import MultiVitalLoss
from tnnvitals.metrics import CLASS_NAMES, evaluate_multilabel
from tnnvitals.models.fp32 import MultiVitalFP32Net


@dataclass
class TrainConfig:
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 6
    max_pos_weight: float = 20.0
    fault_weight_multiplier: float = 1.5
    checkpoint_path: Path = Path("artifacts/fp32_best.pt")
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class TrainHistory:
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_macro_pr_auc: list[float] = field(default_factory=list)
    val_macro_f1: list[float] = field(default_factory=list)
    best_thresholds: np.ndarray = field(default_factory=lambda: np.full(5, 0.5, dtype=np.float32))
    best_metrics: dict[str, float] = field(default_factory=dict)


def _unpack_batch(
    batch: dict[str, torch.Tensor] | tuple[torch.Tensor, torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(batch, dict):
        x = batch["X"].to(device=device, dtype=torch.float32)
        y_key = next(k for k in ("y", "Y", "labels") if k in batch)
        y = batch[y_key].to(device=device, dtype=torch.float32)
    else:
        x, y = batch
        x = x.to(device=device, dtype=torch.float32)
        y = y.to(device=device, dtype=torch.float32)
    return x, y


def tune_thresholds(y_true: np.ndarray, y_probs: np.ndarray) -> np.ndarray:
    """Find optimal per-class probability thresholds maximizing F1 on validation data."""
    num_classes = y_true.shape[1]
    best_thresholds = np.full(num_classes, 0.5, dtype=np.float32)
    candidates = np.linspace(0.15, 0.85, 29)

    for c in range(num_classes):
        yt = y_true[:, c]
        if len(np.unique(yt)) < 2:
            continue
        yp = y_probs[:, c]
        best_f1 = -1.0
        best_t = 0.5
        for t in candidates:
            score = f1_score(yt, (yp >= t).astype(int), zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_t = float(t)
        best_thresholds[c] = best_t

    return best_thresholds


@torch.no_grad()
def predict_loader(
    model: MultiVitalFP32Net,
    loader: DataLoader[Any],
    device: torch.device,
    criterion: MultiVitalLoss | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        x, labels = _unpack_batch(batch, device)
        logits = model(x)
        if criterion is not None:
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * labels.size(0)
            total_samples += labels.size(0)

        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(labels.cpu().numpy())

    y_probs = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    avg_loss = total_loss / max(total_samples, 1)
    return y_true, y_probs, avg_loss


def train_fp32_model(
    model: MultiVitalFP32Net,
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    y_train_all: torch.Tensor,
    config: TrainConfig | None = None,
) -> tuple[MultiVitalFP32Net, TrainHistory]:
    """Train FP32 baseline with early stopping on macro PR-AUC and threshold tuning."""
    cfg = config or TrainConfig()
    device = torch.device(cfg.device)
    model = model.to(device)

    pos_weights = MultiVitalLoss.compute_pos_weights(
        y_train_all.float(), max_weight=cfg.max_pos_weight
    ).to(device)
    criterion = MultiVitalLoss(
        pos_weight=pos_weights,
        fault_weight_multiplier=cfg.fault_weight_multiplier,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    history = TrainHistory()
    best_pr_auc = -1.0
    best_state: dict[str, Any] | None = None
    epochs_no_improve = 0

    for _epoch in range(cfg.epochs):
        model.train()
        running_loss = 0.0
        seen = 0

        for batch in train_loader:
            x, labels = _unpack_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            running_loss += float(loss.item()) * labels.size(0)
            seen += labels.size(0)

        train_loss = running_loss / max(seen, 1)
        val_true, val_probs, val_loss = predict_loader(model, val_loader, device, criterion)
        val_metrics = evaluate_multilabel(val_true, val_probs, thresholds=0.5)
        macro_pr_auc = val_metrics["macro/pr_auc"]

        history.train_loss.append(train_loss)
        history.val_loss.append(val_loss)
        history.val_macro_pr_auc.append(macro_pr_auc)
        history.val_macro_f1.append(val_metrics["macro/f1"])

        scheduler.step(macro_pr_auc)

        if macro_pr_auc > best_pr_auc:
            best_pr_auc = macro_pr_auc
            epochs_no_improve = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    val_true, val_probs, _ = predict_loader(model, val_loader, device)
    best_thresholds = tune_thresholds(val_true, val_probs)
    history.best_thresholds = best_thresholds
    history.best_metrics = evaluate_multilabel(val_true, val_probs, thresholds=best_thresholds)

    cfg.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "thresholds": best_thresholds,
            "class_names": CLASS_NAMES,
            "val_metrics": history.best_metrics,
        },
        cfg.checkpoint_path,
    )

    return model, history
