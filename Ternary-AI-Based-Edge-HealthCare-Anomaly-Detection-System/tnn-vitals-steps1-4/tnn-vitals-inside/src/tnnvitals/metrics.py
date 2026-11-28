import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

CLASS_NAMES = [
    "Arrhythmia",
    "Hypoxia",
    "BP_Abnormality",
    "Hyperthermia",
    "Sensor_Fault",
]


def evaluate_multilabel(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    thresholds: np.ndarray | float = 0.5,
) -> dict[str, float]:
    """Compute per-class and aggregate metrics for 6-class multi-label vitals."""
    y_pred = (y_probs >= thresholds).astype(int)
    results: dict[str, float] = {}

    pr_aucs: list[float] = []
    roc_aucs: list[float] = []
    f1s: list[float] = []

    num_classes = y_true.shape[1]
    class_names = (CLASS_NAMES if num_classes == len(CLASS_NAMES)
                   else [f"Class_{idx}" for idx in range(num_classes)])

    for idx, name in enumerate(class_names):
        yt = y_true[:, idx]
        yp = y_probs[:, idx]
        yhat = y_pred[:, idx]

        f1 = f1_score(yt, yhat, zero_division=0)
        f1s.append(f1)
        results[f"{name}/f1"] = float(f1)

        if len(np.unique(yt)) > 1:
            ap = average_precision_score(yt, yp)
            auc = roc_auc_score(yt, yp)
            pr_aucs.append(ap)
            roc_aucs.append(auc)
            results[f"{name}/pr_auc"] = float(ap)
            results[f"{name}/auroc"] = float(auc)

    results["macro/f1"] = float(np.mean(f1s))
    results["macro/pr_auc"] = float(np.mean(pr_aucs)) if pr_aucs else 0.0
    results["macro/auroc"] = float(np.mean(roc_aucs)) if roc_aucs else 0.0

    if num_classes >= 5:
        pure_fault_mask = (y_true[:, 4] == 1) & (y_true[:, 0:4].sum(axis=1) == 0)
    else:
        pure_fault_mask = np.zeros(y_true.shape[0], dtype=bool)
    if pure_fault_mask.any():
        false_clinical_alarms = (y_pred[pure_fault_mask, 1:5].sum(axis=1) > 0).mean()
        results["safety/fault_to_clinical_far"] = float(false_clinical_alarms)
    else:
        results["safety/fault_to_clinical_far"] = 0.0

    return results
