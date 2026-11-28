import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class RuleBasedBaseline:
    """Naive threshold baseline matching Section 5 simulation rules."""

    def predict_proba(self, vitals_summary: dict[str, np.ndarray]) -> np.ndarray:
        n = len(vitals_summary["hr"])
        probs = np.zeros((n, 6), dtype=np.float32)

        hr = vitals_summary["hr"]
        spo2 = vitals_summary["spo2"]
        sbp = vitals_summary["sbp"]
        temp = vitals_summary["temp"]
        ecg_std = vitals_summary["ecg_std"]
        stale = vitals_summary["stale_flag"]

        probs[:, 1] = ((hr < 50) | (hr > 120)).astype(np.float32)
        probs[:, 2] = (spo2 < 90.0).astype(np.float32)
        probs[:, 3] = ((sbp >= 160.0) | (sbp < 80.0)).astype(np.float32)
        probs[:, 4] = (temp >= 38.5).astype(np.float32)
        probs[:, 5] = (
            (ecg_std < 1e-3) | (stale > 0) | (spo2 <= 0) | (hr <= 0)
        ).astype(np.float32)
        probs[:, 0] = (probs[:, 1:].sum(axis=1) == 0).astype(np.float32)
        return probs


class TabularMLBaseline:
    """Lightweight One-vs-Rest Logistic Regression baseline on engineered features."""

    def __init__(self) -> None:
        self.model = make_pipeline(
            StandardScaler(),
            OneVsRestClassifier(LogisticRegression(max_iter=500, class_weight="balanced")),
        )

    def fit(self, x_tab: np.ndarray, y: np.ndarray) -> "TabularMLBaseline":
        self.model.fit(x_tab, y)
        return self

    def predict_proba(self, x_tab: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(x_tab)
