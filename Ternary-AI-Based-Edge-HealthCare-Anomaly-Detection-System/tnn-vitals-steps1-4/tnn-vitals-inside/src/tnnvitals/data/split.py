"""Patient-level split -> train-only normalisation -> 30 s sequences.

    python -m tnnvitals.data.split [--windows data/windows.parquet]

Outputs data/processed/{train,val,test}.npz, norm.json, feature_names.json
Each sequence is labelled by its LAST window (current state at decision time).
"""
import argparse
import json
import numpy as np
import pandas as pd
from ..config import load_config, DATA_DIR, PROCESSED_DIR
from ..prep.features import feature_names
from ..sim.signals import GROUPS

Y_COLS = [f"y_{g}" for g in GROUPS] + ["y_sensor_fault"]
M_COLS = [f"m_{g}" for g in GROUPS]


def split_patients(df, cfg, seed=None):
    """Random patient-level split; reshuffle until every split has enough positives."""
    sp = cfg["split"]
    pids = np.array(sorted(df.patient_id.unique()))
    seed = cfg["seed"] if seed is None else seed
    for attempt in range(100):
        rng = np.random.default_rng(seed + attempt)
        perm = rng.permutation(pids)
        n_tr, n_va = int(len(perm) * sp["train"]), int(len(perm) * sp["val"])
        parts = {"train": perm[:n_tr], "val": perm[n_tr:n_tr + n_va], "test": perm[n_tr + n_va:]}
        ok = all(df[df.patient_id.isin(p)][Y_COLS].sum().min() >= sp["min_positives_per_class"]
                 for p in parts.values())
        if ok:
            return parts
    raise RuntimeError("Could not find a split with enough positives; generate more patients.")


def fit_norm(train_df, feats):
    x = train_df[feats]
    mean = x.mean(skipna=True).to_numpy()
    std = x.std(skipna=True).to_numpy()
    std = np.where(np.isnan(std) | (std < 1e-6), 1.0, std)
    return {"mean": np.nan_to_num(mean).tolist(), "std": std.tolist()}


def normalise(df, feats, norm):
    x = (df[feats].to_numpy(np.float64) - np.array(norm["mean"])) / np.array(norm["std"])
    return np.nan_to_num(x, nan=0.0).astype(np.float32)        # NaN -> 0 AFTER z-score


def make_sequences(df, x, seq_len, stride):
    """Sliding windows within each scenario (never across scenarios)."""
    X, Y, M, meta = [], [], [], []
    y_all, m_all = df[Y_COLS].to_numpy(np.float32), df[M_COLS].to_numpy(np.float32)
    for sid, idx in df.groupby("scenario_id", sort=False).indices.items():
        idx = idx[np.argsort(df.window_idx.to_numpy()[idx])]
        for end in range(seq_len - 1, len(idx), stride):
            w = idx[end - seq_len + 1: end + 1]
            X.append(x[w]); Y.append(y_all[idx[end]]); M.append(m_all[idx[end]])
            meta.append((df.patient_id.iat[idx[end]], sid, int(df.window_idx.iat[idx[end]])))
    return (np.stack(X), np.stack(Y), np.stack(M),
            np.array([m[0] for m in meta]), np.array([m[1] for m in meta]),
            np.array([m[2] for m in meta]))


def run(df, cfg, out_dir=PROCESSED_DIR):
    feats = feature_names()
    parts = split_patients(df, cfg)
    train_df = df[df.patient_id.isin(parts["train"])]
    norm = fit_norm(train_df, feats)                         # training data only
    out_dir.mkdir(parents=True, exist_ok=True)
    w = cfg["windowing"]
    summary = {}
    for name, pids in parts.items():
        d = df[df.patient_id.isin(pids)].reset_index(drop=True)
        X, Y, M, pid, sid, widx = make_sequences(d, normalise(d, feats, norm),
                                                 w["seq_len"], w["seq_stride"])
        np.savez_compressed(out_dir / f"{name}.npz", X=X, y=Y, mask=M,
                            patient_id=pid, scenario_id=sid, window_idx=widx)
        summary[name] = {"patients": len(pids), "sequences": len(X),
                         "pos_rate": dict(zip(Y_COLS, Y.mean(0).round(3).tolist()))}
    (out_dir / "norm.json").write_text(json.dumps(norm))
    (out_dir / "feature_names.json").write_text(json.dumps(feats))
    (out_dir / "split.json").write_text(json.dumps({k: v.tolist() for k, v in parts.items()}))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default=str(DATA_DIR / "windows.parquet"))
    a = ap.parse_args()
    s = run(pd.read_parquet(a.windows), load_config())
    print(json.dumps(s, indent=2))
