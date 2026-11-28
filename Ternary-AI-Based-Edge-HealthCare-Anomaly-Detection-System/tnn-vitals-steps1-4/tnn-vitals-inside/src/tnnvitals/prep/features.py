"""Window feature extraction from asynchronous sensor buffers.

Rules (from the project spec):
  * never fabricate BP/temperature samples: use the latest VALID observation + its age
  * missing is represented by NaN + explicit mask/age features (normalisation step later
    zero-fills NaN *after* z-scoring, so the masks carry the information)
"""
import numpy as np
from scipy.signal import butter, sosfilt, find_peaks

SCALAR_1HZ = ["hr", "spo2", "rr"]
STAT_NAMES = ["mean", "std", "min", "max", "slope", "miss", "plaus", "flat"]
ECG_FEATS = ["ecg_hr", "ecg_rr_std", "ecg_rmssd", "ecg_npeaks", "ecg_amp",
             "ecg_std", "ecg_rough", "ecg_flat", "ecg_miss"]
SPARSE_FEATS = ["sbp", "dbp", "bp_age", "bp_has", "bp_plaus",
                "temp", "temp_age", "temp_has", "temp_plaus"]
CONTEXT_FEATS = ["batt_mean", "rssi_mean", "rssi_min", "conn_ratio"]
RSSI_CONN_THRESHOLD = -85.0


def feature_names():
    names = [f"{s}_{k}" for s in SCALAR_1HZ for k in STAT_NAMES]
    return names + SPARSE_FEATS + ECG_FEATS + CONTEXT_FEATS


def _slice(t, v, t0, t1):
    i0, i1 = np.searchsorted(t, [t0, t1], side="left")
    return t[i0:i1], v[i0:i1]


def scalar_window_stats(t, v, t0, t1, lo, hi):
    tw, vw = _slice(t, v, t0, t1)
    n_expected = max(len(vw), 1)
    ok = ~np.isnan(vw)
    nv = int(ok.sum())
    out = dict.fromkeys(STAT_NAMES, np.nan)
    out["miss"] = 1.0 - nv / n_expected
    out["plaus"] = 0.0
    out["flat"] = 0.0
    if nv == 0:
        return out
    x, tx = vw[ok], tw[ok]
    out.update(mean=x.mean(), std=x.std(), min=x.min(), max=x.max())
    out["plaus"] = float(np.mean((x >= lo) & (x <= hi)))
    out["slope"] = np.polyfit(tx - tx[0], x, 1)[0] if nv >= 2 else np.nan
    out["flat"] = float(nv >= 3 and x.std() < 1e-6)
    return out


def latest_valid(t, v, t1):
    i1 = np.searchsorted(t, t1, side="left")
    valid = np.flatnonzero(~np.isnan(v[:i1]))
    if valid.size == 0:
        return np.nan, None
    j = valid[-1]
    return v[j], t1 - t[j]


def ecg_filter(ecg, fs):
    """Causal band-pass (streamable). NaN gaps are zero-filled for filtering only."""
    sos = butter(2, [0.5, 40.0], btype="band", fs=fs, output="sos")
    return sosfilt(sos, np.nan_to_num(ecg))


def ecg_window_features(t, raw, filt, t0, t1, fs):
    out = dict.fromkeys(ECG_FEATS, np.nan)
    i0, i1 = np.searchsorted(t, [t0, t1], side="left")
    rw, xw = raw[i0:i1], filt[i0:i1]
    out["ecg_miss"] = float(np.isnan(rw).mean()) if rw.size else 1.0
    out["ecg_npeaks"] = 0.0
    out["ecg_flat"] = 0.0
    if out["ecg_miss"] > 0.5 or xw.size < 10:
        return out
    out["ecg_std"] = float(xw.std())
    if np.nan_to_num(rw).std() < 1e-3:                      # flatline / lead-off
        out["ecg_flat"] = 1.0
        return out
    out["ecg_rough"] = float(np.std(np.diff(xw)) / (xw.std() + 1e-9))
    pk, props = find_peaks(xw, height=0.5 * xw.max(), distance=int(0.3 * fs))
    out["ecg_npeaks"] = float(len(pk))
    if len(pk):
        out["ecg_amp"] = float(props["peak_heights"].mean())
    if len(pk) >= 2:
        rr = np.diff(pk) / fs
        out["ecg_hr"] = 60.0 / rr.mean()
        out["ecg_rr_std"] = float(rr.std())
        out["ecg_rmssd"] = float(np.sqrt(np.mean(np.diff(rr) ** 2))) if len(rr) >= 2 else np.nan
    return out
