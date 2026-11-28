"""Sensor-fault injection on *measured* streams (never on the true physiology)."""
import numpy as np

SENSOR_STREAMS = {"ecg": ["ecg"], "hr": ["hr"], "spo2": ["spo2"], "rr": ["rr"],
                  "bp": ["sbp", "dbp"], "temp": ["temp"]}
NOISE_SD = {"hr": 25, "spo2": 7, "rr": 9, "sbp": 45, "dbp": 30, "temp": 2.0, "ecg": 0.6}
IMPLAUSIBLE = {"hr": [0, 300], "spo2": [0, 125], "rr": [0, 90], "sbp": [0, 320],
               "dbp": [0, 200], "temp": [15, 55]}


def make_fault(rng, sensor, ftype, start, end):
    return {"sensor": sensor, "type": ftype, "start": float(start), "end": float(end)}


def _bursty_mask(rng, n, dt):
    mask = np.zeros(n, bool)
    pos, state = 0, bool(rng.integers(2))
    while pos < n:
        L = max(1, int(round(rng.uniform(1.5, 4.0) / dt)))
        mask[pos:pos + L] = state
        state, pos = (not state), pos + L
    return mask


def apply_fault(rng, streams, fault):
    s, e, ft = fault["start"], fault["end"], fault["type"]
    for name in SENSOR_STREAMS[fault["sensor"]]:
        t, v = streams[name]
        v = v.copy()
        idx = np.flatnonzero((t >= s) & (t < e))
        if idx.size == 0:
            continue
        is_ecg = name == "ecg"
        if ft == "stale":                    # no samples arrive at all
            v[idx] = np.nan
        elif ft == "missing":                # scattered dropouts
            v[idx[rng.random(idx.size) < 0.35]] = np.nan
        elif ft == "intermittent":           # bursty link failure
            dt = float(np.median(np.diff(t)))
            v[idx[_bursty_mask(rng, idx.size, dt)]] = np.nan
        elif ft == "flatline":               # stuck value
            ref = v[idx[0] - 1] if idx[0] > 0 and not np.isnan(v[idx[0] - 1]) else v[idx[0]]
            v[idx] = ref + (rng.normal(0, 1e-4, idx.size) if is_ecg else 0.0)
        elif ft == "noise":                  # motion artifact / EMI
            v[idx] = v[idx] + rng.normal(0, NOISE_SD[name], idx.size)
        elif ft == "disconnect":             # lead-off / probe off
            v[idx] = rng.normal(0, 1e-4, idx.size) if is_ecg else 0.0
        elif ft == "implausible":
            if is_ecg:
                v[idx] = v[idx] * 15.0
            else:
                v[idx] = rng.choice(IMPLAUSIBLE[name], idx.size)
        else:
            raise ValueError(ft)
        streams[name] = (t, v)
    if ft == "intermittent":                 # weak link shows up in RSSI
        t, v = streams["rssi"]
        v = v.copy()
        m = (t >= s) & (t < e)
        v[m] = -90 + rng.normal(0, 3, m.sum())
        streams["rssi"] = (t, v)
