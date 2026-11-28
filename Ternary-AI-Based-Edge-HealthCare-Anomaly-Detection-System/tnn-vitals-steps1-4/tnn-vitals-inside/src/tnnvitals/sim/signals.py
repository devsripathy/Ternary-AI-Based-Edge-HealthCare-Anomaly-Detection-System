"""Ground-truth physiology: baselines, patient abnormality events, ECG synthesis.

All "true" trajectories here are the patient's real state. Sensor faults are
applied later (faults.py) to the *measured* streams only, so a sensor fault can
occur while the patient is perfectly normal.
"""
import numpy as np
from scipy.signal import lfilter

EVENT_GROUP = {
    "brady": "arrhythmia", "tachy": "arrhythmia", "irregular": "arrhythmia",
    "hypoxia": "hypoxia",
    "hypertension": "bp", "hypotension": "bp",
    "hyperthermia": "hyperthermia",
}
GROUPS = ["arrhythmia", "hypoxia", "bp", "hyperthermia"]
EVENT_TYPES_BY_GROUP = {g: [e for e, gg in EVENT_GROUP.items() if gg == g] for g in GROUPS}


def ramp(t, start, end, r):
    """0 -> 1 over r s after `start`, hold, 1 -> 0 over r s after `end`."""
    up = np.clip((t - start) / r, 0, 1)
    down = np.clip(1 - (t - end) / r, 0, 1)
    return np.minimum(up, down)


def ar1(rng, n, sd, phi=0.8):
    e = rng.normal(0, sd * np.sqrt(1 - phi ** 2), n)
    x = lfilter([1.0], [1.0, -phi], e)
    return x


def sample_baseline(rng, cfg):
    b = cfg["baseline"]
    base = {k: rng.uniform(*b[k]) for k in ("hr", "sbp", "spo2", "rr", "temp")}
    base["dbp"] = min(rng.uniform(60, 85), base["sbp"] - 30)
    return base


def make_event(rng, etype, start, end):
    ev = {"type": etype, "start": float(start), "end": float(end), "extras": {}}
    if etype == "brady":
        ev["target"] = rng.uniform(35, 49)
    elif etype == "tachy":
        ev["target"] = rng.uniform(122, 170)
    elif etype == "irregular":
        ev["target"] = rng.uniform(0.2, 0.4)           # RR coefficient of variation
    elif etype == "hypoxia":
        ev["target"] = rng.uniform(80, 89.5)
        ev["extras"] = {"hr": rng.uniform(8, 20), "rr": rng.uniform(3, 8)}
    elif etype == "hypertension":
        ev["target"] = rng.uniform(160, 200)
        ev["dbp_target"] = rng.uniform(95, 125)
    elif etype == "hypotension":
        ev["target"] = rng.uniform(65, 79)
        ev["dbp_target"] = rng.uniform(38, 52)
    elif etype == "hyperthermia":
        ev["target"] = rng.uniform(38.5, 40.2)
        ev["extras"] = {"hr": rng.uniform(8, 25), "rr": rng.uniform(2, 5)}
    else:
        raise ValueError(etype)
    return ev


def true_physiology(rng, base, events, dur, ramp_sec):
    """1 Hz true trajectories for the patient's real state."""
    t = np.arange(dur, dtype=float)
    hr = base["hr"] + ar1(rng, dur, 1.5)
    spo2 = base["spo2"] + ar1(rng, dur, 0.4)
    rr = base["rr"] + ar1(rng, dur, 0.6)
    sbp = base["sbp"] + ar1(rng, dur, 3.0)
    dbp = base["dbp"] + ar1(rng, dur, 2.0)
    temp = base["temp"] + ar1(rng, dur, 0.04, phi=0.95)
    irreg = np.zeros(dur)
    for ev in events:
        r = ramp(t, ev["start"], ev["end"], ramp_sec)
        ty = ev["type"]
        if ty in ("brady", "tachy"):
            hr += r * (ev["target"] - base["hr"])
        elif ty == "irregular":
            irreg += r * ev["target"]
        elif ty == "hypoxia":
            spo2 += r * (ev["target"] - base["spo2"])
        elif ty in ("hypertension", "hypotension"):
            sbp += r * (ev["target"] - base["sbp"])
            dbp += r * (ev["dbp_target"] - base["dbp"])
        elif ty == "hyperthermia":
            temp += r * (ev["target"] - base["temp"])
        hr += r * ev["extras"].get("hr", 0.0)
        rr += r * ev["extras"].get("rr", 0.0)
    return {"hr": hr, "spo2": np.minimum(spo2, 100.0), "rr": rr, "sbp": sbp,
            "dbp": dbp, "temp": temp, "irreg": irreg}


def _ecg_kernel(fs):
    k = int(0.4 * fs)
    x = np.arange(-k, k + 1) / fs
    g = lambda c, s, a: a * np.exp(-0.5 * ((x - c) / s) ** 2)
    return g(0, 0.012, 1.0) + g(0.25, 0.04, 0.25) + g(-0.16, 0.025, 0.12), k


def synth_ecg(rng, hr_true, irreg, dur, fs):
    """Synthetic single-lead ECG from the true HR trajectory (+ irregularity)."""
    n = int(dur * fs)
    ecg = np.zeros(n)
    kern, k = _ecg_kernel(fs)
    ts = np.arange(len(hr_true), dtype=float)
    t = 0.4
    while t < dur - 0.5:
        h = max(np.interp(t, ts, hr_true), 25.0)
        rr = 60.0 / h * (1 + 0.03 * rng.normal())
        cv = np.interp(t, ts, irreg)
        if cv > 0:
            rr *= np.clip(1 + cv * rng.normal(), 0.45, 1.8)
        i = int(round(t * fs))
        lo, hi = max(i - k, 0), min(i + k + 1, n)
        ecg[lo:hi] += kern[lo - (i - k): hi - (i - k)]
        t += max(rr, 0.3)
    tt = np.arange(n) / fs
    ecg += 0.1 * np.sin(2 * np.pi * 0.3 * tt + rng.uniform(0, 6.28)) + rng.normal(0, 0.02, n)
    return ecg


def measured_streams(rng, true, ecg, dur, fs, base_batt):
    """Healthy sensor measurements as (times, values). BP every 5 s, temp every 10 s."""
    t1 = np.arange(dur, dtype=float)
    tbp = np.arange(2.0, dur, 5.0)
    ttemp = np.arange(3.0, dur, 10.0)
    ib, it = tbp.astype(int), ttemp.astype(int)
    rssi = -62 + rng.uniform(-12, 8) + rng.normal(0, 2, dur)
    return {
        "hr": (t1, true["hr"] + rng.normal(0, 0.8, dur)),
        "spo2": (t1, np.minimum(true["spo2"] + rng.normal(0, 0.4, dur), 100.0)),
        "rr": (t1, true["rr"] + rng.normal(0, 0.5, dur)),
        "sbp": (tbp, true["sbp"][ib] + rng.normal(0, 2, ib.size)),
        "dbp": (tbp, true["dbp"][ib] + rng.normal(0, 2, ib.size)),
        "temp": (ttemp, true["temp"][it] + rng.normal(0, 0.05, it.size)),
        "battery": (t1, base_batt - 0.01 * t1),
        "rssi": (t1, rssi),
        "ecg": (np.arange(ecg.size) / fs, ecg.copy()),
    }
