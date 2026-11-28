"""Scenario generator: patient state + faults -> measured streams + window truth."""
import numpy as np
from . import signals as S
from . import faults as F

# Which patient labels become unobservable when a given sensor is faulty.
MASK_BY_SENSOR = {"ecg": ["arrhythmia"], "hr": ["arrhythmia"], "spo2": ["hypoxia"],
                  "bp": ["bp"], "temp": ["hyperthermia"], "rr": []}
LABEL_NAMES = S.GROUPS + ["sensor_fault"]


def n_windows(cfg):
    return int(cfg["scenario"]["duration_sec"] // cfg["windowing"]["window_sec"])


def window_truth(events, faults, cfg):
    """Per-window labels y (n,5), observability masks m (n,4), fault info.

    A patient event is 'active' while its ramp >= 0.5 (checked at window centre).
    A fault is active when the window centre lies inside the fault interval.
    """
    W, R = cfg["windowing"]["window_sec"], cfg["scenario"]["ramp_sec"]
    n = n_windows(cfg)
    tc = W * np.arange(n) + W / 2
    y = np.zeros((n, 5), np.float32)
    m = np.ones((n, 4), np.float32)
    fsensor = np.array([""] * n, dtype=object)
    ftype = np.array([""] * n, dtype=object)
    for ev in events:
        act = (tc >= ev["start"] + R / 2) & (tc <= ev["end"] + R / 2)
        y[act, S.GROUPS.index(S.EVENT_GROUP[ev["type"]])] = 1
    for f in faults:
        act = (tc >= f["start"]) & (tc < f["end"])
        y[act, 4] = 1
        fsensor[act], ftype[act] = f["sensor"], f["type"]
        for g in MASK_BY_SENSOR[f["sensor"]]:
            m[act, S.GROUPS.index(g)] = 0
    return y, m, fsensor, ftype


def _interval(rng, lo_hi, total, margin_start, margin_end):
    d = rng.uniform(*lo_hi)
    s = rng.uniform(margin_start, max(margin_start + 1, total - margin_end - d))
    return s, s + d


def generate_scenario(rng, cfg, patient_id, scenario_id, base=None):
    sc, fs = cfg["scenario"], cfg["rates"]["ecg_hz"]
    dur, R = sc["duration_sec"], sc["ramp_sec"]
    base = base or S.sample_baseline(rng, cfg)

    # --- patient events (distinct groups so they can coexist) ---
    events = []
    if rng.random() < sc["event_prob"]:
        n_ev = 2 if rng.random() < sc["second_event_prob"] else 1
        for g in rng.choice(S.GROUPS, n_ev, replace=False):
            et = rng.choice(S.EVENT_TYPES_BY_GROUP[g])
            s, e = _interval(rng, sc["event_sec"], dur, 5, R)
            events.append(S.make_event(rng, str(et), s, e))

    true = S.true_physiology(rng, base, events, dur, R)
    ecg = S.synth_ecg(rng, true["hr"], true["irreg"], dur, fs)
    streams = S.measured_streams(rng, true, ecg, dur, fs, rng.uniform(40, 100))

    # --- sensor faults (independent of patient state) ---
    faults = []
    if rng.random() < sc["fault_prob"]:
        n_f = 2 if rng.random() < sc["second_fault_prob"] else 1
        for _ in range(n_f):
            s, e = _interval(rng, sc["fault_sec"], dur, 5, 5)
            faults.append(F.make_fault(rng, str(rng.choice(cfg["faults"]["sensors"])),
                                       str(rng.choice(cfg["faults"]["types"])), s, e))
    for f in faults:
        F.apply_fault(rng, streams, f)

    y, m, fsensor, ftype = window_truth(events, faults, cfg)
    return {"patient_id": patient_id, "scenario_id": scenario_id, "streams": streams,
            "events": events, "faults": faults, "y": y, "mask": m,
            "fault_sensor": fsensor, "fault_type": ftype, "base": base}
