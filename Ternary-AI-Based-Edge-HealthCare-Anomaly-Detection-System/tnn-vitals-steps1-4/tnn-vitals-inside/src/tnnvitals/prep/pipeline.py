"""Scenario -> per-window feature table (one row per 5 s decision window)."""
import numpy as np
import pandas as pd
from . import features as FT
from ..sim.signals import GROUPS


def scenario_to_windows(scn, cfg) -> pd.DataFrame:
    W = cfg["windowing"]["window_sec"]
    fs = cfg["rates"]["ecg_hz"]
    pl = cfg["plausible"]
    st = scn["streams"]
    n = scn["y"].shape[0]
    t_ecg, ecg_raw = st["ecg"]
    ecg_f = FT.ecg_filter(ecg_raw, fs)

    rows = []
    for k in range(n):
        t0, t1 = k * W, (k + 1) * W
        r = {"patient_id": scn["patient_id"], "scenario_id": scn["scenario_id"],
             "window_idx": k, "t_end": float(t1)}

        for s in FT.SCALAR_1HZ:
            t, v = st[s]
            stats = FT.scalar_window_stats(t, v, t0, t1, *pl[s])
            r.update({f"{s}_{kk}": vv for kk, vv in stats.items()})

        sbp, age_s = FT.latest_valid(*st["sbp"], t1)
        dbp, age_d = FT.latest_valid(*st["dbp"], t1)
        has = float(age_s is not None and age_d is not None)
        r.update(sbp=sbp, dbp=dbp, bp_has=has,
                 bp_age=float(max(age_s, age_d)) if has else float(t1))
        r["bp_plaus"] = float(has and pl["sbp"][0] <= sbp <= pl["sbp"][1]
                              and pl["dbp"][0] <= dbp <= pl["dbp"][1] and sbp > dbp)
        tmp, age_t = FT.latest_valid(*st["temp"], t1)
        r.update(temp=tmp, temp_has=float(age_t is not None),
                 temp_age=float(age_t) if age_t is not None else float(t1))
        r["temp_plaus"] = float(age_t is not None and pl["temp"][0] <= tmp <= pl["temp"][1])

        r.update(FT.ecg_window_features(t_ecg, ecg_raw, ecg_f, t0, t1, fs))

        _, bat = FT._slice(*st["battery"], t0, t1)
        _, rs = FT._slice(*st["rssi"], t0, t1)
        r.update(batt_mean=float(np.nanmean(bat)), rssi_mean=float(np.nanmean(rs)),
                 rssi_min=float(np.nanmin(rs)),
                 conn_ratio=float(np.mean(rs > FT.RSSI_CONN_THRESHOLD)))

        for gi, g in enumerate(GROUPS):
            r[f"y_{g}"] = float(scn["y"][k, gi])
            r[f"m_{g}"] = float(scn["mask"][k, gi])
        r["y_sensor_fault"] = float(scn["y"][k, 4])
        r["fault_sensor"] = scn["fault_sensor"][k]
        r["fault_type"] = scn["fault_type"][k]
        r["event_types"] = ",".join(e["type"] for e in scn["events"])
        rows.append(r)
    return pd.DataFrame(rows)
