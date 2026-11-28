from __future__ import annotations

import argparse
import gzip
import io
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

from tnnvitals.config import DATA_DIR, load_config
from tnnvitals.prep.features import (
    ecg_filter,
    ecg_window_features,
    latest_valid,
    scalar_window_stats,
)
from tnnvitals.sim.signals import GROUPS

PHYSIONET_FILES_URL = "https://physionet.org"

PLAUS_BOUNDS = {
    "hr": (20.0, 250.0),
    "spo2": (50.0, 100.0),
    "rr": (4.0, 60.0),
    "sbp": (40.0, 260.0),
    "dbp": (20.0, 180.0),
    "temp": (30.0, 43.0),
}

def fetch_record_list(max_records: int = 40) -> list[str]:
    """Fetch MIMIC-IV Waveform v0.1.0 record paths from PhysioNet RECORDS file."""
    url = f"{PHYSIONET_FILES_URL}/RECORDS"
    with urllib.request.urlopen(url, timeout=30) as resp:
        lines = [line.decode("utf-8").strip() for line in resp if line.strip()]
    return lines[:max_records]

def _read_numerics(record_rel_path: str, record_id: str, counter_freq: float) -> pd.DataFrame:
    """Download and parse {record_id}n.csv.gz into second-indexed vital observations."""
    url = f"{PHYSIONET_FILES_URL}/{record_rel_path}/{record_id}n.csv.gz"
    with urllib.request.urlopen(url, timeout=60) as resp:
        raw_bytes = resp.read()

    with gzip.open(io.BytesIO(raw_bytes), mode="rt") as f:
        df = pd.read_csv(f)

    t_sec = df["time"].to_numpy(dtype=np.float64) / max(counter_freq, 1.0)
    out = pd.DataFrame({"t": t_sec})

    col_candidates = {
        "hr": ["HR [bpm]", "HR"],
        "spo2": ["SpO2 [%]", "SpO2"],
        "rr": ["Resp [rpm]", "RR [rpm]", "Resp"],
        "sbp": ["ABPs [mmHg]", "NBPs [mmHg]", "ARTs [mmHg]"],
        "dbp": ["ABPd [mmHg]", "NBPd [mmHg]", "ARTd [mmHg]"],
        "temp": ["Temp [degC]", "Tblood [degC]", "Tskin [degC]"],
    }

    for dst, candidates in col_candidates.items():
        series = pd.Series(np.nan, index=df.index, dtype=np.float64)
        for c in candidates:
            if c in df.columns:
                vals = pd.to_numeric(df[c], errors="coerce")
                series = series.fillna(vals)
        out[dst] = series

    return out.sort_values("t").reset_index(drop=True)

def process_record(
    record_rel_path: str,
    cfg: dict,
    max_minutes: int = 30,
) -> pd.DataFrame:
    """Extract 5s feature windows + labels from one real MIMIC-IV Waveform record."""
    record_rel_path = record_rel_path.rstrip("/")
    record_id = record_rel_path.split("/")[-1]
    patient_id = record_rel_path.split("/")[-2]
    pn_dir = f"mimic4wdb/0.1.0/{record_rel_path}"

    header = wfdb.rdheader(record_id, pn_dir=pn_dir)
    fs = float(header.fs)
    max_samples = int(min(header.sig_len, max_minutes * 60 * fs))
    if max_samples < int(30 * fs):
        return pd.DataFrame()

    rec = wfdb.rdrecord(record_id, pn_dir=pn_dir, sampfrom=0, sampto=max_samples)
    sig_names = [s.upper() for s in rec.sig_name]
    ecg_idx = next((i for i, s in enumerate(sig_names) if "II" in s or "ECG" in s), 0)

    ecg_raw = rec.p_signal[:, ecg_idx].astype(np.float64)
    ecg_t = np.arange(len(ecg_raw), dtype=np.float64) / fs
    ecg_filt = ecg_filter(ecg_raw, fs)

    num_df = _read_numerics(record_rel_path, record_id, float(header.counter_freq))
    if num_df.empty:
        return pd.DataFrame()

    w_cfg = cfg["windowing"]
    window_sec = float(w_cfg["window_sec"])
    step_sec = float(w_cfg.get("step_sec", window_sec))
    max_t = min(ecg_t[-1], float(num_df["t"].max()))
    if max_t < w_cfg["seq_len"] * window_sec:
        return pd.DataFrame()

    t_num = num_df["t"].to_numpy(dtype=np.float64)
    v_arrays = {col: num_df[col].to_numpy(dtype=np.float64) for col in ("hr", "spo2", "rr", "sbp", "dbp", "temp")}

    rows = []
    hypoxia_streak = 0
    hyperthermia_streak = 0

    w_idx = 0
    t0 = 0.0
    while t0 + window_sec <= max_t:
        t1 = t0 + window_sec
        row: dict[str, object] = {
            "patient_id": f"mimic_{patient_id}",
            "scenario_id": f"mimic_{record_id}",
            "window_idx": w_idx,
        }

        # 1. 1 Hz scalar features (hr, spo2, rr)
        for s in ("hr", "spo2", "rr"):
            lo, hi = PLAUS_BOUNDS[s]
            stats = scalar_window_stats(t_num, v_arrays[s], t0, t1, lo, hi)
            for k, val in stats.items():
                row[f"{s}_{k}"] = val

        # 2. Sparse features (sbp, dbp, temp) — never fabricated, latest valid + age
        sbp_val, bp_age = latest_valid(t_num, v_arrays["sbp"], t1)
        dbp_val, _ = latest_valid(t_num, v_arrays["dbp"], t1)
        bp_has = float(not np.isnan(sbp_val) and (bp_age is not None and bp_age <= 300.0))
        row["sbp"] = sbp_val if bp_has else np.nan
        row["dbp"] = dbp_val if bp_has else np.nan
        row["bp_age"] = float(bp_age) if bp_age is not None else np.nan
        row["bp_has"] = bp_has
        row["bp_plaus"] = float(
            bp_has
            and (PLAUS_BOUNDS["sbp"][0] <= sbp_val <= PLAUS_BOUNDS["sbp"][1])
            and (np.isnan(dbp_val) or (PLAUS_BOUNDS["dbp"][0] <= dbp_val <= PLAUS_BOUNDS["dbp"][1]))
        )

        temp_val, temp_age = latest_valid(t_num, v_arrays["temp"], t1)
        temp_has = float(not np.isnan(temp_val) and (temp_age is not None and temp_age <= 600.0))
        row["temp"] = temp_val if temp_has else np.nan
        row["temp_age"] = float(temp_age) if temp_age is not None else np.nan
        row["temp_has"] = temp_has
        row["temp_plaus"] = float(
            temp_has and (PLAUS_BOUNDS["temp"][0] <= temp_val <= PLAUS_BOUNDS["temp"][1])
        )

        # 3. ECG features
        ecg_feats = ecg_window_features(ecg_t, ecg_raw, ecg_filt, t0, t1, fs)
        row.update(ecg_feats)

        # 4. Edge device context features (nominal bedside monitor telemetry)
        row["batt_mean"] = 100.0
        row["rssi_mean"] = -55.0
        row["rssi_min"] = -60.0
        row["conn_ratio"] = 1.0

        # 5. Multi-label rules & modality masks matching split.py
        hr_m = float(row["hr_mean"]) if not np.isnan(row["hr_mean"]) else np.nan
        spo2_m = float(row["spo2_mean"]) if not np.isnan(row["spo2_mean"]) else np.nan
        sbp_l = float(row["sbp"]) if not np.isnan(row["sbp"]) else np.nan
        temp_l = float(row["temp"]) if not np.isnan(row["temp"]) else np.nan

        sensor_fault = int(
            (row["ecg_flat"] == 1.0)
            or (row["ecg_miss"] > 0.5)
            or (row["hr_miss"] > 0.5)
            or (row["spo2_miss"] > 0.5)
            or (row["hr_plaus"] < 0.5)
            or (row["spo2_plaus"] < 0.5)
        )

        # Persistence rules from spec (Section 5)
        if not sensor_fault and not np.isnan(spo2_m) and spo2_m < 90.0:
            hypoxia_streak += 1
        else:
            hypoxia_streak = 0

        if not sensor_fault and not np.isnan(temp_l) and temp_l >= 38.5:
            hyperthermia_streak += 1
        else:
            hyperthermia_streak = 0

        ecg_rr_std = float(row["ecg_rr_std"]) if not np.isnan(row["ecg_rr_std"]) else 0.0
        arrhythmia = int(
            (not sensor_fault)
            and (
                (not np.isnan(hr_m) and (hr_m < 50.0 or hr_m > 120.0))
                or (ecg_rr_std > 0.15)
            )
        )
        hypoxia = int((not sensor_fault) and (hypoxia_streak >= 2))
        bp_abn = int((not sensor_fault) and (not np.isnan(sbp_l)) and (sbp_l >= 160.0 or sbp_l < 80.0))
        hyperthermia = int((not sensor_fault) and (hyperthermia_streak >= 3))

        label_map = {
            "arrhythmia": arrhythmia,
            "hypoxia": hypoxia,
            "bp": bp_abn,
            "bp_abnormality": bp_abn,
            "hyperthermia": hyperthermia,
        }
        for g in GROUPS:
            row[f"y_{g}"] = label_map.get(g, 0)
            row[f"m_{g}"] = 1.0
        row["y_sensor_fault"] = sensor_fault

        rows.append(row)
        w_idx += 1
        t0 += step_sec

    return pd.DataFrame(rows)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-records", type=int, default=40)
    ap.add_argument("--max-minutes", type=int, default=30)
    ap.add_argument("--out", default=str(DATA_DIR / "mimic_windows.parquet"))
    args = ap.parse_args()

    cfg = load_config()
    records = fetch_record_list(max_records=args.max_records)
    print(f"Found {len(records)} MIMIC-IV Waveform records to stream...")

    dfs = []
    for idx, rec_path in enumerate(records, start=1):
        try:
            df = process_record(rec_path, cfg, max_minutes=args.max_minutes)
            if not df.empty:
                dfs.append(df)
                print(f"[{idx}/{len(records)}] {rec_path} -> {len(df)} windows")
            else:
                print(f"[{idx}/{len(records)}] {rec_path} -> empty/too short")
        except Exception as exc:
            print(f"[{idx}/{len(records)}] {rec_path} skipped: {exc}")

    if not dfs:
        raise RuntimeError("No valid MIMIC-IV records were processed.")

    combined = pd.concat(dfs, ignore_index=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(out_path, index=False)

    y_cols = [c for c in combined.columns if c.startswith("y_")]
    print(f"\nSaved {len(combined)} windows across {combined['patient_id'].nunique()} ICU patients to {out_path}")
    print("Positive counts per class:\n", combined[y_cols].sum().to_dict())

if __name__ == "__main__":
    main()
