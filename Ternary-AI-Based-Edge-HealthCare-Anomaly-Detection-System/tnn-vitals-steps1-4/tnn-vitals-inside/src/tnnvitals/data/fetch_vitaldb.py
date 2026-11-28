from __future__ import annotations

import numpy as np
import pandas as pd
import vitaldb

TRACKS = [
    "SNUADC/ECG_II",
    "Solar8000/HR",
    "Solar8000/PLETH_SPO2",
    "Solar8000/ART_SBP",
    "Solar8000/ART_DBP",
    "Solar8000/RR",
    "Solar8000/BT",
]

def load_vitaldb_case(case_id: int, ecg_hz: int = 125) -> pd.DataFrame:
    """Download a VitalDB case and align 1 Hz numerics with ECG window stats."""
    vf = vitaldb.VitalFile(case_id, TRACKS)
    numerics = vf.to_pandas(TRACKS[1:], interval=1.0, return_timestamp=True)
    ecg_df = vf.to_pandas([TRACKS], interval=1.0 / ecg_hz, return_timestamp=True)

    numerics = numerics.rename(
        columns={
            "Time": "timestamp",
            "Solar8000/HR": "hr",
            "Solar8000/PLETH_SPO2": "spo2",
            "Solar8000/ART_SBP": "sbp",
            "Solar8000/ART_DBP": "dbp",
            "Solar8000/RR": "rr",
            "Solar8000/BT": "temp",
        }
    )
    numerics["patient_id"] = f"vitaldb_{case_id}"
    numerics["ecg_raw"] = list(
        np.array_split(ecg_df[TRACKS].to_numpy(dtype=np.float32), len(numerics))
    )
    return numerics
