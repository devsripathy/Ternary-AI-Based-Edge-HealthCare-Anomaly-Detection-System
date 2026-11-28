"""Generate simulated scenarios and write the window-level feature table.

    python -m tnnvitals.data.build_dataset [--patients 500] [--out data/windows.parquet]
"""
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
from ..config import load_config, DATA_DIR
from ..sim.scenarios import generate_scenario
from ..sim.signals import sample_baseline
from ..prep.pipeline import scenario_to_windows


def build(cfg, n_patients=None, scenarios_per_patient=None, show_progress=True) -> pd.DataFrame:
    sc = cfg["scenario"]
    n_patients = n_patients or sc["n_patients"]
    spp = scenarios_per_patient or sc["scenarios_per_patient"]
    frames = []
    it = range(n_patients)
    for p in (tqdm(it, desc="patients") if show_progress else it):
        pid = f"P{p:05d}"
        base_rng = np.random.default_rng([cfg["seed"], p, 999])
        base = sample_baseline(base_rng, cfg)               # same patient across scenarios
        for s in range(spp):
            rng = np.random.default_rng([cfg["seed"], p, s])
            scn = generate_scenario(rng, cfg, pid, f"{pid}_S{s}", base=base)
            frames.append(scenario_to_windows(scn, cfg))
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", type=int, default=None)
    ap.add_argument("--out", default=str(DATA_DIR / "windows.parquet"))
    a = ap.parse_args()
    cfg = load_config()
    df = build(cfg, a.patients)
    df.to_parquet(a.out, index=False)
    print(f"{len(df)} windows, {df.scenario_id.nunique()} scenarios -> {a.out}")
    print(df[[c for c in df.columns if c.startswith("y_")]].mean().round(3).to_string())
