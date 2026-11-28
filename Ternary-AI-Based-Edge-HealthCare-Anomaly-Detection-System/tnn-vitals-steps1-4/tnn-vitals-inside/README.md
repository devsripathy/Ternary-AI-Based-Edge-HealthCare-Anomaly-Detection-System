# tnn-vitals

Ternary neural network multi-vital-sign anomaly detection with sensor-fault awareness
(simulated data; Raspberry Pi 4 target). Simulation outputs are decision-support
research artefacts, not medical diagnoses.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Pipeline (Steps 1-4)
```bash
python -m tnnvitals.data.build_dataset      # -> data/windows.parquet  (~25 s for 2000 scenarios)
python -m tnnvitals.data.split              # -> data/processed/{train,val,test}.npz, norm.json
pytest                                      # leakage, window, fault-visibility tests
```

## Data contract
* Window = 5 s; model input = 6 consecutive windows (30 s), `X: (N, 6, 46)`.
* Labels `y: (N, 5)` = [arrhythmia, hypoxia, bp, hyperthermia, sensor_fault], taken from the last window.
  "Normal" = all five zero. Multi-label (sigmoid heads).
* `mask: (N, 4)` — 0 where the sensor needed for that patient label is faulty. **Use it in the loss**
  so a dead SpO2 probe is never trained as "hypoxia unknown -> label".
* Splits are by patient; z-score stats come from the training split only; NaN -> 0 *after*
  normalisation (mask/age/missing-ratio features carry the missingness).

## Layout
```
config/config.yaml           all simulation + windowing parameters
src/tnnvitals/sim/           signals.py (physiology, ECG), faults.py, scenarios.py
src/tnnvitals/prep/          features.py (window features), pipeline.py
src/tnnvitals/data/          build_dataset.py, split.py
tests/
```

## Known simplifications (state these in the report)
* Labels come from injected conditions (not from thresholds), but the generators are simple;
  a threshold rule baseline will score high. Report it next to the models.
* Event labels switch on when the onset ramp passes 50%, so windows near transitions are ambiguous by design.
* ECG is synthetic (single-lead template + irregular RR); MIT-BIH is a later realism upgrade.
* Patient-baseline normalisation is not applied yet (global train-set z-score only).
