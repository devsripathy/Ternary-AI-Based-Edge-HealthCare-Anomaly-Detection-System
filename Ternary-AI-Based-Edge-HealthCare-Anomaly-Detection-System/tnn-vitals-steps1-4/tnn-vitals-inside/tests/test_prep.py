import numpy as np
from tnnvitals.prep.features import feature_names


def test_window_count_and_columns(windows, cfg):
    per = windows.groupby("scenario_id").size()
    assert (per == cfg["scenario"]["duration_sec"] // cfg["windowing"]["window_sec"]).all()
    assert set(feature_names()) <= set(windows.columns)
    assert len(feature_names()) == len(set(feature_names()))


def test_no_inf_and_nan_only_where_expected(windows):
    x = windows[feature_names()].to_numpy(float)
    assert not np.isinf(x).any()
    for c in ["bp_age", "temp_age", "bp_has", "temp_has", "conn_ratio", "batt_mean"]:
        assert windows[c].notna().all(), c


def test_bp_latest_valid_age_bounded_when_healthy(windows):
    healthy = windows[windows.fault_sensor != "bp"]
    healthy = healthy[healthy.window_idx >= 3]
    assert healthy.bp_age.max() <= 10.0          # 5 s sampling + window length


def _faulted_windows(cfg, sensor, ftype):
    from tnnvitals.sim.scenarios import generate_scenario, window_truth
    from tnnvitals.sim import faults as F
    from tnnvitals.prep.pipeline import scenario_to_windows
    rng = np.random.default_rng(7)
    cfg0 = {**cfg, "scenario": {**cfg["scenario"], "event_prob": 0.0, "fault_prob": 0.0}}
    scn = generate_scenario(rng, cfg0, "P0", "P0_S0")
    f = F.make_fault(rng, sensor, ftype, 40, 80)
    F.apply_fault(rng, scn["streams"], f)
    scn["y"], scn["mask"], scn["fault_sensor"], scn["fault_type"] = window_truth([], [f], cfg)
    return scenario_to_windows(scn, cfg)


def test_faults_visible_in_quality_features(cfg):
    w = _faulted_windows(cfg, "spo2", "disconnect")
    inside = w[(w.t_end > 45) & (w.t_end <= 80)]
    assert inside.spo2_plaus.max() < 0.5 and (w[w.t_end <= 40].spo2_plaus > 0.9).all()
    w = _faulted_windows(cfg, "ecg", "disconnect")
    assert (w[(w.t_end > 45) & (w.t_end <= 80)].ecg_flat == 1).all()
    assert (w[w.t_end <= 40].ecg_flat == 0).all()
    w = _faulted_windows(cfg, "spo2", "flatline")
    assert (w[(w.t_end > 50) & (w.t_end <= 80)].spo2_flat == 1).all()
    w = _faulted_windows(cfg, "bp", "stale")
    assert w[w.t_end == 80].bp_age.iloc[0] > 30                 # last valid BP is old
