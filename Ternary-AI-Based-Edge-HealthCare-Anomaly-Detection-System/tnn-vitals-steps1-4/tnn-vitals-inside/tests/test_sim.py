import numpy as np
from tnnvitals.sim.scenarios import generate_scenario, n_windows
from tnnvitals.sim import faults as F


def test_scenario_shapes_and_determinism(cfg):
    a = generate_scenario(np.random.default_rng(1), cfg, "P0", "P0_S0")
    b = generate_scenario(np.random.default_rng(1), cfg, "P0", "P0_S0")
    assert a["y"].shape == (n_windows(cfg), 5) and a["mask"].shape == (n_windows(cfg), 4)
    np.testing.assert_array_equal(a["y"], b["y"])
    np.testing.assert_allclose(a["streams"]["hr"][1], b["streams"]["hr"][1])


def test_bp_and_temp_are_sparse_not_filled(cfg):
    s = generate_scenario(np.random.default_rng(2), cfg, "P0", "P0_S0")["streams"]
    assert len(s["sbp"][0]) == cfg["scenario"]["duration_sec"] // 5     # 0.2 Hz
    assert len(s["temp"][0]) == cfg["scenario"]["duration_sec"] // 10   # 0.1 Hz


def test_fault_leaves_patient_truth_untouched(cfg):
    """A fault must change measurements only, never the patient labels."""
    rng = np.random.default_rng(3)
    s = generate_scenario(rng, cfg, "P0", "P0_S0")
    before = s["y"][:, :4].copy()
    f = F.make_fault(rng, "spo2", "disconnect", 20, 60)
    F.apply_fault(rng, s["streams"], f)
    t, v = s["streams"]["spo2"]
    assert (v[(t >= 20) & (t < 60)] == 0).all()
    np.testing.assert_array_equal(s["y"][:, :4], before)


def test_masked_label_when_relevant_sensor_faulty(windows):
    spo2_fault = windows[windows.fault_sensor == "spo2"]
    assert len(spo2_fault) > 0 and (spo2_fault.m_hypoxia == 0).all()
    assert (windows[windows.fault_sensor == "rr"].m_hypoxia == 1).all()


def test_fault_without_patient_anomaly_exists(windows):
    only_fault = windows[(windows.y_sensor_fault == 1) &
                         (windows[["y_arrhythmia", "y_hypoxia", "y_bp", "y_hyperthermia"]].sum(axis=1) == 0)]
    assert len(only_fault) > 0
