import numpy as np
from tnnvitals.data import split as SP
from tnnvitals.prep.features import feature_names


def test_no_patient_or_scenario_leakage(windows, cfg, tmp_path):
    SP.run(windows, cfg, out_dir=tmp_path)
    ids = {n: np.load(tmp_path / f"{n}.npz", allow_pickle=True) for n in ("train", "val", "test")}
    pat = {n: set(d["patient_id"]) for n, d in ids.items()}
    scn = {n: set(d["scenario_id"]) for n, d in ids.items()}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not pat[a] & pat[b], f"patient leak {a}/{b}"
        assert not scn[a] & scn[b], f"scenario leak {a}/{b}"


def test_normalisation_uses_train_only(windows, cfg):
    parts = SP.split_patients(windows, cfg)
    feats = feature_names()
    tr = windows[windows.patient_id.isin(parts["train"])]
    norm = SP.fit_norm(tr, feats)
    np.testing.assert_allclose(norm["mean"][0], np.nanmean(tr[feats[0]]), rtol=1e-6)
    x = SP.normalise(tr, feats, norm)
    assert np.isfinite(x).all()


def test_sequences_stay_inside_scenarios(windows, cfg, tmp_path):
    SP.run(windows, cfg, out_dir=tmp_path)
    d = np.load(tmp_path / "train.npz", allow_pickle=True)
    L = cfg["windowing"]["seq_len"]
    assert d["X"].shape[1] == L and d["X"].shape[2] == len(feature_names())
    assert d["window_idx"].min() >= L - 1          # first sequence ends at window L-1
    per = cfg["scenario"]["duration_sec"] // cfg["windowing"]["window_sec"] - L + 1
    _, counts = np.unique(d["scenario_id"], return_counts=True)
    assert (counts == per).all()
