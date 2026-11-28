import pytest
from tnnvitals.config import load_config
from tnnvitals.data.build_dataset import build


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def windows(cfg):
    return build(cfg, n_patients=40, scenarios_per_patient=3, show_progress=False)
