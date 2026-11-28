"""Config loading. Project root is resolved from this file's location."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"


def load_config(path=None) -> dict:
    path = Path(path) if path else ROOT / "config" / "config.yaml"
    with open(path) as f:
        return yaml.safe_load(f)
