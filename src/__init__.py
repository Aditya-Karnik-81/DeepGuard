"""DeepGuard deepfake detection ML package."""

from pathlib import Path
from typing import Any

import yaml

CLASS_NAMES = {0: "REAL", 1: "FAKE"}
LABEL_TO_INDEX = {"REAL": 0, "FAKE": 1}


def load_config(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Load YAML configuration from disk."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid configuration format in {path}")
    return config
