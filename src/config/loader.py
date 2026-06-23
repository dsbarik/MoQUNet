from pathlib import Path

import yaml
from pydantic import ValidationError

from .schema import Config


def load_config(path: str | Path) -> Config:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {str(path)}")

    with path.open("r") as f:
        raw_cfg = yaml.safe_load(f)

    try:
        return Config(**raw_cfg)
    except ValidationError as e:
        raise e
