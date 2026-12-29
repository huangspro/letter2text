"""Load YAML configuration values with dotted-key access."""

from pathlib import Path
from typing import Any

import yaml


class ConfigLoader:
    """Load and query a YAML configuration file.

    Example:
        config = ConfigLoader("data/config_medium.yaml")
        embed_dim = config.get("model.embed_dim")
    """

    def __init__(self, config_path: str | Path) -> None:
        self.config_path: Path = Path(config_path)

        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")

        self.config: dict[str, Any] = self._load_config()

    def _load_config(self) -> dict[str, Any]:
        """Load and validate the YAML mapping."""

        with open(self.config_path, "r", encoding="utf-8") as f:
            config: Any = yaml.safe_load(f)

        if not isinstance(config, dict):
            raise ValueError("Invalid YAML configuration.")

        return config

    def get(self, key: str, default: Any = None) -> Any:
        """Return a nested value or the default when the key is missing.

        Example:
            config.get("model.embed_dim")
            config.get("training.batch_size")
        """

        keys: list[str] = key.split(".")
        value: Any = self.config

        key_part: str
        for key_part in keys:
            if not isinstance(value, dict) or key_part not in value:
                return default

            value = value[key_part]

        return value

    def get_section(self, section: str) -> dict[str, Any]:
        """Return one top-level configuration section."""

        value: Any = self.config.get(section)

        if value is None:
            raise KeyError(f"Config section '{section}' not found.")

        return value

    def __getitem__(self, key: str) -> Any:
        """Allow dictionary-style access."""

        return self.config[key]
