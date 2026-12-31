"""Project configuration and relative-path resolution utilities."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def get_project_root(start: Path | None = None) -> Path:
    """Resolve project root without hardcoding absolute paths."""
    candidate = (start or Path.cwd()).resolve()
    for path in [candidate, *candidate.parents]:
        if (path / "data" / "processed").exists() and (path / "config" / "experiment_config.json").exists():
            return path
    if (Path("..") / "data" / "processed").exists():
        return Path("..").resolve()
    return Path(".").resolve()


@dataclass(frozen=True)
class ProjectConfig:
    root: Path
    raw: dict[str, Any]

    @property
    def random_seed(self) -> int:
        return int(self.raw["random_seed"])

    @property
    def id_col(self) -> str:
        return self.raw["columns"]["id"]

    @property
    def duration_col(self) -> str:
        return self.raw["columns"]["duration"]

    @property
    def event_col(self) -> str:
        return self.raw["columns"]["event"]

    @property
    def study_col(self) -> str:
        return self.raw["columns"]["study"]

    @property
    def categorical_ohe_cols(self) -> list[str]:
        return list(self.raw["columns"]["categorical_ohe"])

    @property
    def forbidden_features(self) -> list[str]:
        return list(self.raw["columns"]["forbidden_features"])

    @property
    def n_splits(self) -> int:
        return int(self.raw["cv"]["n_splits"])

    @property
    def n_repeats_tuning(self) -> int:
        return int(self.raw["cv"]["n_repeats_tuning"])

    @property
    def horizons_days(self) -> list[int]:
        return [int(x) for x in self.raw["evaluation"]["horizons_days"]]

    @property
    def tau_ipcw_days(self) -> float:
        return float(self.raw["evaluation"]["tau_ipcw_days"])

    def path(self, key: str) -> Path:
        return self.root / self.raw["paths"][key]


def load_config(project_root: Path | None = None) -> ProjectConfig:
    """Load experiment_config.json relative to the resolved project root."""
    root = get_project_root(project_root)
    cfg_path = root / "config" / "experiment_config.json"
    with cfg_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return ProjectConfig(root=root, raw=data)
