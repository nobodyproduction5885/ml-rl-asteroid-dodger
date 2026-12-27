"""Utilities for loading and expanding hyperparameter sweep configurations."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Sequence

try:  # pragma: no cover - optional dependency
    import yaml  # type: ignore
except ModuleNotFoundError:  # pragma: no cover - optional dependency fallback
    yaml = None  # type: ignore


class SweepConfigError(ValueError):
    """Raised when a sweep configuration file is invalid."""


@dataclass(frozen=True)
class HyperparameterRun:
    """Concrete set of hyperparameters produced from a sweep definition."""

    sweep_id: str
    run_id: str
    parameters: Mapping[str, Any]
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class HyperparameterSweep:
    """Declarative description of a hyperparameter sweep grid."""

    sweep_id: str
    description: str
    defaults: Mapping[str, Any] = field(default_factory=dict)
    grid: Mapping[str, Sequence[Any]] = field(default_factory=dict)
    tags: Sequence[str] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def iter_runs(self) -> Iterator[HyperparameterRun]:
        """Yield every parameter combination encoded in the sweep."""

        grid_keys = list(self.grid.keys())
        grid_values = [self.grid[key] for key in grid_keys]
        if any(len(values) == 0 for values in grid_values):
            empty = [
                key for key, values in zip(grid_keys, grid_values) if len(values) == 0
            ]
            raise SweepConfigError(
                f"Grid entries must contain at least one value: {', '.join(empty)}"
            )

        if not grid_keys:
            yield HyperparameterRun(
                sweep_id=self.sweep_id,
                run_id=f"{self.sweep_id}-001",
                parameters=dict(self.defaults),
                metadata=self._run_metadata(),
            )
            return

        for index, combination in enumerate(product(*grid_values), start=1):
            parameters = dict(self.defaults)
            for key, value in zip(grid_keys, combination):
                parameters[key] = value
            yield HyperparameterRun(
                sweep_id=self.sweep_id,
                run_id=f"{self.sweep_id}-{index:03d}",
                parameters=parameters,
                metadata=self._run_metadata(),
            )

    def _run_metadata(self) -> Mapping[str, Any]:
        meta: Dict[str, Any] = {
            "description": self.description,
            "tags": list(self.tags),
        }
        meta.update(self.metadata)
        return meta

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "HyperparameterSweep":
        """Build a sweep object from a mapping parsed out of JSON/YAML."""

        if "sweep_id" not in payload:
            raise SweepConfigError("Missing required field 'sweep_id'.")
        sweep_id = str(payload["sweep_id"])
        description = str(payload.get("description", ""))
        defaults_raw = payload.get("defaults", {})
        if not isinstance(defaults_raw, Mapping):
            raise SweepConfigError(
                "'defaults' must be a mapping of parameter names to values."
            )
        grid_raw = payload.get("grid", {})
        if not isinstance(grid_raw, Mapping):
            raise SweepConfigError(
                "'grid' must be a mapping of parameter names to sequences."
            )
        tags_raw = payload.get("tags", ())
        tags = _normalise_tags(tags_raw)
        metadata_raw = payload.get("metadata", {})
        if not isinstance(metadata_raw, Mapping):
            raise SweepConfigError("'metadata' must be a mapping when provided.")

        defaults = dict(defaults_raw)
        grid: Dict[str, Sequence[Any]] = {}
        for key, value in grid_raw.items():
            grid[key] = _normalise_sequence(value, key=key)

        return cls(
            sweep_id=sweep_id,
            description=description,
            defaults=defaults,
            grid=grid,
            tags=tags,
            metadata=dict(metadata_raw),
        )


def _normalise_sequence(value: Any, *, key: str) -> Sequence[Any]:
    if isinstance(value, Mapping):
        raise SweepConfigError(
            f"Grid value for '{key}' must be a sequence of scalars, not a mapping."
        )
    if isinstance(value, (str, bytes, bytearray)):
        return (value,)
    if isinstance(value, Sequence):
        if len(value) == 0:
            raise SweepConfigError(f"Grid value list for '{key}' must not be empty.")
        return tuple(value)
    return (value,)


def _normalise_tags(tags: Any) -> Sequence[str]:
    if isinstance(tags, (str, bytes, bytearray)):
        return (str(tags),)
    if isinstance(tags, Sequence):
        return tuple(str(item) for item in tags)
    return tuple()


def load_hyperparameter_sweep(path: str | Path) -> HyperparameterSweep:
    """Load a hyperparameter sweep from a JSON or YAML file."""

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(file_path)
    payload = _load_payload(file_path)
    if not isinstance(payload, Mapping):
        raise SweepConfigError("Sweep configuration must decode into a mapping.")
    return HyperparameterSweep.from_mapping(payload)


def _load_payload(path: Path) -> Any:
    suffix = path.suffix.lower()
    if suffix in {".json"}:
        return json.loads(path.read_text())
    if suffix in {".yaml", ".yml"}:
        if yaml is None:
            raise RuntimeError(
                "YAML support requires the optional 'pyyaml' dependency. "
                "Install it to load YAML sweeps."
            )
        return yaml.safe_load(path.read_text())  # type: ignore[no-any-return]
    raise ValueError(f"Unsupported sweep configuration format: {path.suffix}")


__all__ = [
    "HyperparameterRun",
    "HyperparameterSweep",
    "SweepConfigError",
    "load_hyperparameter_sweep",
]
