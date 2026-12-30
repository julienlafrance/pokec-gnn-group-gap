"""An experiment is a YAML file: which question is asked of the data, and how it is run."""

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class SensitiveAttribute:
    """Binary group: 1 where ``column >= min_value``, 0 elsewhere (including unknown values, stored as 0)."""

    name: str
    column: str
    min_value: float


@dataclass(frozen=True)
class ValidNodes:
    """Nodes that can be used as examples. The others stay in the graph but are never trained or scored on.

    ``exactly_one_of``: exactly one of these columns is positive (one declared answer).
    ``positive``: each of these columns is positive (the value is known).
    """

    exactly_one_of: tuple[str, ...] = ()
    positive: tuple[str, ...] = ()
    expected_count: int | None = None


@dataclass(frozen=True)
class Training:
    learning_rate: float = 5e-3
    weight_decay: float = 5e-4
    dropout: float = 0.5
    max_epochs: int = 200
    patience: int = 30


@dataclass(frozen=True)
class Experiment:
    name: str
    dataset: str
    target: str
    sensitive: SensitiveAttribute
    valid: ValidNodes
    drop_features: tuple[str, ...]
    seeds: tuple[int, ...]
    hidden_dims: tuple[int, ...]
    methods: tuple[str, ...]
    valid_nodes_only: bool = False  # drop the other nodes, and their edges, from the graph
    training: Training = field(default_factory=Training)


def _tuples(section: dict) -> dict:
    return {key: tuple(value) if isinstance(value, list) else value for key, value in section.items()}


def load_experiment(path: Path) -> Experiment:
    """Read an experiment file. An unknown key raises ``TypeError`` instead of being ignored."""
    raw = _tuples(yaml.safe_load(path.read_text(encoding="utf-8")))
    raw["sensitive"] = SensitiveAttribute(**raw["sensitive"])
    raw["valid"] = ValidNodes(**_tuples(raw.get("valid") or {}))
    raw["training"] = Training(**(raw.get("training") or {}))
    return Experiment(**raw)
