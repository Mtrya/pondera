"""Training recipe settings; dataset and runtime locations stay in arguments."""

import math
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

from pondera.models.config import validate_model_config

DEFAULT_CONFIG_PATH = Path("configs/train.toml")


@dataclass
class TrainConfig:
    optimizer: str = "hyperball"
    muon_lr: float = 0.0375
    adamw_lr: float = 3e-4
    warmup_fraction: float = 0.05
    min_lr_ratio: float = 0.1
    adamw_weight_decay: float = 0.0
    max_pack_tokens: int = 131_072
    packs_per_update: int = 8
    presentations: float = 1.0
    max_presented_documents: int | None = None
    documents: int | None = None
    max_document_tokens: int | None = None
    updates: int | None = None
    val_every: int = 10
    probe_think_every: int = 500
    probe_think_puzzles: int = 64
    probe_reasoning_tokens: int = 2048
    checkpoint_every: int = 50
    checkpoint_keep_last: int = 3
    seed: int = 640
    init_seed: int | None = None
    activation_checkpointing: bool = True

    @property
    def initialization_seed(self):
        return self.seed if self.init_seed is None else self.init_seed

    def validate(self):
        _integer("training", "max_pack_tokens", self.max_pack_tokens, 1)
        _integer("training", "packs_per_update", self.packs_per_update, 1)
        if type(self.activation_checkpointing) is not bool:
            raise ValueError("[training] activation_checkpointing must be a boolean")
        if self.optimizer not in ("hyperball", "muon"):
            raise ValueError("[training] optimizer must be hyperball or muon")
        for name in ("warmup_fraction", "min_lr_ratio"):
            value = getattr(self, name)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not 0 <= value <= 1
                or (name == "warmup_fraction" and value == 1)
            ):
                interval = "[0, 1)" if name == "warmup_fraction" else "[0, 1]"
                raise ValueError(f"[training] {name} must be finite and in {interval}")
        for name in (
            "documents",
            "max_presented_documents",
            "max_document_tokens",
            "updates",
            "val_every",
            "probe_think_every",
            "probe_think_puzzles",
            "probe_reasoning_tokens",
            "checkpoint_every",
            "checkpoint_keep_last",
            "seed",
            "init_seed",
        ):
            value = getattr(self, name)
            if value is not None:
                _integer(
                    "training",
                    name,
                    value,
                    0
                    if name
                    in {
                        "val_every",
                        "probe_think_every",
                        "probe_reasoning_tokens",
                        "checkpoint_every",
                        "seed",
                        "init_seed",
                    }
                    else 1,
                )
        for name in ("muon_lr", "adamw_lr", "adamw_weight_decay", "presentations"):
            value = getattr(self, name)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value < 0
                or (name == "presentations" and value == 0)
            ):
                raise ValueError(
                    f"[training] {name} must be finite and {'positive' if name == 'presentations' else 'nonnegative'}"
                )


def _table(values, name, allowed):
    if not isinstance(values, dict):
        raise ValueError(f"[{name}] must be a table")
    unknown = set(values) - set(allowed)
    if unknown:
        raise ValueError(f"Unknown config key in [{name}]: {sorted(unknown)[0]}")
    return values


def _integer(section, name, value, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"[{section}] {name} must be an integer at least {minimum}")


def load_config(path=DEFAULT_CONFIG_PATH):
    """Read model parameters and training settings from one TOML recipe.

    Optional training fields inherit TrainConfig defaults. Vocabulary size
    is derived from encoded data, so it cannot be specified in the recipe.
    """
    with Path(path).open("rb") as handle:
        values = tomllib.load(handle)
    _table(values, "root", {"model", "training"})
    for section in ("model", "training"):
        if section not in values:
            raise ValueError(f"Missing config section: [{section}]")
    model = values["model"]
    validate_model_config(model)
    training = _table(
        values["training"], "training", {field.name for field in fields(TrainConfig)}
    )
    config = TrainConfig(**training)
    config.validate()
    return model, config
