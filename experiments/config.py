"""Validated configuration for reproducible activation experiments."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

from activations.factories import ACTIVATION_FACTORIES

TARGET_FUNCTIONS = ("x²", "x³", "sin(x)")
MAX_EPOCHS = 10000
MAX_HIDDEN_SIZE = 512
MAX_SEEDS = 100
MAX_ZETA_TERMS = 500


def parse_seeds(value: str) -> tuple[int, ...]:
    """Parse a comma-separated seed list and reject ambiguous input."""
    parts = value.split(",")
    if not parts or any(not part.strip() for part in parts):
        raise ValueError("Enter one or more comma-separated integer seeds.")
    try:
        return tuple(int(part.strip()) for part in parts)
    except ValueError as error:
        raise ValueError("Seeds must be comma-separated integers.") from error


@dataclass(frozen=True)
class ExperimentConfig:
    """Shared settings applied equally to each activation and seed."""

    learning_rate: float = 0.01
    epochs: int = 1000
    hidden_size: int = 16
    seeds: tuple[int, ...] = (1, 10, 42, 100, 2026)
    activations: tuple[str, ...] = tuple(ACTIVATION_FACTORIES)
    target: str = "x²"
    zeta_terms: int = 50
    alpha: float = 1.0

    SUPPORTED_TARGETS: ClassVar[tuple[str, ...]] = TARGET_FUNCTIONS
    SUPPORTED_ACTIVATIONS: ClassVar[tuple[str, ...]] = tuple(ACTIVATION_FACTORIES)

    def __post_init__(self) -> None:
        if (
            isinstance(self.learning_rate, bool)
            or not isinstance(self.learning_rate, (int, float))
            or not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0
            or self.learning_rate > 1.0
        ):
            raise ValueError("learning_rate must be finite and in (0, 1]")
        if (
            isinstance(self.epochs, bool)
            or not isinstance(self.epochs, int)
            or not 1 <= self.epochs <= MAX_EPOCHS
        ):
            raise ValueError(f"epochs must be an integer from 1 to {MAX_EPOCHS}")
        if (
            isinstance(self.hidden_size, bool)
            or not isinstance(self.hidden_size, int)
            or not 1 <= self.hidden_size <= MAX_HIDDEN_SIZE
        ):
            raise ValueError(f"hidden_size must be an integer from 1 to {MAX_HIDDEN_SIZE}")
        if (
            isinstance(self.zeta_terms, bool)
            or not isinstance(self.zeta_terms, int)
            or not 1 <= self.zeta_terms <= MAX_ZETA_TERMS
        ):
            raise ValueError(
                f"zeta_terms must be an integer from 1 to {MAX_ZETA_TERMS}"
            )
        if (
            isinstance(self.alpha, bool)
            or not isinstance(self.alpha, (int, float))
            or not math.isfinite(self.alpha)
            or not 0 < self.alpha <= 5.0
        ):
            raise ValueError("alpha must be finite and in (0, 5]")
        if self.target not in self.SUPPORTED_TARGETS:
            raise ValueError(f"Unsupported target function: {self.target}")

        activations = tuple(self.activations)
        if not activations:
            raise ValueError("Select at least one activation")
        if any(not isinstance(name, str) for name in activations):
            raise ValueError("Activation names must be strings")
        if len(set(activations)) != len(activations):
            raise ValueError("Activations must not contain duplicates")
        unsupported = set(activations).difference(self.SUPPORTED_ACTIVATIONS)
        if unsupported:
            raise ValueError(f"Unsupported activation(s): {', '.join(sorted(unsupported))}")
        object.__setattr__(self, "activations", activations)

        seeds = tuple(self.seeds)
        if not seeds:
            raise ValueError("Enter at least one random seed")
        if len(seeds) > MAX_SEEDS:
            raise ValueError(f"Choose no more than {MAX_SEEDS} random seeds")
        if any(
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or seed < 0
            or seed > 2**32 - 1
            for seed in seeds
        ):
            raise ValueError("Seeds must be integers between 0 and 4294967295")
        if len(set(seeds)) != len(seeds):
            raise ValueError("Seeds must not contain duplicates")
        object.__setattr__(self, "seeds", seeds)
