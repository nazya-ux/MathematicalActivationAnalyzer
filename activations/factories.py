"""Shared constructors for activations used by the app and experiments."""

from __future__ import annotations

from collections.abc import Callable

from torch import nn

from activations.zeta import (
    EvenZetaActivation,
    NormalizedZetaActivation,
    OriginalZetaActivation,
)

ActivationFactory = Callable[[int, float], nn.Module]


def _relu(terms: int, alpha: float) -> nn.Module:
    return nn.ReLU()


def _tanh(terms: int, alpha: float) -> nn.Module:
    return nn.Tanh()


def _gelu(terms: int, alpha: float) -> nn.Module:
    return nn.GELU()


def _original_zeta(terms: int, alpha: float) -> nn.Module:
    return OriginalZetaActivation(terms=terms)


def _even_zeta(terms: int, alpha: float) -> nn.Module:
    return EvenZetaActivation(terms=terms)


def _normalized_zeta(terms: int, alpha: float) -> nn.Module:
    return NormalizedZetaActivation(terms=terms, alpha=alpha)


ACTIVATION_FACTORIES: dict[str, ActivationFactory] = {
    "ReLU": _relu,
    "Tanh": _tanh,
    "GELU": _gelu,
    "Original Zeta": _original_zeta,
    "Even-Zeta": _even_zeta,
    "Normalized-Zeta": _normalized_zeta,
}


def create_activation(name: str, terms: int = 50, alpha: float = 1.0) -> nn.Module:
    """Create one of the application's supported activation modules."""
    try:
        factory = ACTIVATION_FACTORIES[name]
    except KeyError as error:
        raise ValueError(f"Unsupported activation: {name}") from error
    return factory(terms, alpha)


__all__ = ["ACTIVATION_FACTORIES", "ActivationFactory", "create_activation"]
