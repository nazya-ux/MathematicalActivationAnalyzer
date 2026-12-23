"""Finite-series Zeta-based PyTorch activation functions."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class _FiniteZetaActivation(nn.Module):
    """Shared differentiable finite-series implementation."""

    def __init__(self, terms: int = 50) -> None:
        super().__init__()
        if isinstance(terms, bool) or not isinstance(terms, int) or terms < 1:
            raise ValueError("terms must be a positive integer")
        self.terms = terms

    def _zeta_series(self, x: Tensor) -> Tensor:
        n = torch.arange(1, self.terms + 1, device=x.device, dtype=x.dtype)
        exponent = 2 + x.square()
        return torch.sum(n.pow(-exponent.unsqueeze(-1)), dim=-1)


class OriginalZetaActivation(_FiniteZetaActivation):
    r"""Approximate ``(6/pi**2) * x * zeta(2 + x**2)`` by a finite series."""

    def forward(self, x: Tensor) -> Tensor:
        return (6 / math.pi**2) * x * self._zeta_series(x)


class EvenZetaActivation(_FiniteZetaActivation):
    r"""Approximate ``(6/pi**2) * x**2 * zeta(2 + x**2)`` by a finite series."""

    def forward(self, x: Tensor) -> Tensor:
        return (6 / math.pi**2) * x.square() * self._zeta_series(x)


class NormalizedZetaActivation(_FiniteZetaActivation):
    r"""Bound Even-Zeta growth with a positive ``1 + alpha*x**2`` denominator."""

    def __init__(self, terms: int = 50, alpha: float = 1.0) -> None:
        super().__init__(terms=terms)
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        self.alpha = alpha

    def forward(self, x: Tensor) -> Tensor:
        numerator = (6 / math.pi**2) * x.square() * self._zeta_series(x)
        return numerator / (1 + self.alpha * x.square())
