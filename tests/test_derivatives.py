import math
import unittest

import torch
from torch import nn

from activations import (
    EvenZetaActivation,
    NormalizedZetaActivation,
    OriginalZetaActivation,
)
from components.mathematical_analysis import _compute_activation_derivatives


def _analytic_zeta_derivatives(
    x: torch.Tensor,
    activation: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    terms = activation.terms
    n = torch.arange(1, terms + 1, dtype=x.dtype, device=x.device)
    log_n = torch.log(n)
    weights = n.pow(-(2 + x.square().unsqueeze(-1)))
    s0 = weights.sum(dim=-1)
    s1 = (weights * log_n).sum(dim=-1)
    s2 = (weights * log_n.square()).sum(dim=-1)
    constant = 6 / math.pi**2

    if isinstance(activation, OriginalZetaActivation):
        first = constant * (s0 - 2 * x.square() * s1)
        second = constant * (-6 * x * s1 + 4 * x.pow(3) * s2)
        return first, second

    even = constant * x.square() * s0
    even_first = constant * (2 * x * s0 - 2 * x.pow(3) * s1)
    even_second = constant * (
        2 * s0 - 10 * x.square() * s1 + 4 * x.pow(4) * s2
    )
    if isinstance(activation, EvenZetaActivation):
        return even_first, even_second

    alpha = activation.alpha
    denominator = 1 + alpha * x.square()
    denominator_first = 2 * alpha * x
    denominator_second = 2 * alpha
    first = even_first / denominator - even * denominator_first / denominator.square()
    second = (
        even_second / denominator
        - 2 * even_first * denominator_first / denominator.square()
        - even * denominator_second / denominator.square()
        + 2 * even * denominator_first.square() / denominator.pow(3)
    )
    return first, second


class DerivativeTests(unittest.TestCase):
    def test_values_and_derivatives_at_zero(self) -> None:
        x = torch.zeros(1, dtype=torch.float64)
        terms = 13
        series_at_zero = sum(n**-2 for n in range(1, terms + 1))
        constant = 6 / math.pi**2
        activations = {
            "ReLU": (nn.ReLU(), 0.0, 0.0),
            "Tanh": (nn.Tanh(), 1.0, 0.0),
            "GELU": (nn.GELU(), 0.5, 2 / math.sqrt(2 * math.pi)),
            "Original Zeta": (
                OriginalZetaActivation(terms=terms),
                constant * series_at_zero,
                0.0,
            ),
            "Even-Zeta": (
                EvenZetaActivation(terms=terms),
                0.0,
                2 * constant * series_at_zero,
            ),
            "Normalized-Zeta": (
                NormalizedZetaActivation(terms=terms, alpha=1.4),
                0.0,
                2 * constant * series_at_zero,
            ),
        }

        for name, (activation, expected_first, expected_second) in activations.items():
            output, first, second = _compute_activation_derivatives(activation, x)
            with self.subTest(activation=name):
                torch.testing.assert_close(output, torch.zeros_like(x))
                torch.testing.assert_close(first, torch.tensor([expected_first], dtype=x.dtype))
                torch.testing.assert_close(second, torch.tensor([expected_second], dtype=x.dtype))

    def test_standard_activation_derivatives_match_analytic_formulas(self) -> None:
        x = torch.tensor([-1.4, -0.6, 0.6, 1.4], dtype=torch.float64)
        activations = {
            "ReLU": nn.ReLU(),
            "Tanh": nn.Tanh(),
            "GELU": nn.GELU(),
        }

        for name, activation in activations.items():
            output, first, second = _compute_activation_derivatives(activation, x)
            with self.subTest(activation=name):
                torch.testing.assert_close(output, activation(x))
                if name == "ReLU":
                    expected_first = (x > 0).to(x.dtype)
                    expected_second = torch.zeros_like(x)
                elif name == "Tanh":
                    expected_output = torch.tanh(x)
                    expected_first = 1 - expected_output.square()
                    expected_second = -2 * expected_output * expected_first
                else:
                    density = torch.exp(-x.square() / 2) / math.sqrt(2 * math.pi)
                    cdf = 0.5 * (1 + torch.erf(x / math.sqrt(2)))
                    expected_first = cdf + x * density
                    expected_second = (2 - x.square()) * density

                torch.testing.assert_close(first, expected_first)
                torch.testing.assert_close(second, expected_second)

    def test_zeta_activation_derivatives_match_finite_series_formulas(self) -> None:
        x = torch.tensor([-1.2, -0.4, 0.3, 1.1], dtype=torch.float64)
        activations = (
            OriginalZetaActivation(terms=19),
            EvenZetaActivation(terms=19),
            NormalizedZetaActivation(terms=19, alpha=1.3),
        )

        for activation in activations:
            with self.subTest(activation=type(activation).__name__):
                _, first, second = _compute_activation_derivatives(activation, x)
                expected_first, expected_second = _analytic_zeta_derivatives(x, activation)
                torch.testing.assert_close(first, expected_first, rtol=1e-10, atol=1e-12)
                torch.testing.assert_close(second, expected_second, rtol=1e-10, atol=1e-12)

    def test_autograd_derivatives_match_central_finite_differences(self) -> None:
        x = torch.tensor([-1.3, -0.6, 0.6, 1.3], dtype=torch.float64)
        activations = (
            nn.ReLU(),
            nn.Tanh(),
            nn.GELU(),
            OriginalZetaActivation(terms=23),
            EvenZetaActivation(terms=23),
            NormalizedZetaActivation(terms=23, alpha=0.8),
        )
        step = 1e-3

        for activation in activations:
            _, first, second = _compute_activation_derivatives(activation, x)
            with torch.no_grad():
                center = activation(x)
                plus = activation(x + step)
                minus = activation(x - step)
                numerical_first = (plus - minus) / (2 * step)
                numerical_second = (plus - 2 * center + minus) / step**2

            with self.subTest(activation=type(activation).__name__):
                torch.testing.assert_close(
                    first,
                    numerical_first,
                    rtol=5e-4,
                    atol=1e-5,
                )
                torch.testing.assert_close(
                    second,
                    numerical_second,
                    rtol=2e-3,
                    atol=5e-5,
                )

    def test_analysis_control_limits_have_finite_derivatives(self) -> None:
        x = torch.linspace(-20, 20, 401, dtype=torch.float32)
        activations = (
            nn.ReLU(),
            nn.Tanh(),
            nn.GELU(),
            OriginalZetaActivation(terms=500),
            EvenZetaActivation(terms=500),
            NormalizedZetaActivation(terms=500, alpha=0.05),
        )

        for activation in activations:
            output, first, second = _compute_activation_derivatives(activation, x)
            with self.subTest(activation=type(activation).__name__):
                self.assertTrue(torch.isfinite(output).all().item())
                self.assertTrue(torch.isfinite(first).all().item())
                self.assertTrue(torch.isfinite(second).all().item())

    def test_linear_one_term_original_zeta_has_zero_second_derivative(self) -> None:
        activation = OriginalZetaActivation(terms=1)
        x = torch.tensor([-2.0, 0.0, 2.0], dtype=torch.float64)
        _, first, second = _compute_activation_derivatives(activation, x)

        torch.testing.assert_close(first, torch.full_like(x, 6 / math.pi**2))
        torch.testing.assert_close(second, torch.zeros_like(x))


if __name__ == "__main__":
    unittest.main()
