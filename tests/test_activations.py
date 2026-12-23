import math
import unittest

import torch
from torch import nn

from activations import (
    EvenZetaActivation,
    NormalizedZetaActivation,
    OriginalZetaActivation,
)


class ActivationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.activations = {
            "ReLU": nn.ReLU(),
            "Tanh": nn.Tanh(),
            "GELU": nn.GELU(),
            "Original Zeta": OriginalZetaActivation(terms=50),
            "Even-Zeta": EvenZetaActivation(terms=50),
            "Normalized-Zeta": NormalizedZetaActivation(terms=50, alpha=1.0),
        }

    def test_all_activations_are_zero_at_zero(self) -> None:
        x = torch.zeros(1, dtype=torch.float64)
        for name, activation in self.activations.items():
            with self.subTest(activation=name):
                torch.testing.assert_close(activation(x), torch.zeros_like(x))

    def test_symmetry_matches_each_definition(self) -> None:
        x = torch.tensor([0.2, 0.9, 1.7], dtype=torch.float64)
        odd = ("Tanh", "Original Zeta")
        even = ("Even-Zeta", "Normalized-Zeta")

        for name, activation in self.activations.items():
            positive = activation(x)
            negative = activation(-x)
            with self.subTest(activation=name):
                if name in odd:
                    torch.testing.assert_close(negative, -positive)
                elif name in even:
                    torch.testing.assert_close(negative, positive)
                else:
                    self.assertFalse(torch.allclose(negative, positive))
                    self.assertFalse(torch.allclose(negative, -positive))

    def test_standard_activations_match_pytorch_definitions(self) -> None:
        x = torch.tensor([-4.0, -0.5, 0.0, 0.5, 4.0], dtype=torch.float64)
        torch.testing.assert_close(self.activations["ReLU"](x), torch.relu(x))
        torch.testing.assert_close(self.activations["Tanh"](x), torch.tanh(x))
        torch.testing.assert_close(
            self.activations["GELU"](x),
            nn.functional.gelu(x, approximate="none"),
        )

    def test_finite_series_uses_exactly_the_configured_terms(self) -> None:
        x = torch.tensor([-1.2, 0.3, 1.4], dtype=torch.float64)
        constant = 6 / math.pi**2

        for terms in (1, 7, 50):
            expected_original = []
            expected_even = []
            for value in x.tolist():
                series = sum(
                    n ** (-(2 + value**2))
                    for n in range(1, terms + 1)
                )
                expected_original.append(constant * value * series)
                expected_even.append(constant * value**2 * series)

            with self.subTest(terms=terms):
                torch.testing.assert_close(
                    OriginalZetaActivation(terms=terms)(x),
                    torch.tensor(expected_original, dtype=x.dtype),
                )
                torch.testing.assert_close(
                    EvenZetaActivation(terms=terms)(x),
                    torch.tensor(expected_even, dtype=x.dtype),
                )

        self.assertNotEqual(
            OriginalZetaActivation(terms=1)(x[1]).item(),
            OriginalZetaActivation(terms=7)(x[1]).item(),
        )

    def test_normalized_zeta_applies_alpha_to_the_denominator(self) -> None:
        x = torch.tensor([-1.5, -0.4, 0.4, 1.5], dtype=torch.float64)
        even = EvenZetaActivation(terms=23)(x)
        alpha = 1.7
        normalized = NormalizedZetaActivation(terms=23, alpha=alpha)(x)

        torch.testing.assert_close(normalized, even / (1 + alpha * x.square()))
        self.assertFalse(
            torch.allclose(
                normalized,
                NormalizedZetaActivation(terms=23, alpha=0.5)(x),
            )
        )

    def test_outputs_are_finite_on_reasonable_and_large_inputs(self) -> None:
        x = torch.linspace(-100, 100, 1001, dtype=torch.float32)
        large_x = torch.tensor([-1000.0, 0.0, 1000.0], dtype=torch.float32)
        for name, activation in self.activations.items():
            with self.subTest(activation=name):
                self.assertTrue(torch.isfinite(activation(x)).all().item())
                self.assertTrue(torch.isfinite(activation(large_x)).all().item())

    def test_large_input_limits_match_the_constructed_functions(self) -> None:
        x = torch.tensor(1000.0, dtype=torch.float64)
        constant = 6 / math.pi**2
        torch.testing.assert_close(
            OriginalZetaActivation(terms=50)(x),
            constant * x,
        )
        torch.testing.assert_close(
            EvenZetaActivation(terms=50)(x),
            constant * x.square(),
        )
        torch.testing.assert_close(
            NormalizedZetaActivation(terms=50, alpha=1.5)(x),
            torch.tensor(constant / 1.5, dtype=x.dtype),
            rtol=1e-6,
            atol=1e-12,
        )

    def test_standard_activation_large_input_behaviour(self) -> None:
        x = torch.tensor([-100.0, 100.0], dtype=torch.float64)
        torch.testing.assert_close(
            self.activations["ReLU"](x),
            torch.tensor([0.0, 100.0], dtype=x.dtype),
        )
        torch.testing.assert_close(
            self.activations["Tanh"](x),
            torch.tensor([-1.0, 1.0], dtype=x.dtype),
        )
        torch.testing.assert_close(
            self.activations["GELU"](x),
            torch.tensor([0.0, 100.0], dtype=x.dtype),
        )

    def test_invalid_series_lengths_are_rejected(self) -> None:
        for terms in (0, -1, 1.5, True):
            with self.subTest(terms=terms):
                with self.assertRaises(ValueError):
                    OriginalZetaActivation(terms=terms)

    def test_normalized_zeta_rejects_nonpositive_or_nonfinite_alpha(self) -> None:
        for alpha in (0.0, -0.5, math.nan, math.inf, -math.inf):
            with self.subTest(alpha=alpha):
                with self.assertRaises(ValueError):
                    NormalizedZetaActivation(alpha=alpha)


if __name__ == "__main__":
    unittest.main()
