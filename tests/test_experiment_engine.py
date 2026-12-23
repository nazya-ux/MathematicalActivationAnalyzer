import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import Tensor, nn

from activations import create_activation
from experiments.config import ExperimentConfig, parse_seeds
from experiments.runner import ExperimentResult, RunResult, run_experiment, summarize_experiment
from experiments.storage import get_experiment, list_experiments, save_experiment


class _NonFiniteOutput(nn.Module):
    def forward(self, inputs: Tensor) -> Tensor:
        return torch.full_like(inputs, math.inf)


class _NonFiniteGradientFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx: object, inputs: Tensor) -> Tensor:
        return inputs.clone()

    @staticmethod
    def backward(ctx: object, gradient: Tensor) -> tuple[Tensor]:
        return (torch.full_like(gradient, math.nan),)


class _NonFiniteGradient(nn.Module):
    def forward(self, inputs: Tensor) -> Tensor:
        return _NonFiniteGradientFunction.apply(inputs)


class _OverflowingLoss(nn.Module):
    def forward(self, inputs: Tensor) -> Tensor:
        return torch.full_like(inputs, 1e30)


class ExperimentEngineTests(unittest.TestCase):
    def test_configured_activations_train_across_multiple_seeds(self) -> None:
        progress = []
        config = ExperimentConfig(
            epochs=3,
            seeds=(3, 11),
            target="x²",
        )

        result = run_experiment(config, progress.append)

        self.assertEqual(len(result.runs), 12)
        self.assertTrue(all(run.status == "success" for run in result.runs))
        self.assertTrue(all(len(run.losses) == config.epochs for run in result.runs))
        self.assertTrue(all(run.final_loss is not None for run in result.runs))
        self.assertEqual({run.seed for run in result.runs}, {3, 11})
        self.assertEqual(len(progress), config.epochs * len(result.runs))
        for activation in config.activations:
            with self.subTest(activation=activation):
                self.assertEqual(
                    sum(run.activation == activation for run in result.runs),
                    len(config.seeds),
                )

    def test_supported_target_functions_train(self) -> None:
        for target in ExperimentConfig.SUPPORTED_TARGETS:
            with self.subTest(target=target):
                result = run_experiment(
                    ExperimentConfig(
                        activations=ExperimentConfig.SUPPORTED_ACTIVATIONS,
                        seeds=(5,),
                        epochs=2,
                        target=target,
                    )
                )
                self.assertTrue(
                    all(run.status == "success" for run in result.runs),
                    msg=[run.failure_reason for run in result.runs if run.status == "failed"],
                )

    def test_shared_activation_factories_build_all_six_modules(self) -> None:
        expected_types = {
            "ReLU": nn.ReLU,
            "Tanh": nn.Tanh,
            "GELU": nn.GELU,
            "Original Zeta": type(create_activation("Original Zeta", terms=1)),
            "Even-Zeta": type(create_activation("Even-Zeta", terms=1)),
            "Normalized-Zeta": type(
                create_activation("Normalized-Zeta", terms=1, alpha=2.0)
            ),
        }
        for name, expected_type in expected_types.items():
            with self.subTest(activation=name):
                self.assertIsInstance(create_activation(name, terms=1, alpha=2), expected_type)

    def test_invalid_configuration_values_are_rejected(self) -> None:
        invalid_configs = (
            {"learning_rate": 0},
            {"learning_rate": math.inf},
            {"learning_rate": 1.1},
            {"epochs": 0},
            {"epochs": True},
            {"epochs": 10001},
            {"hidden_size": -1},
            {"hidden_size": 513},
            {"seeds": ()},
            {"seeds": (1, 1)},
            {"seeds": (-1,)},
            {"seeds": tuple(range(101))},
            {"activations": ()},
            {"activations": ("ReLU", "ReLU")},
            {"activations": ("unsupported",)},
            {"target": "cos(x)"},
            {"zeta_terms": 0},
            {"zeta_terms": 501},
            {"alpha": 0},
            {"alpha": math.nan},
            {"alpha": 5.1},
        )
        for values in invalid_configs:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    ExperimentConfig(**values)

        self.assertEqual(parse_seeds("1, 42,2026"), (1, 42, 2026))
        for invalid_seeds in ("", "1,,2", "1.5", "1,word"):
            with self.subTest(seeds=invalid_seeds):
                with self.assertRaises(ValueError):
                    parse_seeds(invalid_seeds)

    def test_nonfinite_outputs_gradients_and_losses_fail_explicitly(self) -> None:
        failures = (
            (_NonFiniteOutput(), "Non-finite model output"),
            (_NonFiniteGradient(), "Non-finite gradient"),
            (_OverflowingLoss(), "Non-finite loss"),
        )
        for activation, expected_reason in failures:
            with self.subTest(reason=expected_reason):
                config = ExperimentConfig(
                    activations=("ReLU",),
                    seeds=(1,),
                    epochs=2,
                )
                with patch(
                    "experiments.runner.create_activation",
                    return_value=activation,
                ):
                    result = run_experiment(config)

                run = result.runs[0]
                self.assertEqual(run.status, "failed")
                self.assertIsNone(run.final_loss)
                self.assertIn(expected_reason, run.failure_reason)

    def test_failed_activation_does_not_discard_successful_runs(self) -> None:
        config = ExperimentConfig(
            activations=("ReLU", "Tanh"),
            seeds=(7,),
            epochs=2,
        )
        original_factory = create_activation

        def factory(name: str, terms: int, alpha: float) -> nn.Module:
            if name == "Tanh":
                return _NonFiniteOutput()
            return original_factory(name, terms, alpha)

        with patch("experiments.runner.create_activation", side_effect=factory):
            result = run_experiment(config)

        self.assertEqual([run.status for run in result.runs], ["success", "failed"])
        self.assertIsNotNone(result.runs[0].final_loss)
        self.assertIsNone(result.runs[1].final_loss)
        self.assertIsNotNone(result.runs[1].failure_reason)

    def test_runs_are_reproducible_for_identical_configuration_and_seed(self) -> None:
        config = ExperimentConfig(
            activations=("Tanh",),
            seeds=(42,),
            epochs=5,
        )

        first = run_experiment(config).runs[0]
        second = run_experiment(config).runs[0]

        self.assertEqual(first.status, "success")
        self.assertEqual(second.status, "success")
        self.assertEqual(first.losses, second.losses)
        self.assertEqual(first.final_loss, second.final_loss)

    def test_summaries_exclude_failed_runs(self) -> None:
        config = ExperimentConfig(activations=("ReLU",), seeds=(1, 2, 3), epochs=1)
        result = ExperimentResult(
            config=config,
            runs=(
                RunResult("ReLU", 1, "success", (1.0,), 1.0, 0.1),
                RunResult("ReLU", 2, "failed", (2.0,), None, 0.1, "failed"),
                RunResult("ReLU", 3, "failed", (3.0,), None, 0.1, "non-finite"),
            ),
        )

        summary = summarize_experiment(result)[0]

        self.assertEqual(summary.successful_runs, 1)
        self.assertEqual(summary.failed_runs, 2)
        self.assertEqual(summary.mean_final_loss, 1.0)
        self.assertEqual(summary.population_standard_deviation, 0.0)

    def test_experiment_storage_round_trips_config_and_each_run(self) -> None:
        config = ExperimentConfig(
            activations=("ReLU", "Tanh"),
            seeds=(2,),
            epochs=2,
        )
        result = ExperimentResult(
            config=config,
            runs=(
                RunResult("ReLU", 2, "success", (1.0, 0.5), 0.4, 0.1),
                RunResult(
                    "Tanh",
                    2,
                    "failed",
                    (0.8,),
                    None,
                    0.02,
                    "Non-finite gradient at epoch 2",
                ),
            ),
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "experiments.sqlite3"
            save_experiment(result, database_path)

            restored = get_experiment(result.experiment_id, database_path)
            records = list_experiments(database_path)
            missing = get_experiment("missing", database_path)

        self.assertEqual(restored, result)
        self.assertEqual(records, [result])
        self.assertIsNone(missing)


if __name__ == "__main__":
    unittest.main()
