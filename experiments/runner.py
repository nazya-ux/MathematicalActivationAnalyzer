"""Deterministic PyTorch training runs with per-run numerical failure isolation."""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Lock
from typing import Callable, Literal

import torch
from torch import Tensor, nn

from activations.factories import create_activation
from experiments.config import ExperimentConfig

RunStatus = Literal["success", "failed"]


@dataclass(frozen=True)
class RunResult:
    activation: str
    seed: int
    status: RunStatus
    losses: tuple[float, ...]
    final_loss: float | None
    duration_seconds: float
    failure_reason: str | None = None

    def __post_init__(self) -> None:
        if self.status not in ("success", "failed"):
            raise ValueError("status must be 'success' or 'failed'")
        if (
            isinstance(self.duration_seconds, bool)
            or not math.isfinite(self.duration_seconds)
            or self.duration_seconds < 0
        ):
            raise ValueError("duration_seconds must be finite and nonnegative")
        if any(not math.isfinite(loss) for loss in self.losses):
            raise ValueError("loss history must contain only finite values")
        if self.status == "success":
            if (
                self.final_loss is None
                or not math.isfinite(self.final_loss)
                or self.failure_reason is not None
            ):
                raise ValueError("successful runs require a finite final loss")
        elif self.final_loss is not None or not self.failure_reason:
            raise ValueError("failed runs require a reason and no final loss")


@dataclass(frozen=True)
class ExperimentResult:
    config: ExperimentConfig
    runs: tuple[RunResult, ...]
    experiment_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


@dataclass(frozen=True)
class ProgressUpdate:
    completed_runs: int
    total_runs: int
    activation: str
    seed: int
    epoch: int
    total_epochs: int
    loss: float


@dataclass(frozen=True)
class ActivationSummary:
    activation: str
    successful_runs: int
    failed_runs: int
    mean_final_loss: float | None
    population_standard_deviation: float | None


ProgressCallback = Callable[[ProgressUpdate], None]
_RNG_LOCK = Lock()


class _RunFailure(Exception):
    pass


def _target_values(x: Tensor, target: str) -> Tensor:
    if target == "x²":
        return x.square()
    if target == "x³":
        return x.pow(3)
    if target == "sin(x)":
        return torch.sin(x)
    raise ValueError(f"Unsupported target function: {target}")


def _is_finite(tensor: Tensor) -> bool:
    return bool(torch.isfinite(tensor).all().item())


def _train_single_run(
    config: ExperimentConfig,
    activation_name: str,
    seed: int,
    run_index: int,
    total_runs: int,
    on_progress: ProgressCallback | None,
) -> RunResult:
    start = time.perf_counter()
    losses: list[float] = []
    try:
        with _RNG_LOCK, torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = nn.Sequential(
                nn.Linear(1, config.hidden_size),
                create_activation(activation_name, config.zeta_terms, config.alpha),
                nn.Linear(config.hidden_size, 1),
            )
            inputs = torch.linspace(-2, 2, 200, dtype=torch.float32).reshape(-1, 1)
            targets = _target_values(inputs, config.target)
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

            for epoch in range(config.epochs):
                predictions = model(inputs)
                if not _is_finite(predictions):
                    raise _RunFailure(f"Non-finite model output at epoch {epoch + 1}")

                loss = criterion(predictions, targets)
                if not _is_finite(loss):
                    raise _RunFailure(f"Non-finite loss at epoch {epoch + 1}")

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradients = [
                    parameter.grad
                    for parameter in model.parameters()
                    if parameter.grad is not None
                ]
                if any(not _is_finite(gradient) for gradient in gradients):
                    raise _RunFailure(f"Non-finite gradient at epoch {epoch + 1}")

                loss_value = float(loss.detach().item())
                losses.append(loss_value)
                optimizer.step()
                if any(
                    not _is_finite(parameter)
                    for parameter in model.parameters()
                ):
                    raise _RunFailure(
                        f"Non-finite model parameter after epoch {epoch + 1}"
                    )
                optimizer_tensors = [
                    value
                    for state in optimizer.state.values()
                    for value in state.values()
                    if isinstance(value, Tensor)
                ]
                if any(not _is_finite(value) for value in optimizer_tensors):
                    raise _RunFailure(
                        f"Non-finite optimizer state after epoch {epoch + 1}"
                    )

                if on_progress is not None:
                    on_progress(
                        ProgressUpdate(
                            completed_runs=run_index,
                            total_runs=total_runs,
                            activation=activation_name,
                            seed=seed,
                            epoch=epoch + 1,
                            total_epochs=config.epochs,
                            loss=loss_value,
                        )
                    )

            with torch.no_grad():
                final_predictions = model(inputs)
                if not _is_finite(final_predictions):
                    raise _RunFailure("Non-finite model output during final evaluation")
                final_loss = criterion(final_predictions, targets)
                if not _is_finite(final_loss):
                    raise _RunFailure("Non-finite loss during final evaluation")
                final_loss_value = float(final_loss.item())
    except _RunFailure as error:
        return RunResult(
            activation=activation_name,
            seed=seed,
            status="failed",
            losses=tuple(losses),
            final_loss=None,
            duration_seconds=time.perf_counter() - start,
            failure_reason=str(error),
        )
    except Exception as error:
        return RunResult(
            activation=activation_name,
            seed=seed,
            status="failed",
            losses=tuple(losses),
            final_loss=None,
            duration_seconds=time.perf_counter() - start,
            failure_reason=f"{type(error).__name__}: {error}",
        )

    if not math.isfinite(final_loss_value):
        return RunResult(
            activation=activation_name,
            seed=seed,
            status="failed",
            losses=tuple(losses),
            final_loss=None,
            duration_seconds=time.perf_counter() - start,
            failure_reason="Non-finite loss during final evaluation",
        )
    return RunResult(
        activation=activation_name,
        seed=seed,
        status="success",
        losses=tuple(losses),
        final_loss=final_loss_value,
        duration_seconds=time.perf_counter() - start,
    )


def run_experiment(
    config: ExperimentConfig,
    on_progress: ProgressCallback | None = None,
) -> ExperimentResult:
    """Run each activation/seed pair independently using shared settings."""
    if not isinstance(config, ExperimentConfig):
        raise TypeError("config must be an ExperimentConfig")

    total_runs = len(config.activations) * len(config.seeds)
    runs = []
    for run_index, (activation_name, seed) in enumerate(
        (
            (activation_name, seed)
            for activation_name in config.activations
            for seed in config.seeds
        )
    ):
        runs.append(
            _train_single_run(
                config,
                activation_name,
                seed,
                run_index,
                total_runs,
                on_progress,
            )
        )
    return ExperimentResult(config=config, runs=tuple(runs))


def summarize_experiment(result: ExperimentResult) -> tuple[ActivationSummary, ...]:
    """Summarize final losses using successful, finite runs only."""
    summaries = []
    for activation in result.config.activations:
        successful = [
            run
            for run in result.runs
            if run.activation == activation
            and run.status == "success"
            and run.final_loss is not None
            and math.isfinite(run.final_loss)
        ]
        losses = [run.final_loss for run in successful]
        if losses:
            mean_loss = sum(losses) / len(losses)
            standard_deviation = math.sqrt(
                sum((loss - mean_loss) ** 2 for loss in losses) / len(losses)
            )
        else:
            mean_loss = None
            standard_deviation = None
        summaries.append(
            ActivationSummary(
                activation=activation,
                successful_runs=len(successful),
                failed_runs=sum(
                    run.activation == activation and run.status == "failed"
                    for run in result.runs
                ),
                mean_final_loss=mean_loss,
                population_standard_deviation=standard_deviation,
            )
        )
    return tuple(summaries)


__all__ = [
    "ActivationSummary",
    "ExperimentResult",
    "ProgressUpdate",
    "RunResult",
    "RunStatus",
    "run_experiment",
    "summarize_experiment",
]
