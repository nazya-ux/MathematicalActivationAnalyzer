"""SQLite persistence for application-generated experiment records."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from experiments.config import ExperimentConfig
from experiments.runner import ExperimentResult, RunResult

DEFAULT_DATABASE_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "experiments.sqlite3"
)


def _connect(database_path: str | Path) -> sqlite3.Connection:
    connection = sqlite3.connect(database_path, timeout=30)
    connection.row_factory = sqlite3.Row
    return connection


def _initialize(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS experiments (
            experiment_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            config_json TEXT NOT NULL,
            runs_json TEXT NOT NULL
        )
        """
    )


def save_experiment(
    result: ExperimentResult,
    database_path: str | Path = DEFAULT_DATABASE_PATH,
) -> None:
    """Persist configuration and every individual run in one transaction."""
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    config_json = json.dumps(asdict(result.config), allow_nan=False)
    runs_json = json.dumps(
        [asdict(run) for run in result.runs],
        allow_nan=False,
    )

    with closing(_connect(path)) as connection, connection:
        _initialize(connection)
        connection.execute(
            """
            INSERT INTO experiments (experiment_id, created_at, config_json, runs_json)
            VALUES (?, ?, ?, ?)
            """,
            (result.experiment_id, result.created_at, config_json, runs_json),
        )


def _deserialize(row: sqlite3.Row) -> ExperimentResult:
    config_data = json.loads(row["config_json"])
    config_data["activations"] = tuple(config_data["activations"])
    config_data["seeds"] = tuple(config_data["seeds"])
    config = ExperimentConfig(**config_data)
    runs = tuple(
        RunResult(
            activation=run["activation"],
            seed=run["seed"],
            status=run["status"],
            losses=tuple(run["losses"]),
            final_loss=run["final_loss"],
            duration_seconds=run["duration_seconds"],
            failure_reason=run["failure_reason"],
        )
        for run in json.loads(row["runs_json"])
    )
    return ExperimentResult(
        config=config,
        runs=runs,
        experiment_id=row["experiment_id"],
        created_at=row["created_at"],
    )


def get_experiment(
    experiment_id: str,
    database_path: str | Path = DEFAULT_DATABASE_PATH,
) -> ExperimentResult | None:
    """Retrieve one stored experiment, or None when its ID is absent."""
    path = Path(database_path)
    if not path.is_file():
        return None
    with closing(_connect(path)) as connection:
        row = connection.execute(
            "SELECT * FROM experiments WHERE experiment_id = ?",
            (experiment_id,),
        ).fetchone()
    return _deserialize(row) if row is not None else None


def list_experiments(
    database_path: str | Path = DEFAULT_DATABASE_PATH,
    limit: int = 100,
) -> list[ExperimentResult]:
    """Return stored experiments newest first."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    path = Path(database_path)
    if not path.is_file():
        return []
    with closing(_connect(path)) as connection:
        rows = connection.execute(
            """
            SELECT * FROM experiments
            ORDER BY created_at DESC, experiment_id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [_deserialize(row) for row in rows]


__all__ = [
    "DEFAULT_DATABASE_PATH",
    "get_experiment",
    "list_experiments",
    "save_experiment",
]
