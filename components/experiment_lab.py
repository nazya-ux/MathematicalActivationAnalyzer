"""Reproducible experiment controls, execution, and run diagnostics."""

from __future__ import annotations

import math
import sqlite3

import altair as alt
import pandas as pd
import streamlit as st

from components.activation_explorer import ACTIVATIONS
from experiments.config import ExperimentConfig, parse_seeds
from experiments.runner import (
    ExperimentResult,
    ProgressUpdate,
    RunResult,
    run_experiment,
    summarize_experiment,
)
from experiments.storage import get_experiment, save_experiment


def _successful_runs(result: ExperimentResult, activation: str) -> list[RunResult]:
    return [
        run
        for run in result.runs
        if run.activation == activation
        and run.status == "success"
        and run.final_loss is not None
        and math.isfinite(run.final_loss)
    ]


def _summary_records(result: ExperimentResult) -> list[dict[str, object]]:
    return [
        {
            "Activation": summary.activation,
            "Successful runs": (
                f"{summary.successful_runs} / {len(result.config.seeds)}"
            ),
            "Mean final MSE": (
                f"{summary.mean_final_loss:.8g}"
                if summary.mean_final_loss is not None
                else "No successful runs"
            ),
            "Population SD": (
                f"{summary.population_standard_deviation:.8g}"
                if summary.population_standard_deviation is not None
                else "No successful runs"
            ),
            "Failed runs": summary.failed_runs,
        }
        for summary in summarize_experiment(result)
    ]


def _render_run_results(result: ExperimentResult) -> None:
    summary = _summary_records(result)
    st.dataframe(pd.DataFrame(summary), width="stretch", hide_index=True)
    st.caption(
        "Mean final MSE and population standard deviation use successful runs only. "
        "Failed runs remain listed separately and are excluded from summaries."
    )

    individual_runs = pd.DataFrame(
        [
            {
                "Activation": run.activation,
                "Seed": run.seed,
                "Status": run.status.title(),
                "Final MSE": (
                    f"{run.final_loss:.8g}" if run.final_loss is not None else "Unavailable"
                ),
                "Duration (seconds)": f"{run.duration_seconds:.4f}",
                "Failure reason": run.failure_reason or "",
            }
            for run in result.runs
        ]
    )
    st.dataframe(individual_runs, width="stretch", hide_index=True)

    loss_curve_records = []
    comparison_records = []
    for activation in result.config.activations:
        successful = _successful_runs(result, activation)
        if not successful:
            continue
        for epoch in range(result.config.epochs):
            epoch_losses = [run.losses[epoch] for run in successful]
            loss_curve_records.append(
                {
                    "Epoch": epoch + 1,
                    "Mean training MSE": sum(epoch_losses) / len(epoch_losses),
                    "Activation": activation,
                }
            )

        summary = next(
            item
            for item in summarize_experiment(result)
            if item.activation == activation
        )
        mean_loss = summary.mean_final_loss
        standard_deviation = summary.population_standard_deviation
        if mean_loss is None or standard_deviation is None:
            continue
        comparison_records.append(
            {
                "Activation": activation,
                "Mean final MSE": mean_loss,
                "Lower SD": mean_loss - standard_deviation,
                "Upper SD": mean_loss + standard_deviation,
            }
        )

    if not loss_curve_records:
        st.info("No successful runs are available to plot.")
        return

    st.markdown("#### Training loss by epoch")
    loss_chart = (
        alt.Chart(pd.DataFrame(loss_curve_records))
        .mark_line()
        .encode(
            x=alt.X("Epoch:Q", title="Epoch"),
            y=alt.Y("Mean training MSE:Q", title="Mean training MSE"),
            color=alt.Color(
                "Activation:N",
                scale=alt.Scale(
                    domain=[row["Activation"] for row in comparison_records],
                    range=[
                        ACTIVATIONS[row["Activation"]]["color"]
                        for row in comparison_records
                    ],
                ),
                legend=alt.Legend(title="Activation"),
            ),
            tooltip=["Activation:N", "Epoch:Q", "Mean training MSE:Q"],
        )
        .properties(height=320)
    )
    st.altair_chart(loss_chart, width="stretch")

    st.markdown("#### Final activation comparison")
    comparison_data = pd.DataFrame(comparison_records)
    error_bars = alt.Chart(comparison_data).mark_rule(strokeWidth=2).encode(
        y=alt.Y("Activation:N", title=None, sort=list(result.config.activations)),
        x=alt.X("Lower SD:Q", title="Mean final MSE ± population SD"),
        x2="Upper SD:Q",
        color=alt.Color(
            "Activation:N",
            scale=alt.Scale(
                domain=[row["Activation"] for row in comparison_records],
                range=[
                    ACTIVATIONS[row["Activation"]]["color"]
                    for row in comparison_records
                ],
            ),
            legend=None,
        ),
    )
    means = alt.Chart(comparison_data).mark_point(filled=True, size=100).encode(
        y=alt.Y("Activation:N", sort=list(result.config.activations)),
        x=alt.X("Mean final MSE:Q"),
        color=alt.Color(
            "Activation:N",
            scale=alt.Scale(
                domain=[row["Activation"] for row in comparison_records],
                range=[
                    ACTIVATIONS[row["Activation"]]["color"]
                    for row in comparison_records
                ],
            ),
            legend=None,
        ),
        tooltip=[
            "Activation:N",
            alt.Tooltip("Mean final MSE:Q", format=".8g"),
            alt.Tooltip("Lower SD:Q", title="Mean − SD", format=".8g"),
            alt.Tooltip("Upper SD:Q", title="Mean + SD", format=".8g"),
        ],
    )
    st.altair_chart((error_bars + means).properties(height=260), width="stretch")


def _load_latest_result() -> ExperimentResult | None:
    result = st.session_state.get("latest_experiment")
    if isinstance(result, ExperimentResult):
        return result
    experiment_id = st.session_state.get("latest_experiment_id")
    if isinstance(experiment_id, str):
        return get_experiment(experiment_id)
    return None


def render_experiment_lab() -> None:
    """Render a configurable, reproducible training experiment."""
    st.markdown(
        """
        <div class="research-page-heading research-page-heading--teal">
          <div class="research-page-heading-copy">
            <span class="research-page-kicker">04 / Experimental methods</span>
            <h1>Experiment Lab</h1>
            <p>Run controlled PyTorch comparisons with a shared dataset, model
            architecture, optimizer, loss function, and training settings.</p>
          </div>
          <span class="research-page-motif" aria-hidden="true">⚗</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-heading"><span class="section-number">01</span>'
        '<span class="section-title">Experiment configuration</span>'
        '<span class="math-note">matched conditions across activations</span></div>',
        unsafe_allow_html=True,
    )
    selected_activations = st.multiselect(
        "Activations",
        options=list(ACTIVATIONS),
        default=list(ACTIVATIONS),
        key="experiment_activations",
    )
    target = st.selectbox(
        "Target function",
        options=ExperimentConfig.SUPPORTED_TARGETS,
        key="experiment_target",
    )

    columns = st.columns(3)
    learning_rate = columns[0].number_input(
        "Learning rate",
        min_value=0.000001,
        max_value=1.0,
        value=0.01,
        step=0.001,
        format="%.6f",
    )
    epochs = columns[1].number_input(
        "Epochs",
        min_value=1,
        max_value=10000,
        value=1000,
        step=100,
    )
    hidden_size = columns[2].number_input(
        "Hidden-layer size",
        min_value=1,
        max_value=512,
        value=16,
        step=1,
    )

    parameter_columns = st.columns(3)
    seed_text = parameter_columns[0].text_input(
        "Random seeds",
        value="1, 10, 42, 100, 2026",
        help="Enter up to 100 unique nonnegative integer seeds separated by commas.",
    )
    zeta_terms = parameter_columns[1].slider(
        "Zeta series terms (N)",
        min_value=1,
        max_value=500,
        value=50,
    )
    alpha = parameter_columns[2].slider(
        "Normalized-Zeta α",
        min_value=0.05,
        max_value=5.0,
        value=1.0,
        step=0.05,
    )

    config = None
    try:
        config = ExperimentConfig(
            learning_rate=learning_rate,
            epochs=epochs,
            hidden_size=hidden_size,
            seeds=parse_seeds(seed_text),
            activations=tuple(selected_activations),
            target=target,
            zeta_terms=zeta_terms,
            alpha=alpha,
        )
    except ValueError as error:
        st.error(f"Invalid experiment configuration: {error}")

    st.caption(
        "Fixed dataset: 200 evenly spaced inputs on [−2, 2]. Model: "
        "1 → hidden layer → 1. Training uses full-batch MSE and Adam. "
        "The same settings and seed-specific initialization are reused for every activation."
    )
    st.caption(
        "Zeta activations use the shared finite-series implementations. "
        "Series terms and α affect only the applicable Zeta activations."
    )

    run_clicked = st.button(
        "Run Experiment",
        type="primary",
        disabled=config is None,
        width="stretch",
        key="run_experiment",
    )
    if run_clicked and config is not None:
        progress = st.progress(0, text="Preparing runs…")
        status = st.empty()
        last_percentage = -1

        def update_progress(update: ProgressUpdate) -> None:
            nonlocal last_percentage
            completed_work = (
                update.completed_runs * update.total_epochs + update.epoch
            )
            total_work = update.total_runs * update.total_epochs
            fraction = completed_work / total_work
            percentage = int(fraction * 100)
            if percentage != last_percentage:
                progress.progress(
                    min(fraction, 1.0),
                    text=(
                        f"{update.activation} · seed {update.seed} · "
                        f"epoch {update.epoch}/{update.total_epochs}"
                    ),
                )
                last_percentage = percentage
                status.caption(f"Latest training MSE: {update.loss:.8g}")

        result = run_experiment(config, on_progress=update_progress)
        st.session_state["latest_experiment"] = result
        st.session_state["latest_experiment_id"] = result.experiment_id
        try:
            save_experiment(result)
            progress.progress(1.0, text="Experiment completed and saved.")
        except (OSError, sqlite3.Error) as error:
            progress.progress(1.0, text="Experiment completed; saving failed.")
            st.error(f"Runs completed, but results could not be saved: {error}")

        failed_runs = [run for run in result.runs if run.status == "failed"]
        successful_runs = [run for run in result.runs if run.status == "success"]
        if successful_runs:
            st.success(
                f"{len(successful_runs)} run(s) succeeded; "
                f"{len(failed_runs)} run(s) failed."
            )
        else:
            st.error("No runs succeeded; failure details are listed below.")
        for run in failed_runs:
            st.error(
                f"{run.activation}, seed {run.seed}: "
                f"{run.failure_reason or 'Run failed without a recorded reason.'}"
            )

    latest_result = _load_latest_result()
    if latest_result is not None:
        st.markdown(
            '<div class="section-heading"><span class="section-number">02</span>'
            '<span class="section-title">Run results</span>'
            '<span class="math-note">application-generated · stored per run</span></div>',
            unsafe_allow_html=True,
        )
        st.caption(
            f"Experiment {latest_result.experiment_id} · "
            f"{latest_result.created_at} · target {latest_result.config.target}"
        )
        st.json(
            {
                "learning_rate": latest_result.config.learning_rate,
                "epochs": latest_result.config.epochs,
                "hidden_size": latest_result.config.hidden_size,
                "seeds": latest_result.config.seeds,
                "activations": latest_result.config.activations,
                "target": latest_result.config.target,
                "zeta_terms": latest_result.config.zeta_terms,
                "alpha": latest_result.config.alpha,
            }
        )
        _render_run_results(latest_result)


__all__ = ["render_experiment_lab"]
