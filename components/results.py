"""Historical notebook measurements and their Results-page presentation."""

import altair as alt
import pandas as pd
import streamlit as st

from experiments.runner import ExperimentResult, RunResult, summarize_experiment
from experiments.storage import list_experiments

HISTORICAL_RESULTS = [
    {
        "activation": "Even-Zeta",
        "target": "x²",
        "recorded": "0.00010474 ± 0.00005579",
        "note": "Mean ± standard deviation across five recorded seeds.",
        "mean": 0.00010474,
        "std": 0.00005579,
    },
    {
        "activation": "GELU",
        "target": "x²",
        "recorded": "0.00038811 ± 0.00011265",
        "note": "The same five-seed historical comparison.",
        "mean": 0.00038811,
        "std": 0.00011265,
    },
    {
        "activation": "Even-Zeta",
        "target": "x³",
        "recorded": "NaN recorded",
        "note": "The notebook also logs a run detecting NaN loss at epoch 254.",
        "mean": None,
        "std": None,
    },
]

HISTORICAL_SOURCE = "notebooks/zeta(2).ipynb"
ACTIVATION_COLORS = {"Even-Zeta": "#7650ae", "GELU": "#168f83"}


def _application_summary_rows(
    experiments: list[ExperimentResult],
) -> list[dict[str, object]]:
    rows = []
    for experiment in experiments:
        summaries = {
            summary.activation: summary
            for summary in summarize_experiment(experiment)
        }
        for activation in experiment.config.activations:
            summary = summaries[activation]
            rows.append(
                {
                    "Experiment": experiment.experiment_id[:8],
                    "Created": experiment.created_at,
                    "Target": experiment.config.target,
                    "Activation": activation,
                    "Learning rate": experiment.config.learning_rate,
                    "Epochs": experiment.config.epochs,
                    "Hidden size": experiment.config.hidden_size,
                    "Seeds": ", ".join(map(str, experiment.config.seeds)),
                    "Zeta terms": experiment.config.zeta_terms,
                    "Normalized-Zeta α": experiment.config.alpha,
                    "Successful runs": (
                        f"{summary.successful_runs} / "
                        f"{len(experiment.config.seeds)}"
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
                }
            )
    return rows


def _application_run_rows(runs: tuple[RunResult, ...]) -> list[dict[str, object]]:
    return [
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
        for run in runs
    ]


def render_historical_finding_cards() -> None:
    """Render the same sourced notebook findings used on the Dashboard."""
    columns = st.columns(3)
    for column, result in zip(columns, HISTORICAL_RESULTS):
        with column:
            st.markdown(
                f"""
                <div class="finding-card result-card result-card--{result['activation'].lower()}">
                  <span class="section-kicker">{result['activation']} on {result['target']}</span>
                  <h3>{result['recorded']}</h3>
                  <p>{result['note']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_results_page() -> None:
    """Present notebook measurements separately from application-run experiments."""
    st.markdown(
        """
        <div class="research-page-heading research-page-heading--blue">
          <div class="research-page-heading-copy">
            <span class="research-page-kicker">05 / Notebook record</span>
            <h1>Results</h1>
            <p>Historical measurements are shown with their source and kept separate
            from experiments run by this application.</p>
          </div>
          <span class="research-page-motif" aria-hidden="true">μ ± σ</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-heading"><span class="section-number">01</span>'
        '<span class="section-title">Historical findings</span>'
        '<span class="math-note">source-labelled · not new runs</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="historical-label">Notebook measurements · five-seed comparison</div>',
        unsafe_allow_html=True,
    )
    render_historical_finding_cards()

    chart_results = [
        {
            **result,
            "lower": result["mean"] - result["std"],
            "upper": result["mean"] + result["std"],
        }
        for result in HISTORICAL_RESULTS
        if result["mean"] is not None and result["std"] is not None
    ]
    chart_data = pd.DataFrame(chart_results)
    bars = (
        alt.Chart(chart_data)
        .mark_bar(stroke="#171817", strokeWidth=1)
        .encode(
            x=alt.X(
                "mean:Q",
                title="Mean loss ± SD (n = 5)",
                scale=alt.Scale(zero=True),
                axis=alt.Axis(
                    format=".1e",
                    tickCount=6,
                    grid=True,
                    gridColor="#343833",
                    gridOpacity=0.14,
                    labelColor="#343833",
                    titleColor="#171817",
                    domainColor="#343833",
                ),
            ),
            y=alt.Y("activation:N", title=None, sort=["Even-Zeta", "GELU"]),
            color=alt.Color(
                "activation:N",
                title="Activation",
                scale=alt.Scale(
                    domain=list(ACTIVATION_COLORS),
                    range=list(ACTIVATION_COLORS.values()),
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("activation:N", title="Activation"),
                alt.Tooltip("target:N", title="Training target"),
                alt.Tooltip("mean:Q", title="Mean", format=".8f"),
                alt.Tooltip("std:Q", title="Standard deviation", format=".8f"),
            ],
        )
    )
    deviation = alt.Chart(chart_data).mark_rule(
        color="#171817",
        strokeWidth=2,
    ).encode(
        y=alt.Y("activation:N", sort=["Even-Zeta", "GELU"]),
        x=alt.X("lower:Q"),
        x2="upper:Q",
    )
    chart = (
        (bars + deviation)
        .properties(height=300, background="#fffdf7")
        .configure_view(stroke="#343833")
    )
    st.markdown(
        '<div class="section-heading"><span class="section-number">02</span>'
        '<span class="section-title">Reported mean comparison</span>'
        '<span class="math-note">standard deviations remain in the table</span></div>',
        unsafe_allow_html=True,
    )
    st.altair_chart(chart, width="stretch")
    st.caption(
        "Only the two finite x² mean values are plotted. The recorded NaN entry is "
        "preserved in the table and is not converted into a numeric value."
    )

    result_table = pd.DataFrame(
        [
            {
                "Activation": result["activation"],
                "Training target": result["target"],
                "Recorded measurement": result["recorded"],
                "Notebook note": result["note"],
            }
            for result in HISTORICAL_RESULTS
        ]
    )
    st.markdown(
        '<div class="section-heading"><span class="section-number">03</span>'
        '<span class="section-title">Measurement ledger</span>'
        '<span class="math-note">verbatim recorded values</span></div>',
        unsafe_allow_html=True,
    )
    st.dataframe(result_table, width="stretch", hide_index=True)
    st.caption(
        f"Source: {HISTORICAL_SOURCE}. These are historical notebook measurements, "
        "not application-generated results."
    )

    st.markdown(
        '<div class="section-heading"><span class="section-number">04</span>'
        '<span class="section-title">Application experiments</span>'
        '<span class="math-note">separate record</span></div>',
        unsafe_allow_html=True,
    )
    application_experiments = list_experiments()
    if not application_experiments:
        st.markdown(
            """
            <div class="empty-state-panel">
              <span class="empty-state-index">NO NEW RUNS</span>
              <h3>No application-generated experiment results</h3>
              <p>Run a configured experiment in the Experiment Lab to create a
              separate application result record. Historical notebook records above
              remain unchanged.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    st.dataframe(
        pd.DataFrame(_application_summary_rows(application_experiments)),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Application results are stored independently from notebook findings. "
        "Means and population standard deviations include successful finite runs only."
    )
    for experiment in application_experiments:
        with st.expander(
            f"{experiment.created_at} · {experiment.config.target} · "
            f"{experiment.experiment_id}"
        ):
            st.json(
                {
                    "learning_rate": experiment.config.learning_rate,
                    "epochs": experiment.config.epochs,
                    "hidden_size": experiment.config.hidden_size,
                    "seeds": experiment.config.seeds,
                    "activations": experiment.config.activations,
                    "target": experiment.config.target,
                    "zeta_terms": experiment.config.zeta_terms,
                    "alpha": experiment.config.alpha,
                }
            )
            st.dataframe(
                pd.DataFrame(_application_run_rows(experiment.runs)),
                width="stretch",
                hide_index=True,
            )


__all__ = [
    "HISTORICAL_RESULTS",
    "HISTORICAL_SOURCE",
    "render_historical_finding_cards",
    "render_results_page",
]
