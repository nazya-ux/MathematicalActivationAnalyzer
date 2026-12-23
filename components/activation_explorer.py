"""Activation Explorer controls, definitions, and plots."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st
import torch
from torch import nn

from activations import ACTIVATION_FACTORIES

ACTIVATIONS = {
    "ReLU": {
        "formula": r"f(x)=\max(0,x)",
        "description": "A piecewise-linear rectifier. It is neither even nor odd; its negative-side gradient is zero.",
        "factory": ACTIVATION_FACTORIES["ReLU"],
        "symmetry": "Neither even nor odd",
        "growth": "Zero for x < 0; linear for x > 0",
        "color": "#ef6a55",
    },
    "Tanh": {
        "formula": r"f(x)=\tanh(x)",
        "description": "A smooth, bounded, odd function with outputs between -1 and 1.",
        "factory": ACTIVATION_FACTORIES["Tanh"],
        "symmetry": "Odd",
        "growth": "Bounded; approaches ±1",
        "color": "#9c83d6",
    },
    "GELU": {
        "formula": r"f(x)=x\Phi(x)",
        "description": "The Gaussian Error Linear Unit, using PyTorch's exact GELU implementation.",
        "factory": ACTIVATION_FACTORIES["GELU"],
        "symmetry": "Neither even nor odd",
        "growth": "Approximately linear for large positive x; approaches 0 for large negative x",
        "color": "#168f83",
    },
    "Original Zeta": {
        "formula": r"f_N(x)=\frac{6}{\pi^2}x\sum_{n=1}^{N}n^{-(2+x^2)}",
        "description": "An odd, zeta-inspired activation using the finite-series approximation recorded in the research notebooks.",
        "factory": ACTIVATION_FACTORIES["Original Zeta"],
        "symmetry": "Odd",
        "growth": "Approximately linear for large |x|",
        "color": "#c79a00",
    },
    "Even-Zeta": {
        "formula": r"f_N(x)=\frac{6}{\pi^2}x^2\sum_{n=1}^{N}n^{-(2+x^2)}",
        "description": "An even, nonnegative zeta-inspired activation. Its observed and asymptotic growth is quadratic.",
        "factory": ACTIVATION_FACTORIES["Even-Zeta"],
        "symmetry": "Even",
        "growth": r"Quadratic; asymptotically \frac{6}{\pi^2}x^2",
        "color": "#7650ae",
    },
    "Normalized-Zeta": {
        "formula": r"f_{N,\alpha}(x)=\frac{\frac{6}{\pi^2}x^2\sum_{n=1}^{N}n^{-(2+x^2)}}{1+\alpha x^2}",
        "description": "Even-Zeta divided by a positive quadratic denominator. For positive alpha, its limiting output is 6/(alpha*pi^2).",
        "factory": ACTIVATION_FACTORIES["Normalized-Zeta"],
        "symmetry": "Even",
        "growth": r"Bounded for alpha > 0; limit \frac{6}{\alpha\pi^2}",
        "color": "#426fd1",
    },
}


def render_activation_explorer() -> None:
    """Render the interactive activation comparison page."""
    st.markdown(
        """
        <div class="research-page-heading research-page-heading--lavender">
          <div class="research-page-heading-copy">
            <span class="research-page-kicker">02 / Function workbench</span>
            <h1>Activation Explorer</h1>
            <p>Compare standard nonlinearities with finite-series Zeta functions,
            evaluated by the same PyTorch modules used throughout this application.</p>
          </div>
          <span class="research-page-motif" aria-hidden="true">φ(x)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "Original Zeta, Even-Zeta, and Normalized-Zeta use the notebook-derived "
        "finite sum with N terms; these are constructed activations, not direct "
        "evaluations of the raw Riemann zeta function ζ(s)."
    )

    st.markdown(
        '<div class="section-heading"><span class="section-number">01</span>'
        '<span class="section-title">Choose activations</span>'
        '<span class="math-note">colour = curve identity</span></div>',
        unsafe_allow_html=True,
    )
    default_selected = {"ReLU", "GELU", "Original Zeta", "Even-Zeta"}
    selector_columns = st.columns(3, gap="medium")
    selected = []
    for index, (name, details) in enumerate(ACTIVATIONS.items()):
        slug = name.lower().replace(" ", "-")
        with selector_columns[index % len(selector_columns)]:
            with st.container(key=f"activation_selector_{slug}"):
                is_selected = st.checkbox(
                    name,
                    value=name in default_selected,
                    key=f"activation_selected_{slug}",
                )
                st.markdown(
                    f'<div class="activation-option-details">'
                    f'<span class="activation-swatch" '
                    f'style="--activation-color:{details["color"]}"></span>'
                    f'<span>{details["symmetry"]}</span>'
                    f'<span class="activation-option-arrow">↗</span></div>',
                    unsafe_allow_html=True,
                )
        if is_selected:
            selected.append(name)

    st.markdown(
        '<div class="section-heading"><span class="section-number">02</span>'
        '<span class="section-title">Research parameters</span>'
        '<span class="math-note">series · domain · resolution</span></div>',
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        controls = st.columns(2)
        input_range = controls[0].slider(
            "Input range",
            min_value=1.0,
            max_value=20.0,
            value=5.0,
            step=0.5,
            help="The plot spans from the negative to positive value selected.",
        )
        points = controls[1].select_slider(
            "Plot resolution",
            options=[300, 600, 900, 1200],
            value=600,
        )

        zeta_col, alpha_col, _ = st.columns([1, 1, 1])
        terms = zeta_col.slider(
            "Zeta series terms (N)",
            min_value=1,
            max_value=500,
            value=50,
            step=1,
            help="Controls the finite sum used by all Zeta-based functions.",
        )
        alpha = alpha_col.slider(
            "Normalization α",
            min_value=0.05,
            max_value=5.0,
            value=1.0,
            step=0.05,
            help="Used only by Normalized-Zeta; alpha is kept positive.",
        )

    if not selected:
        st.info("Select at least one activation to display its curve.")
        return

    st.markdown(
        '<div class="section-heading"><span class="section-number">03</span>'
        '<span class="section-title">Activation curves</span>'
        '<span class="math-note">hover for point values · drag to inspect</span></div>',
        unsafe_allow_html=True,
    )
    x = torch.linspace(-input_range, input_range, points, dtype=torch.float32)
    plot_data = []
    with torch.no_grad():
        for name in selected:
            details = ACTIVATIONS[name]
            activation = details["factory"](terms, alpha)
            y = activation(x)
            plot_data.extend(
                {
                    "x": float(input_value),
                    "output": float(output_value),
                    "activation": name,
                }
                for input_value, output_value in zip(x.tolist(), y.tolist())
            )

    chart = (
        alt.Chart(pd.DataFrame(plot_data))
        .mark_line(strokeWidth=2.8)
        .encode(
            x=alt.X(
                "x:Q",
                title="Input x",
                axis=alt.Axis(
                    grid=True,
                    gridColor="#343833",
                    gridOpacity=0.14,
                    domainColor="#343833",
                    labelColor="#343833",
                    titleColor="#171817",
                    tickColor="#343833",
                ),
            ),
            y=alt.Y(
                "output:Q",
                title="Activation f(x)",
                axis=alt.Axis(
                    grid=True,
                    gridColor="#343833",
                    gridOpacity=0.14,
                    domainColor="#343833",
                    labelColor="#343833",
                    titleColor="#171817",
                    tickColor="#343833",
                ),
            ),
            color=alt.Color(
                "activation:N",
                title="Activation",
                scale=alt.Scale(
                    domain=selected,
                    range=[ACTIVATIONS[name]["color"] for name in selected],
                ),
                legend=alt.Legend(
                    orient="top",
                    direction="horizontal",
                    labelColor="#171817",
                    titleColor="#171817",
                ),
            ),
            tooltip=[
                alt.Tooltip("activation:N", title="Function"),
                alt.Tooltip("x:Q", title="Input x", format=".3f"),
                alt.Tooltip("output:Q", title="f(x)", format=".5f"),
            ],
        )
        .properties(height=440, background="#fffdf7")
        .configure_view(stroke="#343833")
        .interactive()
    )
    with alt.data_transformers.disable_max_rows():
        st.altair_chart(chart, width="stretch")

    st.markdown(
        '<div class="section-heading"><span class="section-number">04</span>'
        '<span class="section-title">Mathematical definitions</span>'
        '<span class="math-note">equation · interpretation</span></div>',
        unsafe_allow_html=True,
    )
    cards = st.columns(min(2, len(selected)))
    for index, name in enumerate(selected):
        details = ACTIVATIONS[name]
        with cards[index % len(cards)]:
            with st.container(key=f"activation_definition_{name.lower().replace(' ', '_')}"):
                st.markdown(
                    f'<div class="activation-definition-heading" '
                    f'style="--activation-color:{details["color"]}">'
                    f'<span class="card-index">{name}</span>'
                    f'<span>{details["symmetry"]}</span></div>',
                    unsafe_allow_html=True,
                )
                st.latex(details["formula"])
                st.markdown(
                    f'<div class="definition-explanation">{details["description"]}</div>'
                    f'<div class="definition-growth"><span>Growth</span>'
                    f'<strong>{details["growth"]}</strong></div>',
                    unsafe_allow_html=True,
                )

    st.caption(
        f"Zeta controls: N = {terms}; α = {alpha:.2f} (Normalized-Zeta only). "
        "Standard activations do not use these parameters."
    )


__all__ = ["ACTIVATIONS", "render_activation_explorer"]
