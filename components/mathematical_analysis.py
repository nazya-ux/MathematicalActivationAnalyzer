"""Computed symmetry, derivative, growth, and finite-value analysis."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st
import torch
from torch import Tensor, nn

from components.activation_explorer import ACTIVATIONS


def _compute_activation_derivatives(
    activation: nn.Module,
    inputs: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return activation values and first two autograd derivatives."""
    x = inputs.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        output = activation(x)
        first_derivative = torch.autograd.grad(
            output.sum(),
            x,
            create_graph=True,
        )[0]
        second_derivative = (
            torch.autograd.grad(first_derivative.sum(), x)[0]
            if first_derivative.requires_grad
            else torch.zeros_like(first_derivative)
        )
    return output.detach(), first_derivative.detach(), second_derivative.detach()


def _section_heading(number: str, title: str, note: str) -> None:
    st.markdown(
        f'<div class="section-heading"><span class="section-number">{number}</span>'
        f'<span class="section-title">{title}</span>'
        f'<span class="math-note">{note}</span></div>',
        unsafe_allow_html=True,
    )


def _chart(
    data: pd.DataFrame,
    value_column: str,
    value_title: str,
    selected: list[str],
) -> alt.Chart:
    return (
        alt.Chart(data)
        .mark_line(strokeWidth=2.8)
        .encode(
            x=alt.X(
                "x:Q",
                title="Input x",
                axis=alt.Axis(
                    grid=True,
                    gridColor="#343833",
                    gridOpacity=0.14,
                    labelColor="#343833",
                    titleColor="#171817",
                    domainColor="#343833",
                ),
            ),
            y=alt.Y(
                f"{value_column}:Q",
                title=value_title,
                axis=alt.Axis(
                    grid=True,
                    gridColor="#343833",
                    gridOpacity=0.14,
                    labelColor="#343833",
                    titleColor="#171817",
                    domainColor="#343833",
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
                alt.Tooltip(f"{value_column}:Q", title=value_title, format=".5f"),
            ],
        )
        .properties(height=340, background="#fffdf7")
        .configure_view(stroke="#343833")
        .interactive()
    )


def render_mathematical_analysis() -> None:
    """Render analysis using the same PyTorch activation modules as the Explorer."""
    st.markdown(
        """
        <div class="research-page-heading research-page-heading--yellow">
          <div class="research-page-heading-copy">
            <span class="research-page-kicker">03 / Function properties</span>
            <h1>Mathematical Analysis</h1>
            <p>Inspect symmetry, growth, and derivatives of the implemented
            activations. First and second derivatives and finite-value checks are
            evaluated from the existing PyTorch modules.</p>
          </div>
          <span class="research-page-motif" aria-hidden="true">∂f / ∂x</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    controls = st.columns([1.6, 1, 1, 1])
    selected = controls[0].multiselect(
        "Functions to analyze",
        options=list(ACTIVATIONS),
        default=list(ACTIVATIONS),
    )
    terms = controls[1].slider(
        "Zeta series terms (N)",
        min_value=1,
        max_value=500,
        value=50,
        step=1,
    )
    alpha = controls[2].slider(
        "Normalization α",
        min_value=0.05,
        max_value=5.0,
        value=1.0,
        step=0.05,
        help="Used by Normalized-Zeta; the existing module requires α > 0.",
    )
    input_range = controls[3].slider(
        "Input range",
        min_value=1.0,
        max_value=20.0,
        value=5.0,
        step=0.5,
    )
    if not selected:
        st.info("Select at least one activation to inspect its properties.")
        return

    x = torch.linspace(
        -input_range,
        input_range,
        401,
        dtype=torch.float32,
    )
    output_records: list[dict[str, float | str]] = []
    derivative_records: list[dict[str, float | str]] = []
    second_derivative_records: list[dict[str, float | str]] = []
    diagnostics = []
    for name in selected:
        details = ACTIVATIONS[name]
        activation = details["factory"](terms, alpha)
        output_values, derivative_values, second_derivative_values = (
            _compute_activation_derivatives(activation, x)
        )
        finite_output = torch.isfinite(output_values)
        finite_derivative = torch.isfinite(derivative_values)
        finite_second_derivative = torch.isfinite(second_derivative_values)

        output_records.extend(
            {
                "x": float(input_value),
                "output": float(output_value),
                "activation": name,
            }
            for input_value, output_value, is_finite in zip(
                x.detach().tolist(),
                output_values.tolist(),
                finite_output.tolist(),
            )
            if is_finite
        )
        derivative_records.extend(
            {
                "x": float(input_value),
                "derivative": float(derivative_value),
                "activation": name,
            }
            for input_value, derivative_value, is_finite in zip(
                x.detach().tolist(),
                derivative_values.tolist(),
                finite_derivative.tolist(),
            )
            if is_finite
        )
        second_derivative_records.extend(
            {
                "x": float(input_value),
                "second_derivative": float(second_derivative_value),
                "activation": name,
            }
            for input_value, second_derivative_value, is_finite in zip(
                x.tolist(),
                second_derivative_values.tolist(),
                finite_second_derivative.tolist(),
            )
            if is_finite
        )

        finite_outputs = output_values[finite_output]
        finite_derivatives = derivative_values[finite_derivative]
        finite_second_derivatives = second_derivative_values[finite_second_derivative]
        diagnostics.append(
            {
                "Activation": name,
                "Finite outputs": f"{int(finite_output.sum())} / {x.numel()}",
                "Output range": (
                    f"{float(finite_outputs.min()):.5g} to "
                    f"{float(finite_outputs.max()):.5g}"
                    if finite_outputs.numel()
                    else "No finite values"
                ),
                "Finite derivatives": f"{int(finite_derivative.sum())} / {x.numel()}",
                "Maximum |derivative|": (
                    f"{float(finite_derivatives.abs().max()):.5g}"
                    if finite_derivatives.numel()
                    else "No finite values"
                ),
                "Finite second derivatives": (
                    f"{int(finite_second_derivative.sum())} / {x.numel()}"
                ),
                "Maximum |second derivative|": (
                    f"{float(finite_second_derivatives.abs().max()):.5g}"
                    if finite_second_derivatives.numel()
                    else "No finite values"
                ),
            }
        )

    st.caption(
        "The three Zeta-labelled functions are finite-series constructions "
        "(N terms), not direct evaluations of raw Riemann ζ(s)."
    )
    _section_heading("01", "Symmetry", "classification from implemented functions")
    columns = st.columns(3)
    for index, name in enumerate(selected):
        details = ACTIVATIONS[name]
        with columns[index % len(columns)]:
            with st.container(border=True):
                st.markdown(
                    f'<div class="analysis-property-heading" '
                    f'style="--activation-color:{details["color"]}">'
                    f'<span class="card-index">{name}</span>'
                    f'<span class="property-value">{details["symmetry"]}</span></div>',
                    unsafe_allow_html=True,
                )
                st.latex(details["formula"])
                st.caption(details["description"])

    _section_heading("02", "First derivative", "PyTorch autograd · d f / d x")
    st.markdown(
        '<div class="equation-panel"><span class="equation-label">Differentiation method</span>'
        '<span class="equation-copy">g(x) = d f(x) / d x, evaluated from each existing '
        'activation module with automatic differentiation.</span></div>',
        unsafe_allow_html=True,
    )
    derivative_chart = _chart(
        pd.DataFrame(derivative_records),
        "derivative",
        "Derivative f′(x)",
        selected,
    )
    st.altair_chart(derivative_chart, width="stretch")

    _section_heading("03", "Second derivative", "PyTorch autograd · d² f / d x²")
    st.markdown(
        '<div class="equation-panel"><span class="equation-label">Curvature</span>'
        '<span class="equation-copy">h(x) = d² f(x) / d x², evaluated by differentiating '
        'the first autograd derivative.</span></div>',
        unsafe_allow_html=True,
    )
    second_derivative_chart = _chart(
        pd.DataFrame(second_derivative_records),
        "second_derivative",
        "Second derivative f″(x)",
        selected,
    )
    st.altair_chart(second_derivative_chart, width="stretch")
    st.caption(
        "ReLU is not differentiable at x = 0. PyTorch reports its convention at "
        "that point; the plotted second derivative is mathematically meaningful "
        "only away from the kink."
    )

    _section_heading("04", "Growth", "function values over the selected domain")
    growth_columns = st.columns(3)
    for index, name in enumerate(selected):
        details = ACTIVATIONS[name]
        with growth_columns[index % len(growth_columns)]:
            st.markdown(
                f"""
                <div class="growth-note" style="--activation-color:{details['color']}">
                  <span class="card-index">{name}</span>
                  <strong>{details['growth']}</strong>
                </div>
                """,
                unsafe_allow_html=True,
            )
    output_chart = _chart(pd.DataFrame(output_records), "output", "Activation f(x)", selected)
    st.altair_chart(output_chart, width="stretch")

    _section_heading("05", "Numerical behaviour", "finite-value diagnostics")
    st.markdown(
        f'<div class="equation-panel"><span class="equation-label">Evaluation conditions</span>'
        f'<span class="equation-copy">N = {terms} · α = {alpha:.2f} · '
        f'x ∈ [{-input_range:.1f}, {input_range:.1f}] · 401 evenly spaced float32 inputs</span></div>',
        unsafe_allow_html=True,
    )
    st.dataframe(pd.DataFrame(diagnostics), width="stretch", hide_index=True)
    st.caption(
        "Finite counts, output ranges, and derivative magnitudes above are computed "
        "for the current controls; they are not historical training results."
    )


__all__ = ["render_mathematical_analysis"]
