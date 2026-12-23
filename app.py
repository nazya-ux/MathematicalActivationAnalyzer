"""Streamlit entry point for Mathematical Activation Analyzer."""

import matplotlib.pyplot as plt
import streamlit as st
import torch

from components.activation_explorer import ACTIVATIONS, render_activation_explorer
from components.experiment_lab import render_experiment_lab
from components.mathematical_analysis import render_mathematical_analysis
from components.results import render_historical_finding_cards, render_results_page
from components.styles import apply_app_styles

st.set_page_config(
    page_title="Mathematical Activation Analyzer",
    page_icon="∑",
    layout="wide",
    initial_sidebar_state="collapsed",
)
apply_app_styles()

TOPICS = [
    {
        "page": "Dashboard",
        "slug": "dashboard",
        "number": "01",
        "motif": "✳",
        "subtitle": "Begin with the research question.",
        "color": "coral",
    },
    {
        "page": "Activation Explorer",
        "slug": "activation-explorer",
        "number": "02",
        "motif": "∿",
        "subtitle": "Trace six functions across the real line.",
        "color": "lavender",
    },
    {
        "page": "Mathematical Analysis",
        "slug": "mathematical-analysis",
        "number": "03",
        "motif": "∂f / ∂x",
        "subtitle": "Study symmetry, derivatives and growth.",
        "color": "yellow",
    },
    {
        "page": "Experiment Lab",
        "slug": "experiment-lab",
        "number": "04",
        "motif": "⚗",
        "subtitle": "Design controlled learning experiments.",
        "color": "teal",
    },
    {
        "page": "Results",
        "slug": "results",
        "number": "05",
        "motif": "μ ± σ",
        "subtitle": "Compare outcomes and observations.",
        "color": "blue",
    },
]
TOPICS_BY_SLUG = {topic["slug"]: topic for topic in TOPICS}


def render_topic_card(
    topic: dict[str, str],
    active: bool = False,
    modifier: str = "",
) -> str:
    """Return a full-card link for one research destination."""
    active_class = " is-active" if active else ""
    modifier_class = f" {modifier}" if modifier else ""
    current_page = ' aria-current="page"' if active else ""
    current_label = '<span class="topic-card-current">Current section</span>' if active else ""
    return f"""
        <a class="topic-card topic-card--{topic['color']}{modifier_class}{active_class}"
           href="?page={topic['slug']}" target="_self"{current_page}>
          <span class="topic-card-top">
            <span class="topic-card-number">{topic['number']}</span>
            <span class="topic-card-motif" aria-hidden="true">{topic['motif']}</span>
          </span>
          <span class="topic-card-title">{topic['page']}</span>
          <span class="topic-card-bottom">
            <span class="topic-card-subtitle">{topic['subtitle']}</span>
            <span class="topic-card-arrow" aria-hidden="true">↗</span>
          </span>
          {current_label}
        </a>
    """


def render_dashboard_navigation() -> None:
    """Render the asymmetric destination grid on the dashboard."""
    st.markdown(
        '<div class="section-heading"><span class="section-number">00</span>'
        '<span class="section-title">Choose a research destination</span>'
        '<span class="math-note">five paths · one workspace</span></div>',
        unsafe_allow_html=True,
    )
    first_row = st.columns([1.15, 0.85], gap="medium")
    for column, topic in zip(first_row, TOPICS[:2]):
        with column:
            st.html(render_topic_card(topic, active=topic["slug"] == "dashboard"))
    second_row = st.columns(3, gap="medium")
    for column, topic in zip(second_row, TOPICS[2:]):
        with column:
            st.html(render_topic_card(topic))


def render_internal_navigation(active_slug: str) -> None:
    """Keep the research index and all internal destinations visible on each page."""
    dashboard = TOPICS_BY_SLUG["dashboard"]
    st.markdown(
        '<div class="internal-nav-heading">'
        '<span class="eyebrow">Research index · navigate by topic</span>'
        '<span class="current-section-label">CURRENT / '
        f'{TOPICS_BY_SLUG[active_slug]["number"]}</span></div>',
        unsafe_allow_html=True,
    )
    back_column, current_column = st.columns([1, 1], gap="medium")
    with back_column:
        st.html(render_topic_card(dashboard, modifier="topic-card--back"))
    with current_column:
        active_topic = TOPICS_BY_SLUG[active_slug]
        st.markdown(
            f"""
            <div class="current-topic-panel">
              <span class="current-topic-kicker">You are exploring</span>
              <span class="current-topic-number">{active_topic['number']}</span>
              <span class="current-topic-title">{active_topic['page']}</span>
              <span class="current-topic-motif">{active_topic['motif']}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    topic_columns = st.columns(2, gap="medium")
    for index, topic in enumerate(TOPICS[1:]):
        with topic_columns[index % 2]:
            st.html(
                render_topic_card(
                    topic,
                    active=topic["slug"] == active_slug,
                    modifier="topic-card--compact",
                )
            )


def render_dashboard() -> None:
    hero_copy, hero_chart = st.columns([1.2, 0.8], gap="large")
    with hero_copy:
        st.markdown(
            """
            <section class="hero">
              <div class="hero-meta">Independent research · Neural computation</div>
              <h1>Mathematical<br>Activation<br>Analyzer</h1>
              <div class="hero-copy">
                Exploring the intersection of mathematical structures and neural
                network learning.
              </div>
              <div class="research-question">
                How do symmetry, growth and smoothness shape an activation's behaviour?
              </div>
            </section>
            """,
            unsafe_allow_html=True,
        )
    with hero_chart:
        st.markdown(
            """
            <div class="section-kicker">Curve atlas · six functions</div>
            <div class="muted-copy">One input domain. Six mathematical identities.</div>
            """,
            unsafe_allow_html=True,
        )
        figure, axis = plt.subplots(figsize=(6, 4.4), layout="constrained")
        figure.patch.set_facecolor("#fffdf7")
        axis.set_facecolor("#fffdf7")
        x = torch.linspace(-3, 3, 401, dtype=torch.float32)
        with torch.no_grad():
            for name, details in ACTIVATIONS.items():
                activation = details["factory"](50, 1.0)
                axis.plot(
                    x.numpy(),
                    activation(x).numpy(),
                    label=name,
                    color=details["color"],
                    linewidth=2.7,
                )
        axis.axhline(0, color="#343833", linewidth=1)
        axis.axvline(0, color="#343833", linewidth=1)
        axis.grid(color="#343833", alpha=0.12, linewidth=0.8)
        axis.tick_params(colors="#343833", labelsize=8)
        for spine in axis.spines.values():
            spine.set_color("#343833")
        axis.set_xlabel("input x", color="#171817", fontsize=9)
        axis.set_ylabel("output f(x)", color="#171817", fontsize=9)
        axis.legend(
            facecolor="#fffdf7",
            edgecolor="#20231f",
            labelcolor="#171817",
            fontsize=7,
            ncol=2,
            framealpha=1,
        )
        st.pyplot(figure, width="stretch")
        plt.close(figure)
        st.caption("Finite-series Zeta curves shown at N = 50 and α = 1.")

    render_dashboard_navigation()

    st.markdown(
        '<div class="section-heading"><span class="section-number">01</span>'
        '<span class="section-title">The research pipeline</span>'
        '<span class="math-note">structure → behaviour → learning</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown("")
    pipeline = [
        ("01", "Mathematical structure", "Start from a function and its defining properties."),
        ("02", "Activation function", "Translate the construction into a differentiable map."),
        ("03", "Derivative behaviour", "Inspect slopes, curvature, and gradient flow."),
        ("04", "Growth & stability", "Study asymptotics and detect numerical failure."),
        ("05", "Network performance", "Compare measured outcomes under stated conditions."),
    ]
    for start, count in ((0, 3), (3, 2)):
        columns = st.columns(count)
        for column, (number, title, copy) in zip(columns, pipeline[start:start + count]):
            with column:
                st.markdown(
                    f"""
                    <div class="pipeline-card">
                      <span class="card-index">{number}</span>
                      <h3>{title}</h3>
                      <p>{copy}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown(
        '<div class="section-heading"><span class="section-number">02</span>'
        '<span class="section-title">Research premise</span>'
        '<span class="math-note">f : ℝ → ℝ</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        This project studies activation functions constructed from finite sums
        related to the Riemann zeta series and asks how their symmetry and growth
        relate to learning behaviour. The explorer evaluates the notebook-derived
        formulas directly in PyTorch; these are not direct evaluations of the raw
        Riemann zeta function. Historical notebook measurements remain distinct
        from application-generated experiments.
        """
    )

    st.markdown(
        '<div class="section-heading"><span class="section-number">03</span>'
        '<span class="section-title">Recorded observations</span>'
        '<span class="math-note">five seeds · historical</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<span class="historical-label">Historical notebook findings · not new runs</span>', unsafe_allow_html=True)
    st.markdown("")
    render_historical_finding_cards()
    st.caption(
        "Source: notebooks/zeta(2).ipynb, five-seed training comparisons. "
        "These values are historical results, not application-generated measurements."
    )

    st.markdown(
        '<div class="section-heading"><span class="section-number">04</span>'
        '<span class="section-title">Explore the workbench</span>'
        '<span class="math-note">interactive tools</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="metric-strip"><strong>Activation Explorer</strong> is available now. '
        'Mathematical Analysis and historical Results are also available. Experiment '
        'Lab has no connected training runner, so application-generated runs are not '
        'available.</div>',
        unsafe_allow_html=True,
    )


selected_slug = st.query_params.get("page", "dashboard")
if selected_slug not in TOPICS_BY_SLUG:
    selected_slug = "dashboard"
    st.query_params["page"] = selected_slug

selected_page = TOPICS_BY_SLUG[selected_slug]["page"]
if selected_page == "Dashboard":
    render_dashboard()
elif selected_page == "Activation Explorer":
    render_internal_navigation(selected_slug)
    render_activation_explorer()
elif selected_page == "Mathematical Analysis":
    render_internal_navigation(selected_slug)
    render_mathematical_analysis()
elif selected_page == "Experiment Lab":
    render_internal_navigation(selected_slug)
    render_experiment_lab()
else:
    render_internal_navigation(selected_slug)
    render_results_page()