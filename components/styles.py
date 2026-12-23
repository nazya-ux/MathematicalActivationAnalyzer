"""Shared theme and styling for the Streamlit application."""

import streamlit as st


def apply_app_styles() -> None:
    """Apply the research workbench's editorial, graph-paper visual system."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Space+Grotesk:wght@400;500;600;700&display=swap');

        :root {
            --paper: #f5f2e9;
            --surface: #fffdf7;
            --ink: #171817;
            --muted: #565b56;
            --line: #20231f;
            --coral: #ef6a55;
            --lavender: #9c83d6;
            --teal: #168f83;
            --yellow: #efc84a;
            --purple: #7650ae;
            --blue: #426fd1;
        }
        html, body, [class*="css"] {
            font-family: 'Space Grotesk', sans-serif;
            color: var(--ink);
        }
        .stApp {
            background-color: var(--paper);
            background-image:
                linear-gradient(rgba(31, 39, 34, .035) 1px, transparent 1px),
                linear-gradient(90deg, rgba(31, 39, 34, .035) 1px, transparent 1px);
            background-size: 24px 24px;
            color: var(--ink);
        }
        [data-testid="stHeader"] { background: rgba(245, 242, 233, .92); }
        [data-testid="stSidebar"] {
            background: #20231f;
            border-right: 2px solid var(--ink);
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
            color: #eeece3;
        }
        [data-testid="stSidebar"] h2 { color: #fffdf7; }
        [data-testid="stSidebar"] .eyebrow { color: var(--yellow); }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
            color: var(--yellow);
            font-weight: 700;
        }
        .block-container {
            max-width: 1440px;
            padding-top: 2.2rem;
            padding-bottom: 4rem;
        }
        h1, h2, h3 {
            color: var(--ink);
            letter-spacing: -.055em;
        }
        h1 { font-weight: 700 !important; }
        .eyebrow, .section-kicker, .card-index, .historical-label, .hero-meta,
        .math-note, .axis-note {
            font: 500 .68rem 'DM Mono', monospace;
            letter-spacing: .12em;
            text-transform: uppercase;
        }
        .eyebrow { color: var(--teal); margin-bottom: .65rem; }
        .hero {
            background: var(--coral);
            border: 2px solid var(--ink);
            box-shadow: 8px 8px 0 var(--ink);
            padding: clamp(1.5rem, 4vw, 3.2rem);
            margin: .2rem .5rem 1.4rem 0;
            position: relative;
            overflow: hidden;
        }
        .hero:after {
            content: "ζ(s)  →  φ(x)";
            position: absolute;
            right: 1.4rem;
            bottom: 1rem;
            color: rgba(23, 24, 23, .42);
            font: 500 .76rem 'DM Mono', monospace;
            letter-spacing: .08em;
        }
        .hero h1 {
            color: var(--ink);
            font-size: clamp(2.5rem, 7vw, 6.1rem);
            line-height: .88;
            letter-spacing: -.075em;
            margin: .9rem 0 1.2rem;
            text-transform: uppercase;
        }
        .hero-copy {
            color: #242724;
            font-size: clamp(1rem, 1.6vw, 1.22rem);
            line-height: 1.55;
            max-width: 660px;
        }
        .hero-meta { color: #30342f; }
        .research-question {
            max-width: 670px;
            margin-top: 1.4rem;
            padding: .8rem 1rem;
            border: 2px solid var(--ink);
            background: var(--yellow);
            box-shadow: 4px 4px 0 var(--ink);
            color: var(--ink);
            font-size: 1rem;
            font-weight: 600;
        }
        .section-heading {
            display: flex;
            align-items: baseline;
            gap: .8rem;
            margin: 2.4rem 0 1rem;
            border-bottom: 2px solid var(--ink);
            padding-bottom: .55rem;
        }
        .section-number {
            color: var(--coral);
            font: 700 1.15rem 'DM Mono', monospace;
        }
        .section-title {
            color: var(--ink);
            font-size: 1.08rem;
            font-weight: 700;
            letter-spacing: -.02em;
            text-transform: uppercase;
        }
        .math-note { color: var(--muted); margin-left: auto; }
        .section-kicker { color: var(--muted); }
        .topic-card {
            min-height: 238px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            position: relative;
            isolation: isolate;
            overflow: hidden;
            padding: 1.25rem 1.4rem;
            border: 3px solid var(--ink);
            box-shadow: 7px 7px 0 var(--ink);
            color: var(--ink) !important;
            text-decoration: none !important;
            transition: transform .16s ease, box-shadow .16s ease, filter .16s ease;
        }
        .topic-card:before {
            content: "";
            position: absolute;
            z-index: -1;
            width: 150px;
            height: 150px;
            right: -48px;
            bottom: -82px;
            border: 2px solid rgba(23, 24, 23, .25);
            transform: rotate(45deg);
            transition: transform .2s ease;
        }
        .topic-card:hover {
            color: var(--ink) !important;
            filter: saturate(1.08);
            transform: translate(-4px, -4px);
            box-shadow: 11px 11px 0 var(--ink);
        }
        .topic-card:hover:before { transform: rotate(60deg) scale(1.12); }
        .topic-card:focus-visible {
            outline: 4px solid var(--ink);
            outline-offset: 4px;
        }
        .topic-card--coral { background: var(--coral); }
        .topic-card--lavender { background: var(--lavender); }
        .topic-card--yellow { background: var(--yellow); }
        .topic-card--teal { background: var(--teal); }
        .topic-card--blue { background: #a9c8f2; }
        .topic-card.is-active {
            border-width: 4px;
            box-shadow: 9px 9px 0 var(--ink);
        }
        .topic-card-top, .topic-card-bottom {
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            gap: .75rem;
        }
        .topic-card-number {
            font: 700 clamp(1.45rem, 2.8vw, 2.6rem) 'DM Mono', monospace;
            line-height: 1;
        }
        .topic-card-motif {
            max-width: 48%;
            font: 600 clamp(1.15rem, 2.1vw, 1.9rem) 'DM Mono', monospace;
            line-height: 1.05;
            text-align: right;
        }
        .topic-card-title {
            display: block;
            max-width: 92%;
            margin: auto 0 .85rem;
            font-size: clamp(1.45rem, 2.5vw, 2.65rem);
            font-weight: 700;
            letter-spacing: -.065em;
            line-height: .96;
            text-transform: uppercase;
        }
        .topic-card-bottom { align-items: flex-end; }
        .topic-card-subtitle {
            max-width: 80%;
            font-size: .92rem;
            font-weight: 500;
            line-height: 1.35;
        }
        .topic-card-arrow {
            font: 700 1.6rem 'DM Mono', monospace;
            line-height: 1;
            transition: transform .16s ease;
        }
        .topic-card:hover .topic-card-arrow { transform: translate(3px, -3px); }
        .topic-card-current {
            position: absolute;
            top: 1.15rem;
            left: 5.5rem;
            padding: .2rem .4rem;
            border: 1px solid var(--ink);
            background: var(--surface);
            font: 500 .58rem 'DM Mono', monospace;
            letter-spacing: .06em;
            text-transform: uppercase;
        }
        .topic-card.is-active .topic-card-arrow { visibility: hidden; }
        .internal-nav-heading {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            margin: .25rem 0 .7rem;
        }
        .internal-nav-heading .eyebrow { margin: 0; }
        .current-section-label, .current-topic-kicker {
            color: var(--muted);
            font: 500 .65rem 'DM Mono', monospace;
            letter-spacing: .1em;
            text-transform: uppercase;
        }
        .topic-card--back { min-height: 190px; }
        .topic-card--back .topic-card-title { font-size: clamp(1.7rem, 3vw, 3rem); }
        .current-topic-panel {
            min-height: 190px;
            display: grid;
            grid-template-columns: auto 1fr;
            align-content: center;
            align-items: baseline;
            gap: .2rem .8rem;
            position: relative;
            overflow: hidden;
            padding: 1.25rem 1.4rem;
            border: 3px solid var(--ink);
            background: var(--yellow);
            box-shadow: 7px 7px 0 var(--ink);
        }
        .current-topic-kicker { grid-column: 1 / -1; color: var(--ink); }
        .current-topic-number {
            grid-row: 2 / span 2;
            font: 700 clamp(2.4rem, 5vw, 4.2rem) 'DM Mono', monospace;
            line-height: .9;
        }
        .current-topic-title {
            font-size: clamp(1.3rem, 2.6vw, 2.3rem);
            font-weight: 700;
            letter-spacing: -.06em;
            line-height: .95;
            text-transform: uppercase;
        }
        .current-topic-motif {
            color: rgba(23, 24, 23, .7);
            font: 500 .85rem 'DM Mono', monospace;
        }
        .internal-topic-grid { margin-top: 1rem; }
        .topic-card--compact { min-height: 154px; padding: 1rem 1.2rem; }
        .topic-card--compact .topic-card-number { font-size: 1.45rem; }
        .topic-card--compact .topic-card-motif { font-size: 1.25rem; }
        .topic-card--compact .topic-card-title {
            max-width: 90%;
            margin-bottom: .45rem;
            font-size: clamp(1.35rem, 2.3vw, 2rem);
        }
        .topic-card--compact .topic-card-subtitle { font-size: .82rem; }
        .research-page-heading {
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
            gap: 1.5rem;
            position: relative;
            overflow: hidden;
            margin: .25rem .4rem 1.8rem 0;
            padding: clamp(1.2rem, 3vw, 2.4rem);
            border: 2px solid var(--ink);
            border-left: 12px solid var(--coral);
            background: var(--surface);
            box-shadow: 7px 7px 0 var(--ink);
        }
        .research-page-heading--lavender { border-left-color: var(--lavender); }
        .research-page-heading--yellow { border-left-color: var(--yellow); }
        .research-page-heading--teal { border-left-color: var(--teal); }
        .research-page-heading--blue { border-left-color: var(--blue); }
        .research-page-heading-copy { max-width: 900px; }
        .research-page-kicker {
            color: var(--muted);
            font: 500 .68rem 'DM Mono', monospace;
            letter-spacing: .13em;
            text-transform: uppercase;
        }
        .research-page-heading h1 {
            margin: .45rem 0 .6rem;
            color: var(--ink);
            font-size: clamp(2.2rem, 5vw, 4.7rem);
            letter-spacing: -.075em;
            line-height: .96;
            text-transform: uppercase;
        }
        .research-page-heading p {
            max-width: 760px;
            margin: 0;
            color: var(--muted);
            font-size: 1rem;
            line-height: 1.55;
        }
        .research-page-motif {
            flex: 0 0 auto;
            align-self: center;
            color: var(--coral);
            font: 700 clamp(2.2rem, 6vw, 5rem) 'DM Mono', monospace;
            letter-spacing: -.08em;
            line-height: 1;
            transform: rotate(-5deg);
        }
        .research-page-heading--lavender .research-page-motif { color: var(--lavender); }
        .research-page-heading--yellow .research-page-motif { color: #b48b00; }
        .research-page-heading--teal .research-page-motif { color: var(--teal); }
        .research-page-heading--blue .research-page-motif { color: var(--blue); }
        .st-key-activation_selector_relu {
            --activation-color: #ef6a55; --activation-tint: #f5b0a3;
        }
        .st-key-activation_selector_tanh {
            --activation-color: #9c83d6; --activation-tint: #d3c7ef;
        }
        .st-key-activation_selector_gelu {
            --activation-color: #168f83; --activation-tint: #9fd5cc;
        }
        .st-key-activation_selector_original-zeta {
            --activation-color: #c79a00; --activation-tint: #f3df9e;
        }
        .st-key-activation_selector_even-zeta {
            --activation-color: #7650ae; --activation-tint: #c8b7e5;
        }
        .st-key-activation_selector_normalized-zeta {
            --activation-color: #426fd1; --activation-tint: #aec8f0;
        }
        [class*="st-key-activation_selector_"] {
            min-height: 104px;
            padding: .8rem .9rem .5rem;
            border: 2px solid var(--ink);
            border-left: 9px solid var(--activation-color);
            background: var(--activation-tint);
            box-shadow: 3px 3px 0 var(--ink);
            transition: transform .14s ease, box-shadow .14s ease;
        }
        [class*="st-key-activation_selector_"]:has(input:checked) {
            transform: translate(-2px, -2px);
            box-shadow: 5px 5px 0 var(--ink);
        }
        [class*="st-key-activation_selector_"] [data-testid="stCheckbox"] label {
            color: var(--ink);
            font-size: 1rem;
            font-weight: 700;
        }
        [class*="st-key-activation_selector_"] input[type="checkbox"] {
            accent-color: var(--activation-color);
        }
        .activation-option-details {
            display: flex;
            align-items: center;
            gap: .45rem;
            padding-left: 1.7rem;
            color: #30342f;
            font-size: .75rem;
        }
        .activation-swatch {
            width: 1.2rem;
            height: 3px;
            background: var(--activation-color);
        }
        .activation-option-arrow { margin-left: auto; font-family: 'DM Mono', monospace; }
        .activation-definition-heading {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: .7rem;
            padding-bottom: .55rem;
            border-bottom: 4px solid var(--activation-color);
            color: var(--ink);
            font-weight: 600;
        }
        .definition-explanation {
            color: var(--muted);
            font-size: .92rem;
            line-height: 1.6;
        }
        .definition-growth {
            display: grid;
            gap: .25rem;
            margin-top: .8rem;
            padding: .75rem;
            border: 1px solid var(--ink);
            background: var(--paper);
            color: var(--ink);
        }
        .definition-growth span, .equation-label {
            font: 500 .62rem 'DM Mono', monospace;
            letter-spacing: .1em;
            text-transform: uppercase;
        }
        .definition-growth strong { font-weight: 600; }
        .analysis-property-heading {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: .6rem;
            padding: .45rem 0;
            border-bottom: 4px solid var(--activation-color);
        }
        .property-value {
            font-size: .82rem;
            font-weight: 700;
            text-align: right;
        }
        .equation-panel {
            display: grid;
            gap: .35rem;
            margin: .7rem 0 1rem;
            padding: .9rem 1.1rem;
            border: 2px solid var(--ink);
            background: var(--yellow);
            box-shadow: 4px 4px 0 var(--ink);
        }
        .equation-copy { font-size: 1rem; font-weight: 600; }
        .growth-note {
            min-height: 92px;
            display: grid;
            align-content: start;
            gap: .4rem;
            margin-bottom: .75rem;
            padding: .8rem 1rem;
            border: 2px solid var(--ink);
            border-left: 8px solid var(--activation-color);
            background: var(--surface);
            box-shadow: 3px 3px 0 var(--ink);
        }
        .growth-note strong { color: var(--ink); font-size: .9rem; line-height: 1.4; }
        .experiment-status-panel {
            display: flex;
            align-items: center;
            gap: 1.25rem;
            margin-bottom: .75rem;
            padding: 1.3rem;
            border: 2px solid var(--ink);
            border-left: 12px solid var(--teal);
            background: var(--surface);
            box-shadow: 5px 5px 0 var(--ink);
        }
        .experiment-status-mark {
            width: 3rem;
            height: 3rem;
            display: grid;
            flex: 0 0 auto;
            place-items: center;
            border: 2px solid var(--ink);
            background: var(--yellow);
            font: 700 1.6rem 'DM Mono', monospace;
        }
        .experiment-status-panel h2 {
            margin: .3rem 0;
            font-size: clamp(1.3rem, 2.5vw, 2rem);
            text-transform: uppercase;
        }
        .experiment-status-panel p { margin: 0; color: var(--muted); line-height: 1.5; }
        .st-key-run_experiment [data-testid="stButton"] > button,
        [data-testid="stButton"] button:disabled {
            min-height: 3.6rem;
            border: 3px solid var(--ink) !important;
            background: var(--teal) !important;
            box-shadow: 5px 5px 0 var(--ink);
            color: var(--ink) !important;
            font-size: 1.05rem;
            font-weight: 700;
            letter-spacing: .04em;
            text-transform: uppercase;
        }
        [data-testid="stButton"] button:disabled {
            opacity: .82 !important;
        }
        .experiment-state-card {
            min-height: 172px;
            display: grid;
            align-content: start;
            gap: .45rem;
            padding: 1rem;
            border: 2px solid var(--ink);
            background: var(--surface);
            box-shadow: 4px 4px 0 var(--ink);
            transition: transform .16s ease, box-shadow .16s ease;
        }
        .experiment-state-card:hover {
            transform: translate(-2px, -2px);
            box-shadow: 6px 6px 0 var(--ink);
        }
        .experiment-state-number {
            color: var(--teal);
            font: 700 1.3rem 'DM Mono', monospace;
        }
        .experiment-state-title {
            font-size: 1.1rem;
            font-weight: 700;
            text-transform: uppercase;
        }
        .experiment-state-card p { margin: 0; color: var(--muted); line-height: 1.45; }
        .experiment-state-tag {
            align-self: end;
            justify-self: start;
            margin-top: .25rem;
            padding: .2rem .4rem;
            border: 1px solid var(--ink);
            background: var(--yellow);
            font: 500 .58rem 'DM Mono', monospace;
            letter-spacing: .08em;
        }
        .empty-state-panel {
            padding: 1.2rem;
            border: 2px dashed var(--ink);
            background: var(--surface);
        }
        .empty-state-panel h3 { margin: .4rem 0; font-size: 1.25rem; }
        .empty-state-panel p { margin: 0; color: var(--muted); line-height: 1.5; }
        .empty-state-index {
            color: var(--muted);
            font: 500 .63rem 'DM Mono', monospace;
            letter-spacing: .1em;
        }
        .historical-link {
            display: inline-flex;
            gap: .5rem;
            margin-top: 1.2rem;
            padding: .75rem 1rem;
            border: 2px solid var(--ink);
            background: var(--yellow);
            box-shadow: 4px 4px 0 var(--ink);
            color: var(--ink) !important;
            font-weight: 700;
            text-decoration: none !important;
            transition: transform .14s ease, box-shadow .14s ease;
        }
        .historical-link:hover {
            color: var(--ink) !important;
            transform: translate(-2px, -2px);
            box-shadow: 6px 6px 0 var(--ink);
        }
        .info-card, .pipeline-card, .finding-card {
            height: 100%;
            border: 2px solid var(--ink);
            background: var(--surface);
            box-shadow: 4px 4px 0 var(--ink);
            padding: 1.05rem 1.15rem;
            transition: transform .16s ease, box-shadow .16s ease;
        }
        .pipeline-card:hover, .finding-card:hover, .info-card:hover {
            transform: translate(-2px, -2px);
            box-shadow: 6px 6px 0 var(--ink);
        }
        .pipeline-card h3, .finding-card h3, .info-card h3 {
            color: var(--ink);
            font-size: 1.02rem;
            margin: .55rem 0 .4rem;
        }
        .pipeline-card p, .finding-card p, .info-card p {
            color: var(--muted);
            font-size: .9rem;
            line-height: 1.6;
            margin-bottom: .2rem;
        }
        .finding-card.result-card { border-left: 9px solid var(--blue); }
        .finding-card.result-card--even-zeta { border-left-color: var(--purple); }
        .finding-card.result-card--gelu { border-left-color: var(--teal); }
        .finding-card.result-card h3 {
            overflow-wrap: anywhere;
            font-size: clamp(1.05rem, 1.7vw, 1.45rem);
        }
        .card-index { color: var(--teal); }
        .metric-strip {
            padding: 1rem 1.15rem;
            border: 2px solid var(--ink);
            background: var(--yellow);
            box-shadow: 4px 4px 0 var(--ink);
            color: var(--ink);
            font-size: .9rem;
        }
        .metric-strip strong { color: var(--ink); }
        .historical-label {
            display: inline-block;
            border: 2px solid var(--ink);
            background: var(--teal);
            color: white;
            padding: .28rem .6rem;
        }
        .formula {
            padding: .9rem 1rem;
            border: 2px solid var(--ink);
            background: var(--yellow);
            box-shadow: 3px 3px 0 var(--ink);
            margin: .65rem 0 1rem;
        }
        .formula p { margin: 0; color: var(--ink); }
        .muted-copy { color: var(--muted); line-height: 1.7; }
        div[data-testid="stMetric"] {
            background: var(--surface);
            border: 2px solid var(--ink);
            box-shadow: 3px 3px 0 var(--ink);
            padding: .85rem 1rem;
        }
        div[data-testid="stMetricLabel"], div[data-testid="stMetricValue"] { color: var(--ink); }
        .stButton > button {
            border: 2px solid var(--ink);
            border-radius: 0;
            background: var(--yellow);
            box-shadow: 3px 3px 0 var(--ink);
            color: var(--ink);
            font-weight: 700;
            transition: transform .14s ease, box-shadow .14s ease;
        }
        .stButton > button:hover {
            border-color: var(--ink);
            background: #f4d66c;
            color: var(--ink);
            transform: translate(2px, 2px);
            box-shadow: 1px 1px 0 var(--ink);
        }
        [data-testid="stPlotlyChart"], [data-testid="stPyplot"],
        [data-testid="stVegaLiteChart"] {
            border: 2px solid var(--ink);
            box-shadow: 4px 4px 0 var(--ink);
            overflow: hidden;
            background: var(--surface);
        }
        [data-testid="stDataFrame"] {
            border: 2px solid var(--ink);
            box-shadow: 4px 4px 0 var(--ink);
            background: var(--surface);
        }
        [data-testid="stRadio"] label, [data-testid="stMultiSelect"] label,
        [data-testid="stSlider"] label, [data-testid="stSelectSlider"] label {
            color: var(--ink);
            font-weight: 600;
        }
        [data-testid="stMultiSelect"] [data-baseweb="tag"] {
            border: 1px solid var(--ink);
            background: var(--surface);
            color: var(--ink);
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            border-color: var(--ink) !important;
            border-radius: 0 !important;
        }
        @media (prefers-reduced-motion: reduce) {
            *, *:before, *:after { transition-duration: .01ms !important; }
        }
        @media (max-width: 760px) {
            .block-container { padding: 1.2rem 1rem 3rem; }
            .hero { box-shadow: 5px 5px 0 var(--ink); }
            .hero:after { display: none; }
            .math-note { display: none; }
            .topic-card { min-height: 205px; padding: 1rem; }
            .topic-card-title { font-size: clamp(1.5rem, 7vw, 2.3rem); }
            .topic-card-current { left: 4.3rem; }
            .topic-card--back, .current-topic-panel { min-height: 160px; }
            .topic-card--compact { min-height: 138px; }
            .current-topic-title { font-size: clamp(1.2rem, 5vw, 1.8rem); }
            .research-page-heading { align-items: flex-start; }
            .research-page-motif { font-size: clamp(1.6rem, 8vw, 3rem); }
            .experiment-status-panel { align-items: flex-start; padding: 1rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
