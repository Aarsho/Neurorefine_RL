"""Custom dark medical-AI styling for NeuroRefine AI."""

from __future__ import annotations

import streamlit as st

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --nr-bg: #070B14;
    --nr-surface: #0E1525;
    --nr-surface-2: #141E33;
    --nr-border: rgba(148, 163, 184, 0.16);
    --nr-text: #E2E8F0;
    --nr-muted: #94A3B8;
    --nr-cyan: #22D3EE;
    --nr-blue: #3B82F6;
    --nr-purple: #8B5CF6;
    --nr-green: #10B981;
    --nr-rose: #FB7185;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background: radial-gradient(circle at 15% 10%, rgba(59, 130, 246, 0.09), transparent 38%),
                radial-gradient(circle at 85% 15%, rgba(139, 92, 246, 0.08), transparent 36%),
                #070B14;
    color: var(--nr-text);
}

section[data-testid="stSidebar"] {
    background: #0A101E;
    border-right: 1px solid var(--nr-border);
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1400px;
}

/* Header Banner */
.nr-hero {
    background: linear-gradient(135deg, rgba(19, 28, 49, 0.95) 0%, rgba(15, 23, 42, 0.92) 100%);
    border: 1px solid rgba(59, 130, 246, 0.28);
    border-radius: 16px;
    padding: 1.4rem 1.75rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 10px 30px rgba(2, 6, 23, 0.45);
}

.nr-brand-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.75rem;
}

.nr-title {
    font-size: 1.85rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #F8FAFC 0%, #38BDF8 55%, #A78BFA 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}

.nr-tagline {
    color: #94A3B8;
    font-size: 0.96rem;
    margin-top: 0.25rem;
}

.nr-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.28rem 0.72rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    border: 1px solid rgba(34, 211, 238, 0.35);
    background: rgba(34, 211, 238, 0.09);
    color: #67E8F9;
}

/* Cards */
.nr-card {
    background: rgba(14, 21, 37, 0.92);
    border: 1px solid var(--nr-border);
    border-radius: 14px;
    padding: 1.05rem 1.2rem;
    margin-bottom: 0.9rem;
}

.nr-card h4, .nr-card h3 {
    margin-top: 0;
    color: #F1F5F9;
    font-weight: 600;
}

.nr-kpi {
    background: linear-gradient(180deg, rgba(20, 30, 51, 0.92), rgba(14, 21, 37, 0.95));
    border: 1px solid var(--nr-border);
    border-radius: 12px;
    padding: 0.85rem 1rem;
    height: 100%;
}

.nr-kpi-label {
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94A3B8;
    margin-bottom: 0.25rem;
}

.nr-kpi-value {
    font-size: 1.25rem;
    font-weight: 700;
    color: #F8FAFC;
    font-variant-numeric: tabular-nums;
}

.nr-kpi-sub {
    font-size: 0.78rem;
    color: #64748B;
    margin-top: 0.2rem;
}

/* Pipeline Diagram */
.nr-pipeline {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
    padding: 0.9rem 1rem;
    background: rgba(10, 16, 30, 0.85);
    border: 1px solid rgba(139, 92, 246, 0.25);
    border-radius: 14px;
    margin: 0.8rem 0 1.2rem 0;
}

.nr-pipe-node {
    flex: 1 1 130px;
    background: rgba(20, 30, 51, 0.95);
    border: 1px solid rgba(59, 130, 246, 0.25);
    border-radius: 10px;
    padding: 0.65rem 0.75rem;
    text-align: center;
}

.nr-pipe-node-title {
    font-size: 0.84rem;
    font-weight: 600;
    color: #E2E8F0;
}

.nr-pipe-node-sub {
    font-size: 0.72rem;
    color: #38BDF8;
    margin-top: 0.18rem;
}

.nr-pipe-arrow {
    color: #8B5CF6;
    font-weight: 700;
    font-size: 1.1rem;
}

/* Badges */
.nr-badge {
    display: inline-block;
    padding: 0.18rem 0.55rem;
    border-radius: 6px;
    font-size: 0.74rem;
    font-weight: 600;
    font-family: 'JetBrains Mono', monospace;
}

.nr-disclaimer {
    background: rgba(245, 158, 11, 0.08);
    border: 1px solid rgba(245, 158, 11, 0.35);
    color: #FDE68A;
    border-radius: 10px;
    padding: 0.75rem 1rem;
    font-size: 0.86rem;
}

/* Primary Action Button Enhancement */
div.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #2563EB 0%, #7C3AED 100%);
    border: 1px solid rgba(147, 197, 253, 0.35);
    color: #FFFFFF;
    font-weight: 600;
    letter-spacing: 0.03em;
    border-radius: 10px;
    padding: 0.6rem 1.2rem;
    transition: transform 0.12s ease, box-shadow 0.15s ease;
}

div.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 8px 20px rgba(59, 130, 246, 0.35);
}

code {
    font-family: 'JetBrains Mono', monospace;
}
</style>
"""


def inject_custom_css() -> None:
    """Inject NeuroRefine AI custom CSS once per page render."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
