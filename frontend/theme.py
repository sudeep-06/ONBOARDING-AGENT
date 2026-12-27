"""Consistent developer-focused visual theme and typography helpers for Streamlit."""

from __future__ import annotations

import streamlit as st

_THEME_CSS = """
<style>
  .block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1280px;
  }
  .repomind-header {
    padding: 0.75rem 1rem;
    border-radius: 0.65rem;
    border: 1px solid rgba(148, 163, 184, 0.25);
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(30, 41, 59, 0.85));
    margin-bottom: 1.25rem;
  }
  .repomind-header h1 {
    font-size: 1.65rem;
    margin: 0;
    color: #f8fafc;
    letter-spacing: -0.02em;
  }
  .repomind-header p {
    margin: 0.25rem 0 0 0;
    color: #cbd5e1;
    font-size: 0.92rem;
  }
  .metric-card {
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 0.5rem;
    padding: 0.75rem 0.9rem;
    background: rgba(15, 23, 42, 0.04);
  }
</style>
"""


def apply_theme() -> None:
    """Inject consistent typography and spacing styles into the Streamlit app."""
    st.markdown(_THEME_CSS, unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent header banner across all 7 views."""
    st.markdown(
        f'<div class="repomind-header"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )
