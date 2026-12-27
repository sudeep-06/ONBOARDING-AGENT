"""View 3: Codebase Analysis — languages, frameworks, dependencies, and security alerts."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import RepoMindClient
from frontend.theme import render_page_header


def render(client: RepoMindClient, repo_id: str | None) -> None:
    render_page_header(
        "Codebase Analysis",
        "Language distribution, frameworks, dependencies, symbol breakdown, and secret scan.",
    )
    if not repo_id:
        st.info("Analyze or select a repository from the Dashboard first.")
        return

    summary = client.get_summary(repo_id)
    secrets = client.get_secrets(repo_id)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Language Breakdown")
        if summary["languages"]:
            st.bar_chart(summary["languages"])
        else:
            st.caption("No recognized languages detected.")
    with c2:
        st.subheader("File Responsibility Roles")
        if summary["role_counts"]:
            st.bar_chart(summary["role_counts"])
        else:
            st.caption("No roles classified.")

    st.subheader("Symbol Distribution")
    if summary["symbol_counts"]:
        st.json(summary["symbol_counts"])

    st.subheader("Detected Frameworks & Dependencies")
    st.write("**Frameworks:** " + (", ".join(summary["frameworks"]) or "None detected"))
    if summary["dependencies"]:
        st.code(", ".join(summary["dependencies"]), language="text")

    st.subheader(f"Redacted Secret Scan Findings ({len(secrets)})")
    if secrets:
        st.dataframe(secrets, use_container_width=True, hide_index=True)
    else:
        st.success("No potential credential patterns detected in scanned source files.")
