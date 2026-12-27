"""View 4: Architecture Visualisation — interactive Pyvis dependency graph & hubs."""

from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as components

from frontend.api_client import RepoMindClient
from frontend.theme import render_page_header


def render(client: RepoMindClient, repo_id: str | None) -> None:
    render_page_header(
        "Architecture Visualisation",
        "Interactive module dependency graph powered by NetworkX and Pyvis.",
    )
    if not repo_id:
        st.info("Analyze or select a repository from the Dashboard first.")
        return

    graph = client.get_graph(repo_id, include_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Modules", len(graph["nodes"]))
    c2.metric("Dependency Edges", len(graph["edges"]))
    c3.metric("Entry Points", len(graph["entry_points"]))

    if graph.get("html_graph"):
        components.html(graph["html_graph"], height=640, scrolling=True)
    else:
        st.info("No dependency graph HTML available for this repository.")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Central Modules")
        for mod in graph["central_modules"]:
            st.markdown(f"- `{mod}`")
    with col_b:
        st.subheader("Entry Points")
        for ep in graph["entry_points"]:
            st.markdown(f"- `{ep}`")
