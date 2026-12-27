"""View 5: API Documentation — extracted HTTP endpoints across supported frameworks."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import RepoMindClient
from frontend.theme import render_page_header


def render(client: RepoMindClient, repo_id: str | None) -> None:
    render_page_header(
        "API Documentation",
        "Automatically extracted HTTP endpoints from FastAPI, Flask, Django, Express, and Next.js.",
    )
    if not repo_id:
        st.info("Analyze or select a repository from the Dashboard first.")
        return

    endpoints = client.get_endpoints(repo_id)
    if not endpoints:
        st.info("No HTTP API endpoints were statically detected in this repository.")
        return

    methods = sorted({e["method"] for e in endpoints})
    selected_methods = st.multiselect("Filter HTTP methods", methods, default=methods)
    rows = [e for e in endpoints if e["method"] in selected_methods]

    st.dataframe(
        [
            {
                "Method": e["method"],
                "Path": e["path"],
                "Framework": e["framework"],
                "Handler": e.get("handler_name") or "-",
                "Source": f"{e['file_path']}:{e['line_number']}",
            }
            for e in rows
        ],
        use_container_width=True,
        hide_index=True,
    )
