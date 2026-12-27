"""Main Streamlit application entrypoint for RepoMind (7-view interface)."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import RepoMindClient
from frontend.theme import apply_theme
from frontend.views import (
    analysis,
    api_docs,
    architecture,
    assistant,
    dashboard,
    explorer,
    export,
)

st.set_page_config(
    page_title="RepoMind — Codebase Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()

NAV_ITEMS = [
    "Dashboard",
    "Repository Explorer",
    "Codebase Analysis",
    "Architecture Visualisation",
    "API Documentation",
    "AI Repository Assistant",
    "Documentation Export",
]


@st.cache_resource
def _get_client() -> RepoMindClient:
    return RepoMindClient()


def main() -> None:
    client = _get_client()

    with st.sidebar:
        st.title("🧠 RepoMind")
        st.caption("Zero-budget AI codebase intelligence")
        page = st.radio("Navigation", NAV_ITEMS, index=0)

        st.divider()
        selected_repo_id: str | None = st.session_state.get("selected_repo_id")
        try:
            repos = client.list_repos()
        except Exception as exc:
            st.error(f"Backend unreachable: {exc}")
            repos = []

        if repos:
            options = {f"{r['owner']}/{r['name']}": r["repo_id"] for r in repos}
            labels = list(options.keys())
            default_idx = 0
            if selected_repo_id:
                for i, label in enumerate(labels):
                    if options[label] == selected_repo_id:
                        default_idx = i
                        break
            chosen_label = st.selectbox("Active Repository", labels, index=default_idx)
            selected_repo_id = options[chosen_label]
            st.session_state["selected_repo_id"] = selected_repo_id
        else:
            st.caption("No repositories indexed yet.")

        st.divider()
        try:
            health = client.health()
            st.caption(
                f"Mode: `{client.mode}` | LLM: `{health['llm_provider']}` "
                f"| v{health['version']}"
            )
        except Exception:
            st.caption(f"Mode: `{client.mode}` | Status: offline")

    if page == "Dashboard":
        new_id = dashboard.render(client, selected_repo_id)
        if new_id:
            st.session_state["selected_repo_id"] = new_id
    elif page == "Repository Explorer":
        explorer.render(client, selected_repo_id)
    elif page == "Codebase Analysis":
        analysis.render(client, selected_repo_id)
    elif page == "Architecture Visualisation":
        architecture.render(client, selected_repo_id)
    elif page == "API Documentation":
        api_docs.render(client, selected_repo_id)
    elif page == "AI Repository Assistant":
        assistant.render(client, selected_repo_id)
    elif page == "Documentation Export":
        export.render(client, selected_repo_id)


if __name__ == "__main__":
    main()
