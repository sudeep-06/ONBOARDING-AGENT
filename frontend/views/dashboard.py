"""View 1: Dashboard — ingest repositories and monitor high-level metrics."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import RepoMindClient
from frontend.theme import render_page_header


def render(client: RepoMindClient, selected_repo_id: str | None) -> str | None:
    render_page_header(
        "RepoMind Dashboard",
        "Ingest a public GitHub repository and inspect codebase intelligence at a glance.",
    )

    with st.form("ingest_form", clear_on_submit=False):
        col1, col2 = st.columns([4, 1])
        repo_url = col1.text_input(
            "Public GitHub Repository URL",
            placeholder="https://github.com/fastapi/fastapi",
        )
        build_emb = col2.checkbox("Build FAISS index", value=True)
        submitted = st.form_submit_button("Analyze Repository", type="primary")

    if submitted and repo_url:
        with st.spinner("Validating, cloning safely, analyzing code, and indexing..."):
            try:
                res = client.ingest_repo(repo_url.strip(), build_embeddings=build_emb)
                st.success(f"{res['message']} (ID: `{res['repo_id']}`)")
                selected_repo_id = res["repo_id"]
            except Exception as exc:
                st.error(f"Ingestion failed: {exc}")

    repos = client.list_repos()
    st.subheader("Indexed Repositories")
    if not repos:
        st.info("No repositories analyzed yet. Paste a public GitHub URL above to begin.")
        return selected_repo_id

    st.dataframe(
        [
            {
                "Repo": f"{r['owner']}/{r['name']}",
                "Status": r["status"],
                "Language": r.get("primary_language") or "Unknown",
                "Files": r.get("total_files", 0),
                "Lines": r.get("total_lines", 0),
                "Chunks": r.get("indexed_chunks", 0),
                "Time (ms)": r.get("processing_time_ms", 0),
            }
            for r in repos
        ],
        use_container_width=True,
        hide_index=True,
    )

    active_id = selected_repo_id or repos[0]["repo_id"]
    try:
        summary = client.get_summary(active_id)
        st.subheader(f"Snapshot: {summary['repo']['owner']}/{summary['repo']['name']}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Files Analyzed", summary["repo"]["total_files"])
        m2.metric("API Endpoints", summary["endpoint_count"])
        m3.metric("Frameworks", len(summary["frameworks"]))
        m4.metric("Secret Alerts", summary["secret_finding_count"])
        if summary["frameworks"]:
            st.caption("Detected frameworks: " + ", ".join(summary["frameworks"]))
    except Exception as exc:
        st.warning(f"Could not load repository snapshot: {exc}")
    return active_id
