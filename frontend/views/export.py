"""View 7: Documentation Export — preview and export all 6 Markdown docs as ZIP."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import RepoMindClient
from frontend.theme import render_page_header


def render(client: RepoMindClient, repo_id: str | None) -> None:
    render_page_header(
        "Documentation Export",
        "Preview and download automated Markdown documentation and a full ZIP bundle.",
    )
    if not repo_id:
        st.info("Analyze or select a repository from the Dashboard first.")
        return

    docs = client.get_docs(repo_id)
    if not docs:
        st.info("No documentation generated yet.")
        return

    col1, _ = st.columns([2, 3])
    with col1:
        zip_bytes = client.export_docs_zip(repo_id)
        st.download_button(
            label="Download All Docs (.zip)",
            data=zip_bytes,
            file_name=f"repomind-docs-{repo_id}.zip",
            mime="application/zip",
            type="primary",
        )

    tabs = st.tabs([d["title"] for d in docs])
    for tab, doc in zip(tabs, docs, strict=True):
        with tab:
            st.download_button(
                label=f"Download {doc['doc_type']}.md",
                data=doc["content_markdown"],
                file_name=f"{doc['doc_type']}.md",
                mime="text/markdown",
                key=f"dl_{doc['doc_type']}",
            )
            st.markdown(doc["content_markdown"])
