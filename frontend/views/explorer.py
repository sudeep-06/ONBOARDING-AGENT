"""View 2: Repository Explorer — browse files, roles, languages, and extracted symbols."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import RepoMindClient
from frontend.theme import render_page_header


def render(client: RepoMindClient, repo_id: str | None) -> None:
    render_page_header(
        "Repository Explorer",
        "Inspect indexed files, detected languages, architectural roles, and symbols.",
    )
    if not repo_id:
        st.info("Analyze or select a repository from the Dashboard first.")
        return

    files = client.get_files(repo_id)
    if not files:
        st.info("No files recorded for this repository.")
        return

    languages = sorted({f["language"] for f in files})
    roles = sorted({f["role"] for f in files})
    c1, c2, c3 = st.columns(3)
    sel_lang = c1.multiselect("Filter by language", languages)
    sel_role = c2.multiselect("Filter by role", roles)
    query = c3.text_input("Filter path contains")

    filtered = [
        f
        for f in files
        if (not sel_lang or f["language"] in sel_lang)
        and (not sel_role or f["role"] in sel_role)
        and (not query or query.lower() in f["path"].lower())
    ]

    st.caption(f"Showing {len(filtered)} of {len(files)} files")
    st.dataframe(
        [
            {
                "Path": f["path"],
                "Language": f["language"],
                "Role": f["role"],
                "Lines": f["line_count"],
                "Entry Point": "Yes" if f["is_entry_point"] else "",
            }
            for f in filtered
        ],
        use_container_width=True,
        hide_index=True,
    )

    if filtered:
        chosen = st.selectbox("Inspect symbols in file", [f["path"] for f in filtered])
        symbols = client.get_symbols(repo_id, file_path=chosen)
        if symbols:
            st.dataframe(
                [
                    {
                        "Name": s["name"],
                        "Kind": s["kind"],
                        "Lines": f"{s['start_line']}-{s['end_line']}",
                        "Signature": s.get("signature") or "",
                    }
                    for s in symbols
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption("No extracted symbols for this file.")
