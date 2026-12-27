"""View 6: AI Repository Assistant — semantic search & RAG Q&A with verified citations."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import RepoMindClient
from frontend.theme import render_page_header


def render(client: RepoMindClient, repo_id: str | None) -> None:
    render_page_header(
        "AI Repository Assistant",
        "Ask natural-language questions grounded in retrieved source code with verified citations.",
    )
    if not repo_id:
        st.info("Analyze or select a repository from the Dashboard first.")
        return

    tab_qa, tab_search = st.tabs(["Natural-Language Q&A", "Semantic Code Search"])

    with tab_qa:
        col1, col2 = st.columns([3, 1])
        provider = col2.selectbox("LLM Provider", ["ollama", "openrouter"], index=0)
        top_k = col2.slider("Context chunks", min_value=2, max_value=12, value=6)
        question = col1.text_area(
            "Ask about architecture, modules, endpoints, or execution flow",
            placeholder="Where are API endpoints defined and how is configuration loaded?",
            height=100,
        )
        if st.button("Ask RepoMind", type="primary") and question.strip():
            with st.spinner(f"Retrieving context and querying {provider}..."):
                try:
                    resp = client.ask(
                        repo_id,
                        question.strip(),
                        top_k=top_k,
                        provider=provider,
                    )
                    st.markdown("### Answer")
                    st.markdown(resp["answer"])
                    st.caption(
                        f"Provider: `{resp['provider']}` | Model: `{resp['model']}` "
                        f"| Latency: `{resp['latency_ms']} ms`"
                    )
                    if resp.get("citations"):
                        st.markdown("### Source Citations")
                        st.dataframe(resp["citations"], use_container_width=True, hide_index=True)
                except Exception as exc:
                    st.error(f"Q&A request failed: {exc}")

    with tab_search:
        s_query = st.text_input("Semantic search query", placeholder="authentication middleware")
        s_k = st.slider("Results", min_value=1, max_value=15, value=5, key="search_k")
        if st.button("Search Code") and s_query.strip():
            try:
                res = client.search(repo_id, s_query.strip(), top_k=s_k)
                if not res["results"]:
                    st.info("No matching chunks found (check if FAISS index was built).")
                for item in res["results"]:
                    label = (
                        f"{item['file_path']}:{item['start_line']}-{item['end_line']} "
                        f"(score: {item['score']})"
                    )
                    with st.expander(label):
                        st.code(item["snippet"], language=item["language"].lower())
            except Exception as exc:
                st.error(f"Search failed: {exc}")
