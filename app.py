"""
app.py
------
The CampusRules AI web interface (built with Streamlit).
Run it with:  python -m streamlit run app.py
"""

import streamlit as st

from src import config, rag_pipeline, vector_store

# Must be the first Streamlit command in the script
st.set_page_config(page_title="CampusRules AI", page_icon="📜", layout="centered")

# ---------------- Sidebar ----------------
with st.sidebar:
    st.title("📜 CampusRules AI")
    st.write("Ask questions about college rules and policies, answered from the official PDFs you upload.")

    # API status indicator
    if config.get_api_key():
        st.success("Gemini API key found")
    else:
        st.error("Gemini API key missing. Add it to your .env file.")

    st.divider()

    uploaded_files = st.file_uploader(
        "Upload rulebook PDFs", type="pdf", accept_multiple_files=True
    )

    if st.button("Process PDFs", type="primary"):
        if not uploaded_files:
            st.warning("Please upload at least one PDF first.")
        else:
            with st.spinner("Reading and indexing the documents..."):
                result = rag_pipeline.process_uploaded_files(uploaded_files)
            for item in result["processed"]:
                st.success(
                    f"{item['document_name']}: {item['pages']} pages, "
                    f"{item['chunks']} chunks"
                )
            for message in result["errors"]:
                st.error(message)

    st.divider()
    col1, col2 = st.columns(2)
    if col1.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()
    if col2.button("Clear database"):
        rag_pipeline.clear_database()
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("Settings")
    top_k = st.slider(
        "Chunks to retrieve (top_k)", min_value=1, max_value=10, value=config.TOP_K
    )
    temperature = st.slider(
        "Temperature", min_value=0.0, max_value=1.0,
        value=config.LLM_TEMPERATURE, step=0.1,
    )

    st.divider()
    st.subheader("Stored documents")
    documents = vector_store.list_documents()
    if documents:
        for name in documents:
            st.write(f"• {name}")
        st.caption(f"{vector_store.count_chunks()} chunks in the database")
    else:
        st.info("No documents yet.")

# ---------------- Main area ----------------
st.header("Ask the rulebook")
st.caption(
    "Answers come only from the documents in the sidebar, with the file name and page shown. "
    "Rules change, so confirm anything important with the official source."
)
# ---------------- Chat ----------------
# st.session_state remembers things between re-runs (the chat history lives here)
if "messages" not in st.session_state:
    st.session_state.messages = []


def render_message(message):
    """Draw one chat message (a question, or an answer with its sources)."""
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
            return

        if message.get("error"):
            st.error(message["error"])
            return

        st.markdown(message["content"])

        if not message["found"]:
            st.warning("No relevant information was found in the uploaded documents.")
            return

        st.markdown("**Sources:**")
        for source in message["sources"]:
            st.write(f"- {source['document_name']}, page {source['page_number']}")

        with st.expander("View retrieved context"):
            for chunk in message["retrieved_chunks"]:
                st.markdown(
                    f"**{chunk['document_name']}, page {chunk['page_number']}** "
                    f"(similarity {chunk['score']})"
                )
                st.text(chunk["text"])


# Show the earlier messages first
for message in st.session_state.messages:
    render_message(message)

# The question box
question = st.chat_input("Ask a question about the rules...")

if question:
    user_message = {"role": "user", "content": question}
    st.session_state.messages.append(user_message)
    render_message(user_message)

    with st.spinner("Searching the documents..."):
        result = rag_pipeline.ask(question, top_k=top_k, temperature=temperature)

    assistant_message = {
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
        "retrieved_chunks": result["retrieved_chunks"],
        "found": result["found"],
        "error": result["error"],
    }
    st.session_state.messages.append(assistant_message)
    render_message(assistant_message)

# ---------------- Download chat history ----------------
def chat_to_text(messages):
    """Turn the chat into plain text for the download file."""
    lines = ["CampusRules AI - chat history", ""]
    for m in messages:
        if m["role"] == "user":
            lines.append(f"Question: {m['content']}")
            continue
        if m.get("error"):
            lines.append(f"Error: {m['error']}")
        else:
            lines.append(f"Answer:\n{m['content']}")
            if m["sources"]:
                cited = "; ".join(
                    f"{s['document_name']}, page {s['page_number']}"
                    for s in m["sources"]
                )
                lines.append(f"Sources: {cited}")
        lines.extend(["", "-" * 40, ""])
    return "\n".join(lines)


if st.session_state.messages:
    with st.sidebar:
        st.divider()
        st.download_button(
            "Download chat history",
            data=chat_to_text(st.session_state.messages),
            file_name="campusrules_chat.txt",
            mime="text/plain",
        )