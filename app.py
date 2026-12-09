import streamlit as st
import tempfile
import os
import pandas as pd
import plotly.express as px
from src.ingest import load_and_split
from src.rag_chain import build_vectorstore, load_vectorstore, build_conversational_chain, generate_document_summary
from src.chat_storage import init_db, create_session, save_message, get_sessions, get_session_info, get_messages, delete_session
from src.chart_extraction import wants_chart, extract_chart_data

st.set_page_config(page_title="Document Q&A", page_icon="▪", layout="wide")
init_db()

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:wght@500;600&family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background-color: #FFFFFF; }

h1 {
    font-family: 'Source Serif 4', serif !important;
    font-weight: 600 !important;
    font-size: 1.6rem !important;
    color: #1C2333 !important;
}

[data-testid="stSidebar"] {
    background-color: #F4F3EF;
    border-right: 1px solid #E5E4DE;
    width: 260px !important;
}
[data-testid="stSidebar"] .stButton button {
    background-color: transparent;
    border: none;
    color: #3A3A34 !important;
    text-align: left;
    font-size: 0.88rem;
    padding: 0.4rem 0.6rem;
}
[data-testid="stSidebar"] .stButton button:hover { background-color: #E9E8E2; }
[data-testid="stSidebar"] .new-chat-btn button {
    border: 1px solid #D8D7D0 !important;
    border-radius: 8px;
    font-weight: 500;
    background-color: #FFFFFF !important;
}
[data-testid="stSidebar"] .stCaption { color: #8C8B84 !important; font-size: 0.72rem !important; }

.center-wrap { max-width: 640px; margin: 4rem auto 0 auto; text-align: center; }
.center-wrap h2 {
    font-family: 'Source Serif 4', serif;
    font-weight: 600;
    font-size: 1.6rem;
    color: #1C2333;
    margin-bottom: 0.3rem;
}
.center-wrap p { color: #6B6B66; font-size: 0.95rem; margin-bottom: 1.75rem; }

.doc-summary {
    background: #FAFAF8;
    border: 1px solid #E5E4DE;
    border-left: 3px solid #1C2333;
    border-radius: 6px;
    padding: 1.1rem 1.4rem;
    margin-bottom: 1.25rem;
    font-size: 0.92rem;
    line-height: 1.55;
}
.doc-summary h1, .doc-summary h2, .doc-summary h3 { font-size: 0.95rem !important; margin: 0 0 0.4rem 0 !important; }

.stButton button { border-radius: 8px; }
.stDownloadButton button { border-radius: 8px; border: 1px solid #D8D7D0; }
</style>
""", unsafe_allow_html=True)

for key, default in [
    ("chain", None), ("vectorstore", None), ("messages", []),
    ("session_id", None), ("doc_summary", None), ("uploader_key", 0),
]:
    if key not in st.session_state:
        st.session_state[key] = default

SUPPORTED_TYPES = ["pdf", "docx", "txt", "md", "csv", "xlsx", "xls"]


def reset_to_new_chat():
    st.session_state.session_id = None
    st.session_state.messages = []
    st.session_state.chain = None
    st.session_state.vectorstore = None
    st.session_state.doc_summary = None
    st.session_state.uploader_key += 1  # forces the file_uploader widget to fully reset


def process_document(uploaded_file, persona, use_ocr):
    ext = os.path.splitext(uploaded_file.name)[1]
    with st.spinner("Reading and indexing document..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        chunks = load_and_split(tmp_path, use_ocr=use_ocr)
        vectorstore, collection_name = build_vectorstore(chunks)
        chain, memory = build_conversational_chain(vectorstore, persona=persona)
        summary = generate_document_summary(chunks)

        st.session_state.chain = chain
        st.session_state.vectorstore = vectorstore
        st.session_state.messages = []
        st.session_state.doc_summary = summary
        st.session_state.session_id = create_session(
            title=uploaded_file.name,
            filename=uploaded_file.name,
            collection_name=collection_name,
            summary=summary,
        )


# ---------------- Sidebar: minimal, Claude-style ----------------
with st.sidebar:
    st.markdown('<div class="new-chat-btn">', unsafe_allow_html=True)
    if st.button("+  New chat", use_container_width=True):
        reset_to_new_chat()
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    st.caption("CHATS")
    sessions = get_sessions()
    if not sessions:
        st.caption("No past chats yet")

    for sid, title, created_at in sessions:
        col1, col2 = st.columns([5, 1])
        with col1:
            display_title = (title or "Untitled")
            if len(display_title) > 28:
                display_title = display_title[:28] + "…"
            if st.button(display_title, key=f"session_{sid}", use_container_width=True, help=title):
                info = get_session_info(sid)
                st.session_state.session_id = sid
                st.session_state.messages = get_messages(sid)
                st.session_state.doc_summary = info["summary"] if info else None
                if info and info["collection_name"]:
                    with st.spinner("Reconnecting to document..."):
                        vectorstore = load_vectorstore(info["collection_name"])
                        chain, memory = build_conversational_chain(vectorstore, persona="default")
                        st.session_state.chain = chain
                        st.session_state.vectorstore = vectorstore
                else:
                    st.session_state.chain = None
                st.rerun()
        with col2:
            if st.button("×", key=f"del_{sid}", help="Delete this chat"):
                delete_session(sid)
                if st.session_state.session_id == sid:
                    reset_to_new_chat()
                st.rerun()


# ---------------- Main area ----------------
in_active_chat = st.session_state.session_id is not None

if not in_active_chat:
    st.markdown('<div class="center-wrap">', unsafe_allow_html=True)
    st.markdown('<h2>Document Q&A</h2>', unsafe_allow_html=True)
    st.markdown('<p>Upload a document to ask questions, get summaries, and generate charts from its data.</p>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        uploaded_file = st.file_uploader(
            "Upload a document", type=SUPPORTED_TYPES,
            key=f"uploader_{st.session_state.uploader_key}", label_visibility="collapsed",
        )
        persona = st.selectbox("Response style", ["default", "beginner_tutor", "technical_expert"])
        use_ocr = st.checkbox(
            "Read tables/numbers from images inside the document (slower)",
            value=False,
            help="Enable if the document has charts, screenshots, or tables that are pictures rather than real text.",
        )
        if st.button("Process document", use_container_width=True, type="primary"):
            if uploaded_file:
                process_document(uploaded_file, persona, use_ocr)
                st.rerun()
            else:
                st.warning("Choose a file first.")

else:
    st.title(get_session_info(st.session_state.session_id)["filename"] if get_session_info(st.session_state.session_id) else "Document Q&A")

    if st.session_state.doc_summary:
        st.markdown(f'<div class="doc-summary">{st.session_state.doc_summary}</div>', unsafe_allow_html=True)

    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("chart_data"):
                df = pd.DataFrame(msg["chart_data"])
                fig = px.bar(df, x="label", y="value", color_discrete_sequence=["#1C2333"])
                fig.update_layout(plot_bgcolor="white", paper_bgcolor="white", font_family="Inter")
                st.plotly_chart(fig, use_container_width=True, key=f"chart_hist_{idx}")

    if st.session_state.chain:
        if question := st.chat_input("Ask a question about the document"):
            st.session_state.messages.append({"role": "user", "content": question})
            save_message(st.session_state.session_id, "user", question)
            with st.chat_message("user"):
                st.write(question)

            with st.chat_message("assistant"):
                if wants_chart(question):
                    with st.spinner("Pulling data and building a chart..."):
                        docs = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 8}).invoke(question)
                        context_text = "\n\n".join(d.page_content for d in docs)
                        chart_data, raw_response = extract_chart_data(question, context_text)

                    if chart_data:
                        df = pd.DataFrame(chart_data)
                        fig = px.bar(df, x="label", y="value", color_discrete_sequence=["#1C2333"])
                        fig.update_layout(plot_bgcolor="white", paper_bgcolor="white", font_family="Inter")
                        st.plotly_chart(fig, use_container_width=True)
                        answer = f"Here is a chart of {len(chart_data)} data points found in the document."
                        st.session_state.messages.append({"role": "assistant", "content": answer, "chart_data": chart_data})
                        save_message(st.session_state.session_id, "assistant", answer, chart_data=chart_data)
                    else:
                        answer = "I couldn't find clear numeric data in the document to chart for that request."
                        st.write(answer)
                        st.session_state.messages.append({"role": "assistant", "content": answer})
                        save_message(st.session_state.session_id, "assistant", answer)
                else:
                    with st.spinner("Thinking..."):
                        result = st.session_state.chain.invoke({"question": question})
                        answer = result["answer"]
                        st.write(answer)
                        with st.expander("Sources used"):
                            for doc in result.get("source_documents", []):
                                st.caption(f"Page {doc.metadata.get('page', '?')}: {doc.page_content[:200]}...")
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                    save_message(st.session_state.session_id, "assistant", answer)
    else:
        st.info("Reconnecting to this document's index...")

    if st.session_state.messages:
        chat_text = "\n\n".join(f"{'You' if m['role']=='user' else 'Assistant'}: {m['content']}" for m in st.session_state.messages)
        st.download_button("Download this chat", chat_text, file_name="chat_history.txt")