import os
import tempfile

import streamlit as st

from src.auth import authenticate, create_user
from src.chat_storage import (create_session, delete_session, get_messages, get_session_info,
                              get_sessions, init_db, save_message, used_collection_names)
from src.ingest import load_and_split
from src.rag_chain import (build_conversational_chain, build_vectorstore, cleanup_indexes, delete_vectorstore,
                           generate_document_summary, load_vectorstore)
from src.visuals import generate_visual, render_visual, wants_chart, wants_explanation

st.set_page_config(page_title="Document Q&A", page_icon="\U0001F4C4", layout="wide")
init_db()


@st.cache_resource
def startup_cleanup():
    """Once per server start: remove search indexes that no saved chat uses (and files Windows left behind)."""
    try:
        collections, folders = cleanup_indexes(used_collection_names())
        if collections or folders:
            print(f"Cleaned up {collections} unused search index(es) and {folders} leftover folder(s).")
    except Exception as e:
        print(f"Index cleanup failed: {e}")
    return True


startup_cleanup()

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

.stButton button { border-radius: 8px; }
.stDownloadButton button { border-radius: 8px; border: 1px solid #D8D7D0; }
</style>
""", unsafe_allow_html=True)

SUPPORTED_TYPES = ["pdf", "docx", "txt", "md", "csv", "xlsx", "xls"]


def fresh_state():
    return {"user": None, "chain": None, "vectorstore": None, "messages": [],
            "session_id": None, "doc_summary": None, "uploader_key": 0}


for key, value in fresh_state().items():
    st.session_state.setdefault(key, value)


# ------------------------------------------------------------------ log in

def show_login():
    st.markdown(
        '<div class="center-wrap"><h2>Document Q&A</h2>'
        '<p>Sign in to keep your chats and documents between visits.</p></div>',
        unsafe_allow_html=True)
    _, middle, _ = st.columns([1, 2, 1])
    with middle:
        login_tab, signup_tab = st.tabs(["Log in", "Create account"])
        with login_tab:
            with st.form("login_form"):
                username = st.text_input("Username", key="login_username")
                password = st.text_input("Password", type="password", key="login_password")
                submitted = st.form_submit_button("Log in", use_container_width=True, type="primary")
            if submitted:
                user, error = authenticate(username, password)
                if user:
                    st.session_state.user = user
                    st.rerun()
                st.error(error)
        with signup_tab:
            with st.form("signup_form"):
                new_username = st.text_input("Choose a username", key="signup_username")
                new_password = st.text_input("Choose a password (at least 8 characters)", type="password",
                                             key="signup_password")
                confirm = st.text_input("Repeat the password", type="password", key="signup_confirm")
                created = st.form_submit_button("Create account", use_container_width=True, type="primary")
            if created:
                if new_password != confirm:
                    st.error("The two passwords do not match.")
                else:
                    user, error = create_user(new_username, new_password)
                    if user:
                        st.session_state.user = user
                        st.rerun()
                    st.error(error)


if st.session_state.user is None:
    show_login()
    st.stop()

user = st.session_state.user
user_id = user["id"]


# ------------------------------------------------------------------- chats

def reset_to_new_chat():
    st.session_state.session_id = None
    st.session_state.messages = []
    st.session_state.chain = None
    st.session_state.vectorstore = None
    st.session_state.doc_summary = None
    st.session_state.uploader_key += 1  # forces the file_uploader widget to fully reset


def log_out():
    for key, value in fresh_state().items():
        st.session_state[key] = value


def open_session(session_id):
    info = get_session_info(session_id, user_id)
    if info is None:
        reset_to_new_chat()
        return
    messages = get_messages(session_id, user_id)
    st.session_state.session_id = session_id
    st.session_state.messages = messages
    st.session_state.doc_summary = info["summary"]
    st.session_state.chain = None
    st.session_state.vectorstore = None
    if info["collection_name"]:
        try:
            with st.spinner("Reconnecting to document..."):
                vectorstore = load_vectorstore(info["collection_name"])
                chain, _ = build_conversational_chain(vectorstore, history=messages)
            st.session_state.chain = chain
            st.session_state.vectorstore = vectorstore
        except Exception as e:
            print(f"Could not reconnect to {info['collection_name']}: {e}")


def process_document(uploaded_file, use_ocr):
    """Read, index and summarise an uploaded document, then start a chat about it."""
    ext = os.path.splitext(uploaded_file.name)[1]
    tmp_path = None
    try:
        progress = st.progress(0.0, text="Reading the document... (pages with tables are read from images, which takes longer)")
        with st.spinner("Reading and indexing document..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name
            chunks = load_and_split(tmp_path, use_ocr=use_ocr)

            def show_progress(done, total):
                progress.progress(min(0.95, 0.1 + 0.85 * done / max(total, 1)),
                                  text=f"Indexing the document: {done} of {total} parts. Large documents wait for the free-tier limit.")

            progress.progress(0.1, text=f"Indexing {len(chunks)} parts of the document...")
            vectorstore, collection_name = build_vectorstore(chunks, on_progress=show_progress)
            chain, _ = build_conversational_chain(vectorstore)
            try:
                summary = generate_document_summary(chunks)
            except Exception as e:  # the overview is nice to have, not essential
                print(f"Could not write the overview: {e}")
                summary = ""
        progress.empty()
        st.session_state.chain = chain
        st.session_state.vectorstore = vectorstore
        st.session_state.messages = []
        st.session_state.doc_summary = summary
        st.session_state.session_id = create_session(
            user_id, title=uploaded_file.name, filename=uploaded_file.name,
            collection_name=collection_name, summary=summary,
        )
        return True
    except Exception as e:
        st.error(f"I couldn't process this document: {e}")
        return False
    finally:
        if tmp_path:
            try:
                os.remove(tmp_path)
            except OSError:
                pass


# ----------------------------------------------------------------- sidebar

with st.sidebar:
    st.markdown(f"Signed in as **{user['username']}**")
    if st.button("Log out", key="logout"):
        log_out()
        st.rerun()

    st.markdown('<div class="new-chat-btn">', unsafe_allow_html=True)
    if st.button("+  New chat", use_container_width=True):
        reset_to_new_chat()
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    st.caption("CHATS")
    sessions = get_sessions(user_id)
    if not sessions:
        st.caption("No past chats yet")

    for sid, title, created_at in sessions:
        col1, col2 = st.columns([5, 1])
        with col1:
            label = title or "Untitled"
            if len(label) > 28:
                label = label[:28] + "\u2026"
            if st.button(label, key=f"session_{sid}", use_container_width=True, help=title):
                open_session(sid)
                st.rerun()
        with col2:
            if st.button("\u00d7", key=f"del_{sid}", help="Delete this chat"):
                collection = delete_session(sid, user_id)
                if collection:
                    delete_vectorstore(collection)
                if st.session_state.session_id == sid:
                    reset_to_new_chat()
                st.rerun()


# ------------------------------------------------------------ answering

def finish_turn(session_id, answer, chart_data=None):
    message = {"role": "assistant", "content": answer}
    if chart_data:
        message["chart_data"] = chart_data
    st.session_state.messages.append(message)
    save_message(session_id, user_id, "assistant", answer, chart_data=chart_data)


def stream_explanation(chain, session_id, prompt):
    with st.spinner("Searching the document..."):
        docs, stream = chain.stream(prompt)
    answer = st.write_stream(stream)
    with st.expander("Sources used"):
        for doc in docs:
            st.caption(f"Page {doc.metadata.get('page', '?')}: {doc.page_content[:200]}...")
    finish_turn(session_id, answer)


def answer_with_visuals(question, chain, session_id):
    with st.spinner("Creating a visual from the document..."):
        spec = generate_visual(question, st.session_state.vectorstore, st.session_state.doc_summary,
                               st.session_state.messages)
    answer = spec.get("explanation") or "I couldn't find anything in the document that suits a chart."
    st.write(answer)
    if spec["type"] == "none":
        finish_turn(session_id, answer)
        return
    render_visual(spec, key=f"chart_new_{len(st.session_state.messages)}")
    chain.remember(question, answer, spec)
    finish_turn(session_id, answer, chart_data=spec)
    if wants_explanation(question):
        stream_explanation(
            chain, session_id,
            "Explain the visuals you just showed, in detail. The original request was: " + question)


def answer_question(question):
    chain = st.session_state.chain
    session_id = st.session_state.session_id
    st.session_state.messages.append({"role": "user", "content": question})
    save_message(session_id, user_id, "user", question)
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        try:
            if wants_chart(question):
                answer_with_visuals(question, chain, session_id)
            else:
                stream_explanation(chain, session_id, question)
        except Exception as e:
            st.error(f"Sorry, I couldn't finish that answer: {e}")


# ------------------------------------------------------------------- main

if st.session_state.session_id is None:
    st.markdown(
        '<div class="center-wrap"><h2>Document Q&A</h2>'
        '<p>Upload a document to ask questions, get summaries, and generate charts from its data.</p></div>',
        unsafe_allow_html=True)

    _, middle, _ = st.columns([1, 2, 1])
    with middle:
        uploaded_file = st.file_uploader(
            "Upload a document", type=SUPPORTED_TYPES,
            key=f"uploader_{st.session_state.uploader_key}", label_visibility="collapsed",
        )
        use_ocr = st.checkbox(
            "Read tables and charts with AI vision (slower, more accurate)",
            value=True,
            help="Reads tables and charts from the page images, so numbers in tables are more reliable. "
                 "Also reads scanned pages. Turn off for a faster upload of text-only documents.",
        )
        if st.button("Process document", use_container_width=True, type="primary"):
            if uploaded_file:
                if process_document(uploaded_file, use_ocr):
                    st.rerun()
            else:
                st.warning("Choose a file first.")

else:
    info = get_session_info(st.session_state.session_id, user_id)
    if info is None:  # deleted elsewhere
        reset_to_new_chat()
        st.rerun()

    st.title(info["filename"] or "Document Q&A")

    if st.session_state.doc_summary:
        with st.expander("Document overview", expanded=True):
            st.markdown(st.session_state.doc_summary)

    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("chart_data"):
                render_visual(msg["chart_data"], key=f"chart_hist_{idx}")

    if st.session_state.chain:
        question = st.chat_input("Ask a question about the document")
        if question:
            answer_question(question)
    else:
        st.info("This document's search index could not be reopened. Start a new chat and upload it again.")

    if st.session_state.messages:
        chat_text = "\n\n".join(
            f"{'You' if m['role'] == 'user' else 'Assistant'}: {m['content']}" for m in st.session_state.messages)
        st.download_button("Download this chat", chat_text, file_name="chat_history.txt")
