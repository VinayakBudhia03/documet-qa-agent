import os
import time
import uuid
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from src.prompts import build_prompt

load_dotenv()
PERSIST_DIR = "chroma_db"

# These can be overridden from the .env file without touching the code.
CHAT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
TOP_K = int(os.getenv("TOP_K", "8"))      # chunks given to the model (was 4)
FETCH_K = int(os.getenv("FETCH_K", "30"))  # candidates considered before picking TOP_K


def get_embeddings():
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=os.environ["GOOGLE_API_KEY"],
    )

def build_vectorstore(chunks, collection_name=None, batch_size=10, pause_between_batches=8):
    if collection_name is None:
        collection_name = f"doc_{uuid.uuid4().hex[:8]}"
    embeddings = get_embeddings()

    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIR,
    )

    total_batches = (len(chunks) + batch_size - 1) // batch_size
    for batch_num, i in enumerate(range(0, len(chunks), batch_size), start=1):
        batch = chunks[i:i + batch_size]
        attempts = 0
        while True:
            try:
                vectorstore.add_documents(batch)
                print(f"Embedded batch {batch_num}/{total_batches}")
                break
            except Exception as e:
                attempts += 1
                if "429" in str(e) and attempts < 5:
                    wait_time = 30 * attempts
                    print(f"Rate limited on batch {batch_num}, waiting {wait_time}s (retry {attempts}/4)...")
                    time.sleep(wait_time)
                    continue
                raise
        if batch_num < total_batches:
            time.sleep(pause_between_batches)

    return vectorstore, collection_name

def load_vectorstore(collection_name="doc_qa"):
    embeddings = get_embeddings()
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIR,
    )

def delete_vectorstore(collection_name):
    """Remove a document's search index (used when its chat is deleted). On Windows, Chroma can fail to delete
    the files while the program is running; cleanup_indexes() removes what is left the next time the app starts."""
    try:
        load_vectorstore(collection_name).delete_collection()
    except Exception as e:
        print(f"Could not fully remove the search index {collection_name} now (it is cleaned up at the next start): {e}")


def cleanup_indexes(used_names, min_age_seconds=600):
    """Remove search indexes that no saved chat uses: whole collections, and index folders left behind on disk.
    Run once when the app starts (never while someone is uploading). Returns (collections, folders) removed."""
    import shutil
    import sqlite3
    import time
    import uuid
    from pathlib import Path

    import chromadb

    root = Path(PERSIST_DIR)
    if not (root / "chroma.sqlite3").exists():
        return 0, 0
    removed_collections = removed_folders = 0
    try:
        client = chromadb.PersistentClient(path=str(root))
        for item in client.list_collections():
            name = getattr(item, "name", item)
            if name not in used_names:
                try:
                    client.delete_collection(name)
                    removed_collections += 1
                except Exception as e:
                    print(f"Could not remove the unused index {name}: {e}")
    except Exception as e:
        print(f"Index cleanup skipped: {e}")
    try:
        conn = sqlite3.connect(f"file:{root / 'chroma.sqlite3'}?mode=ro", uri=True)
        live = {row[0] for row in conn.execute("SELECT id FROM segments")}
        conn.close()
    except Exception as e:
        print(f"Folder cleanup skipped: {e}")
        return removed_collections, removed_folders
    for folder in root.iterdir():
        try:
            uuid.UUID(folder.name)
        except ValueError:
            continue
        if folder.is_dir() and folder.name not in live and time.time() - folder.stat().st_mtime >= min_age_seconds:
            shutil.rmtree(folder, ignore_errors=True)
            removed_folders += not folder.exists()
    return removed_collections, removed_folders


def get_llm(temperature=0.2):
    return ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        google_api_key=os.environ["GOOGLE_API_KEY"],
        temperature=temperature,
    )

def get_retriever(vectorstore, k=TOP_K):
    """Fetch more chunks than before and use MMR so they are relevant AND varied."""
    fetch_k = FETCH_K
    try:  # a small document has fewer chunks than we would ask for
        total = vectorstore._collection.count()
        if total:
            k, fetch_k = min(k, total), min(FETCH_K, total)
    except Exception:
        pass
    return vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": fetch_k, "lambda_mult": 0.7},
    )

def format_docs(docs):
    return "\n\n".join(f"[Page {d.metadata.get('page', '?')}]\n{d.page_content}" for d in docs)

def build_rag_chain(vectorstore):
    """Single-question chain (no memory). Kept for evaluation scripts."""
    retriever = get_retriever(vectorstore)
    prompt = build_prompt().partial(chat_history="(none)", visuals="(none)")
    llm = get_llm()
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt | llm | StrOutputParser()
    )
    return chain, retriever

MAX_VISUALS = 3        # most recent charts described to the model
MAX_HISTORY_TURNS = 8  # earlier messages given to the model so follow-ups make sense

CONDENSE_PROMPT = """Given the conversation so far and a follow-up question, rewrite the follow-up as ONE standalone question that can be understood without the conversation. Keep names, numbers and technical terms. If it is already standalone, return it unchanged. Return ONLY the question.

Conversation:
{history}

Follow-up question: {question}

Standalone question:"""


def format_history(turns):
    lines = []
    for turn in turns:
        who = "User" if turn["role"] == "user" else "Assistant"
        lines.append(f"{who}: {str(turn['content'])[:1500]}")
    return "\n".join(lines) if lines else "(none)"


class DocChat:
    """Answers questions about one document, keeping the conversation.

    Because the history is a plain list, answers can be streamed word by word
    and a reopened chat can pick up exactly where it left off."""

    def __init__(self, vectorstore, history=None):
        from src.visuals import describe_visual  # imported here because visuals imports this module
        self.vectorstore = vectorstore
        self.history = []
        self.visuals = []  # descriptions of charts drawn in this chat
        for m in history or []:
            self.history.append({"role": m["role"], "content": m["content"]})
            if m.get("chart_data"):
                note = describe_visual(m["chart_data"])
                if note:
                    self.visuals.append(note)

    def remember(self, question, answer, spec=None):
        """Add a turn that did not go through stream(), such as a chart, so follow-ups can refer to it."""
        from src.visuals import describe_visual
        if spec:
            note = describe_visual(spec)
            if note:
                self.visuals.append(note)
        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": answer})

    def _standalone_question(self, question, recent):
        if not recent:
            return question
        prompt = CONDENSE_PROMPT.replace("{history}", format_history(recent)).replace("{question}", question)
        try:
            rewritten = as_text(get_llm(temperature=0).invoke(prompt).content).strip()
        except Exception as e:
            print(f"Could not rewrite the question, using it as written: {e}")
            return question
        return rewritten or question

    def stream(self, question):
        """Return (source_documents, text_chunks). The chunks are produced as the model writes."""
        recent = self.history[-MAX_HISTORY_TURNS:]
        standalone = self._standalone_question(question, recent)
        docs = get_retriever(self.vectorstore).invoke(standalone)
        messages = build_prompt().format_messages(
            chat_history=format_history(recent),
            visuals="\n\n".join(self.visuals[-MAX_VISUALS:]) or "(none)",
            context=format_docs(docs),
            question=standalone,
        )

        def chunks():
            parts = []
            for chunk in get_llm().stream(messages):
                text = as_text(chunk.content)
                if text:
                    parts.append(text)
                    yield text
            self.history.append({"role": "user", "content": question})
            self.history.append({"role": "assistant", "content": "".join(parts)})

        return docs, chunks()

    def invoke(self, inputs):
        """Non-streaming version with the same result shape as the old chain."""
        docs, chunks = self.stream(inputs["question"])
        return {"answer": "".join(chunks), "source_documents": docs}


def build_conversational_chain(vectorstore, history=None):
    return DocChat(vectorstore, history), None


def as_text(content):
    """Gemini sometimes returns the reply as a list of parts instead of a plain string."""
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict) and part.get("type", "text") == "text":
            parts.append(part.get("text", ""))
    return "".join(parts)


def generate_document_summary(chunks):
    """Produce a smart, skimmable overview of the document right after processing."""
    llm = get_llm(temperature=0.3)
    sample_text = "\n\n".join(c.page_content for c in chunks[:15])[:6000]
    prompt = f"""You are summarizing a document for someone who just uploaded it to a Q&A tool.
Based on the excerpt below, write, using markdown:
1. A bolded one-line description of what kind of document this is and its main topic.
2. 3-5 bullet points on the key things it covers.
3. 2-3 example questions the user could ask about it.

Keep it concise and skimmable.

Document excerpt:
{sample_text}
"""
    response = llm.invoke(prompt)
    return as_text(response.content)
