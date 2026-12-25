import os
import re
import time
import uuid
from collections import deque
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
# Input tokens per minute we allow ourselves when indexing. The free tier limits this per project; the app starts
# here, learns a lower number if the API still says "too fast", and remembers it. Set EMBED_TOKENS_PER_MIN in
# .env to match the limit shown for your key at https://aistudio.google.com/rate-limit
EMBED_TOKENS_PER_MIN = int(os.getenv("EMBED_TOKENS_PER_MIN", "28000"))
_learned_budget = None


def get_embeddings():
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=os.environ["GOOGLE_API_KEY"],
    )

def estimate_tokens(texts):
    """Rough token count, only used to pace requests (numbers use many tokens, so be generous)."""
    return int(sum(len(t) for t in texts) / 2.8) + 1


def _retry_delay(error_text):
    """Seconds the API asks us to wait ("retry in 27.5s"), plus a margin, or None."""
    found = re.search(r"retry in ([\d.]+)\s*s", error_text) or re.search(r"seconds:\s*(\d+)", error_text)
    return float(found.group(1)) + 2 if found else None


def build_vectorstore(chunks, collection_name=None, batch_size=10, pause_between_batches=0, on_progress=None):
    """Embed the chunks into a new search index, staying under the per-minute token limit.
    on_progress(done, total) is called after every batch (used for the progress bar)."""
    global _learned_budget
    if collection_name is None:
        collection_name = f"doc_{uuid.uuid4().hex[:8]}"
    embeddings = get_embeddings()

    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIR,
    )

    budget = _learned_budget or EMBED_TOKENS_PER_MIN
    window = deque()  # (time, tokens) of what was sent during the last minute
    total = len(chunks)
    for start in range(0, total, batch_size):
        batch = chunks[start:start + batch_size]
        tokens = estimate_tokens([c.page_content for c in batch])
        attempts = 0
        while True:
            now = time.time()
            while window and now - window[0][0] >= 60:
                window.popleft()
            used = sum(t for _, t in window)
            if window and used + tokens > budget:  # would go over: wait until the oldest batch leaves the minute
                time.sleep(60 - (now - window[0][0]) + 0.5)
                continue
            try:
                vectorstore.add_documents(batch)
                window.append((time.time(), tokens))
                break
            except Exception as e:
                attempts += 1
                if "429" in str(e) and attempts < 6:
                    if used > 0:  # what got through in the last minute shows roughly where the real limit is
                        budget = _learned_budget = max(2 * tokens, int(used * 0.9))
                    wait = _retry_delay(str(e)) or 65
                    print(f"Rate limited after {start + len(batch)} of {total} parts, waiting {wait:.0f}s "
                          f"(pace now {budget} tokens/min)...")
                    time.sleep(wait)
                    continue
                raise
        done = min(start + batch_size, total)
        print(f"Embedded {done}/{total}")
        if on_progress:
            on_progress(done, total)
        if pause_between_batches and done < total:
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
