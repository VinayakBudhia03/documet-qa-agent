import os
import time
import uuid
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from src.prompts import build_prompt

load_dotenv()
PERSIST_DIR = "chroma_db"

# These can be overridden from the .env file without touching the code.
CHAT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
TOP_K = int(os.getenv("TOP_K", "8"))      # chunks given to the model (was 4)
FETCH_K = int(os.getenv("FETCH_K", "30"))  # candidates considered before picking TOP_K

# How each retrieved chunk is shown to the model, so it can cite page numbers.
DOCUMENT_PROMPT = PromptTemplate.from_template("[Page {page}]\n{page_content}")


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

def get_llm(temperature=0.2):
    return ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        google_api_key=os.environ["GOOGLE_API_KEY"],
        temperature=temperature,
    )

def get_retriever(vectorstore, k=TOP_K):
    """Fetch more chunks than before and use MMR so they are relevant AND varied."""
    return vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": FETCH_K, "lambda_mult": 0.7},
    )

def format_docs(docs):
    return "\n\n".join(f"[Page {d.metadata.get('page', '?')}]\n{d.page_content}" for d in docs)

def build_rag_chain(vectorstore):
    """Single-question chain (no memory). Kept for evaluation scripts."""
    retriever = get_retriever(vectorstore)
    prompt = build_prompt().partial(chat_history="(none)")
    llm = get_llm()
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt | llm | StrOutputParser()
    )
    return chain, retriever

def build_conversational_chain(vectorstore):
    llm = get_llm()
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True, output_key="answer")
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=get_retriever(vectorstore),
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs={
            "prompt": build_prompt(),
            "document_prompt": DOCUMENT_PROMPT,
        },
    )
    return chain, memory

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
