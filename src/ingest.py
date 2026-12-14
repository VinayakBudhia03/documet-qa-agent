import base64
import io
import os
import re
import time

import docx2txt
import pandas as pd
import pdfplumber
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# Pages that mention a table, chart or figure are read from their image; so are pages with almost no text.
VISION_PAGE_REGEX = re.compile(r"\b(?:Table|Chart|Figure|Fig\.)\s*\d", re.I)
SCANNED_PAGE_CHARS = 100
VISION_MAX_CHARS = 1500  # keeps every chunk well inside the embedding model's input limit

TABLE_PROMPT = """You are reading ONE page of a document, shown as an image. Extract its data tables and charts.

- For every table: write its caption exactly as printed (for example "Table 2: Domestic Sales of Automobiles"), then the table as a Markdown table. Copy every number exactly as printed, including commas, minus signs and percent signs. Keep every row and every column, with the column headers as printed. If a header or cell spans several lines, join them into one.
- For every chart: write its caption, say what it plots (axes and series), then give the values as a Markdown table. If the chart prints its numbers, copy them. If you have to read values off the chart, put the line "Values read off the chart (approximate):" immediately before that table.
- Ignore ordinary paragraphs, page headers, footers and references.
- If the page has no table or chart, reply with exactly: NONE"""

SCAN_PROMPT = """You are reading ONE page of a document, shown as an image. Transcribe all the text on it accurately, in reading order. Write any table as a Markdown table, copying every number exactly as printed. If the page is blank, reply with exactly: NONE"""


def extract_table_documents(pdf_path):
    table_docs = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            tables = page.extract_tables()
            if not tables:
                tables = page.extract_tables(table_settings={
                    "vertical_strategy": "text",
                    "horizontal_strategy": "text",
                })
            for t in tables:
                if len(t) > 1:
                    header = [str(h).strip() if h else "" for h in t[0]]
                    rows_text = []
                    for row in t[1:]:
                        row = [str(c).strip() if c else "" for c in row]
                        pairs = ", ".join(f"{h}: {v}" for h, v in zip(header, row) if h)
                        if pairs:
                            rows_text.append(pairs)
                    if rows_text:
                        table_text = f"Table from page {page_num} with columns {', '.join(header)}:\n" + "\n".join(rows_text)
                        table_docs.append(Document(page_content=table_text, metadata={"page": page_num, "source": "table"}))
    return table_docs


# ---------------------------------------------------------------- vision

def _render_page_png(pdf, index, scale=2.0):
    """Render one PDF page to a base64 PNG (pypdfium2 needs no Poppler or other system tools)."""
    image = pdf[index].render(scale=scale).to_pil().convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _read_page_image(png_b64, prompt):
    from langchain_core.messages import HumanMessage
    from src.rag_chain import get_llm, as_text  # imported here to keep this module light

    message = HumanMessage(content=[
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
    ])
    for attempt in range(1, 5):
        try:
            return as_text(get_llm(temperature=0).invoke([message]).content)
        except Exception as e:
            if "429" in str(e) and attempt < 4:
                wait = 30 * attempt
                print(f"Rate limited while reading a page image, waiting {wait}s (retry {attempt}/3)...")
                time.sleep(wait)
                continue
            raise


_TABLE_LINE = re.compile(r"^\s*\|")
_SEPARATOR_LINE = re.compile(r"^\s*\|[\s:\-|]+\|\s*$")


def _vision_chunks(text, page, max_chars=VISION_MAX_CHARS):
    """Split the model's page reading into chunks. Long tables are cut by rows, and every piece
    repeats the caption and column headers so it can be understood on its own."""
    text = (text or "").strip()
    if not text or text.upper().startswith("NONE"):
        return []
    label = f"[Page {page}, read from the page image]\n"
    chunks, pending, table = [], [], []

    def emit_text(lines):
        block = "\n".join(line for line in lines if line.strip()).strip()
        for i in range(0, len(block), max_chars):
            piece = block[i:i + max_chars]
            if piece.strip():
                chunks.append(label + piece)

    def flush_table():
        nonlocal pending, table
        if not table:
            return
        has_separator = len(table) > 1 and _SEPARATOR_LINE.match(table[1])
        header = table[:2] if has_separator else table[:1]
        body = table[len(header):]
        caption = [line for line in pending if line.strip()]
        pending, group, size = [], [], 0
        for row in body or [""]:
            if group and size + len(row) > max_chars:
                chunks.append(label + "\n".join(caption + header + group))
                group, size = [], 0
            group.append(row)
            size += len(row) + 1
        if group:
            chunks.append(label + "\n".join(caption + header + [r for r in group if r]))
        table = []

    for line in text.splitlines():
        if _TABLE_LINE.match(line):
            if not table:  # a table starts: its caption is the last two text lines before it
                emit_text(pending[:-2])
                pending = pending[-2:]
            table.append(line.rstrip())
        else:
            if table:
                flush_table()
            pending.append(line)
    flush_table()
    emit_text(pending)
    return chunks


def extract_vision_documents(pdf_path, page_texts=None):
    """Read tables and charts (and scanned pages) from page images with Gemini. Pages that fail are skipped."""
    import pypdfium2 as pdfium

    if page_texts is None:
        from pypdf import PdfReader
        page_texts = {i + 1: (p.extract_text() or "") for i, p in enumerate(PdfReader(pdf_path).pages)}

    docs = []
    pdf = pdfium.PdfDocument(pdf_path)
    try:
        for index in range(len(pdf)):
            number = index + 1
            text = page_texts.get(number, "")
            scanned = len(text.strip()) < SCANNED_PAGE_CHARS
            if not scanned and not VISION_PAGE_REGEX.search(text):
                continue
            try:
                reply = _read_page_image(_render_page_png(pdf, index), SCAN_PROMPT if scanned else TABLE_PROMPT)
            except Exception as e:
                print(f"Could not read page {number} from its image: {e}")
                continue
            chunks = _vision_chunks(reply, number)
            for chunk in chunks:
                docs.append(Document(page_content=chunk, metadata={"page": number, "source": "vision"}))
            print(f"Page {number}: {len(chunks)} chunk(s) of tables/charts read from the image")
    finally:
        pdf.close()
    return docs


# ---------------------------------------------------------------- loaders

def _split_text(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def load_pdf(file_path, use_ocr=False):
    """use_ocr is the app's "read tables and charts with AI vision" switch (the name is kept for compatibility)."""
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    for page in pages:  # PyPDFLoader counts pages from 0; make them 1-based like tables and vision chunks
        page.metadata["page"] = page.metadata.get("page", 0) + 1
    chunks = _split_text(pages)
    tables = []
    if use_ocr:
        page_texts = {p.metadata["page"]: p.page_content for p in pages}
        tables = extract_vision_documents(file_path, page_texts)
    # without vision (or if it read nothing), fall back to the rough text-based table extraction
    chunks.extend(tables or extract_table_documents(file_path))
    return chunks


def load_docx(file_path):
    text = docx2txt.process(file_path)
    doc = Document(page_content=text, metadata={"page": 1})
    return _split_text([doc])


def load_text(file_path):
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    doc = Document(page_content=text, metadata={"page": 1})
    return _split_text([doc])


def load_tabular(file_path, ext):
    if ext == ".csv":
        sheets = {"Sheet1": pd.read_csv(file_path)}
    else:
        sheets = pd.read_excel(file_path, sheet_name=None)

    chunks = []
    for sheet_name, df in sheets.items():
        df = df.dropna(how="all")
        header = list(df.columns)
        rows_text = []
        for _, row in df.iterrows():
            pairs = ", ".join(f"{h}: {row[h]}" for h in header if pd.notna(row[h]))
            if pairs:
                rows_text.append(pairs)
        table_text = f"Table from sheet '{sheet_name}' with columns {', '.join(str(h) for h in header)}:\n" + "\n".join(rows_text)
        chunks.append(Document(page_content=table_text, metadata={"page": 1, "source": "table", "sheet": sheet_name}))
    return chunks


def load_and_split(file_path: str, use_ocr: bool = False):
    """Load any supported document type and split it into searchable chunks."""
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        chunks = load_pdf(file_path, use_ocr=use_ocr)
    elif ext == ".docx":
        chunks = load_docx(file_path)
    elif ext in (".txt", ".md"):
        chunks = load_text(file_path)
    elif ext in (".csv", ".xlsx", ".xls"):
        chunks = load_tabular(file_path, ext)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
    return chunks
