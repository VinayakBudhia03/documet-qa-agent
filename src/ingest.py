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
_NUMERIC_WORD = re.compile(r"^[-(]?\d[\d,.]*\d?%?\)?$")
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

def _needs_vision(text):
    """A page is worth reading from its image if it names a table/chart/figure, or if it is mostly numbers
    (statement-style tables, such as a budget, often have no 'Table 1' caption)."""
    if VISION_PAGE_REGEX.search(text):
        return True
    words = text.split()
    numbers = sum(1 for w in words if _NUMERIC_WORD.match(w))
    return numbers >= 100 and numbers / max(1, len(words)) >= 0.25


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
            if not scanned and not _needs_vision(text):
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


TABLE_CHUNK_CHARS = 1500   # keeps every chunk inside the embedding model's input limit
MAX_INDEXED_ROWS = 3000    # rows made searchable one by one; the summary below always covers every row
MAX_GROUP_VALUES = 12      # a column with at most this many different values is treated as a category
MAX_PROFILE_LINES = 150
_TOTAL_WORDS = {"total", "grand total", "subtotal", "sub total", "totals"}


def _is_total_row(row):
    return any(isinstance(v, str) and v.strip().lower() in _TOTAL_WORDS for v in row)


def _fmt(value):
    """Enough digits to be useful: 0.742 stays 0.742, 29.699 becomes 29.7, 1234.5 becomes 1,234.50."""
    return f"{value:,.2f}" if abs(value) >= 100 else f"{value:.4g}"


def _is_binary(values):
    return len(values) > 0 and set(values.unique()) <= {0, 1}


def _date_columns(body):
    """Columns holding dates (real dates, or text that is at least 90% parseable as dates)."""
    import warnings
    found = {}
    for c in body.columns:
        s = body[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            found[c] = s
        elif s.dtype == object:
            text = s.dropna().astype(str)
            if text.empty or not text.str.contains(r"\d").all():
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed = pd.to_datetime(s, errors="coerce")
            if parsed.notna().mean() >= 0.9:
                found[c] = parsed
    return found


def _table_profile(df, sheet_name, truncated):
    """Exact statistics from pandas, so counts, sums and averages over the WHOLE table are not guessed from a few rows."""
    body = df[~df.apply(lambda r: _is_total_row(r.tolist()), axis=1)]  # a spreadsheet's own 'Total' row would double count
    lines = [f"Summary of sheet '{sheet_name}', computed exactly from all {len(body)} data rows"
             f"{' (total rows left out)' if len(body) != len(df) else ''}:",
             f"Columns: {', '.join(str(c) for c in df.columns)}"]
    if truncated:
        lines.append(f"Only the first {MAX_INDEXED_ROWS} rows are searchable one by one. This summary covers every row.")
    numeric = [c for c in body.columns if pd.api.types.is_numeric_dtype(body[c]) and not pd.api.types.is_bool_dtype(body[c])]
    binary = {c for c in numeric if _is_binary(body[c].dropna())}
    for c in numeric:
        v = body[c].dropna()
        if len(v):
            extra = f", {v.mean() * 100:.1f}% are 1" if c in binary else ""
            lines.append(f"- {c}: count {len(v)}, missing {len(body) - len(v)}, sum {v.sum():,.2f}, "
                         f"mean {_fmt(v.mean())}, min {_fmt(v.min())}, max {_fmt(v.max())}{extra}")

    # dates: counts (and sums) per month / per year, so "how many in March" is exact
    for c, dates in _date_columns(body).items():
        valid = dates.notna()
        if valid.sum() < 2:
            continue
        lo, hi = dates[valid].min(), dates[valid].max()
        lines.append(f"- Dates in {c}: from {lo:%Y-%m-%d} to {hi:%Y-%m-%d}")
        months = dates.dt.strftime("%Y-%m")
        years = dates.dt.strftime("%Y")
        if (hi.year - lo.year) * 12 + hi.month - lo.month + 1 <= 36:  # per-month lines only for a span of up to 3 years
            lines.append(f"- Rows per month of {c}: " + ", ".join(f"{k} {n}" for k, n in months[valid].value_counts().sort_index().items()))
            for n_col in numeric[:6]:
                if n_col == c:
                    continue
                stats = body.loc[valid].groupby(months[valid])[n_col].agg(["count", "sum", "mean"])
                lines.append(f"- {n_col} by month of {c}: " + "; ".join(
                    f"{k}: n {int(r['count'])}, sum {r['sum']:,.2f}, mean {_fmt(r['mean'])}" for k, r in stats.iterrows()))
        if years[valid].nunique() > 1:
            lines.append(f"- Rows per year of {c}: " + ", ".join(f"{k} {n}" for k, n in years[valid].value_counts().sort_index().items()))

    groupers = [c for c in body.columns if 2 <= body[c].nunique(dropna=True) <= MAX_GROUP_VALUES]
    for g in groupers:
        counts = body[g].value_counts(dropna=False)
        lines.append(f"- Rows per {g}: " + ", ".join(f"{k} {n}" for k, n in counts.items()))
    for g in groupers:
        for c in numeric:
            if c == g or len(lines) >= MAX_PROFILE_LINES:
                continue
            stats = body.groupby(g, dropna=True)[c].agg(["count", "sum", "mean"])
            rate = (lambda m: f", rate {m * 100:.1f}%") if c in binary else (lambda m: "")
            lines.append(f"- {c} by {g}: " + "; ".join(
                f"{k}: n {int(r['count'])}, sum {r['sum']:,.2f}, mean {_fmt(r['mean'])}{rate(r['mean'])}"
                for k, r in stats.iterrows()))
    return lines


def _chunk_lines(header, lines, max_chars=TABLE_CHUNK_CHARS):
    """Group lines into chunks, repeating the header line on each so every chunk stands alone."""
    chunks, group, size = [], [], len(header)
    for line in lines:
        if group and size + len(line) > max_chars:
            chunks.append("\n".join([header] + group))
            group, size = [], len(header)
        group.append(line)
        size += len(line) + 1
    if group:
        chunks.append("\n".join([header] + group))
    return chunks


def load_tabular(file_path, ext):
    if ext == ".csv":
        try:
            sheets = {"Sheet1": pd.read_csv(file_path)}
        except UnicodeDecodeError:
            sheets = {"Sheet1": pd.read_csv(file_path, encoding="latin-1")}
    else:
        sheets = pd.read_excel(file_path, sheet_name=None)

    docs = []
    for sheet_name, df in sheets.items():
        df = df.dropna(how="all")
        if df.empty:
            continue
        meta = {"page": 1, "source": "table", "sheet": sheet_name}
        columns = ", ".join(str(h) for h in df.columns)
        truncated = len(df) > MAX_INDEXED_ROWS

        row_lines = []
        for _, row in df.head(MAX_INDEXED_ROWS).iterrows():
            pairs = ", ".join(f"{h}: {row[h]}" for h in df.columns if pd.notna(row[h]))
            if pairs:
                row_lines.append(pairs)
        for text in _chunk_lines(f"Table from sheet '{sheet_name}' with columns {columns}:", row_lines):
            docs.append(Document(page_content=text, metadata=dict(meta)))
        for text in _chunk_lines(f"Summary of sheet '{sheet_name}':", _table_profile(df, sheet_name, truncated)):
            docs.append(Document(page_content=text, metadata={**meta, "source": "table-summary"}))
    return docs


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
