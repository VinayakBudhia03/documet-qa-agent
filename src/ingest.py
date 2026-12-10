import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import pdfplumber
import pytesseract
from pdf2image import convert_from_path
import docx2txt
import pandas as pd

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
POPPLER_PATH = r"C:\Users\budhi\Downloads\poppler\poppler-26.02.0\Library\bin"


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


def extract_ocr_documents(pdf_path):
    ocr_docs = []
    images = convert_from_path(pdf_path, poppler_path=POPPLER_PATH, dpi=150)    
    for page_num, image in enumerate(images, start=1):
        text = pytesseract.image_to_string(image).strip()
        if text:
            ocr_docs.append(Document(
                page_content=f"OCR text from page {page_num} (may include content from pictures/screenshots):\n{text}",
                metadata={"page": page_num, "source": "ocr"},
            ))
    return ocr_docs


def _split_text(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def load_pdf(file_path, use_ocr=False):
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    for page in pages:  # PyPDFLoader counts pages from 0; make them 1-based like tables and OCR
        page.metadata["page"] = page.metadata.get("page", 0) + 1
    chunks = _split_text(pages)
    chunks.extend(extract_table_documents(file_path))
    if use_ocr:
        chunks.extend(extract_ocr_documents(file_path))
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