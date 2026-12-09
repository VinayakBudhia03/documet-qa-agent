import pdfplumber
import pandas as pd
import re

def extract_tables_from_pdf(pdf_path):
    """Pull tables from the PDF, trying line-based detection first,
    then falling back to text-alignment detection for borderless tables."""
    tables = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            found = page.extract_tables()
            if not found:
                found = page.extract_tables(table_settings={
                    "vertical_strategy": "text",
                    "horizontal_strategy": "text",
                })
            for t in found:
                if len(t) > 1 and len(t[0]) > 1:
                    df = pd.DataFrame(t[1:], columns=t[0])
                    df.attrs["page"] = page_num
                    tables.append(df)
    return tables

def clean_number(value):
    """Handle both US (1,234.56) and European (1.234,56) number formats."""
    s = str(value).strip()
    s = re.sub(r"[^\d.,\-]", "", s)
    if re.match(r"^-?\d{1,3}(\.\d{3})*,\d+$", s):
        s = s.replace(".", "").replace(",", ".")
    elif re.match(r"^-?\d{1,3}(,\d{3})*\.\d+$", s):
        s = s.replace(",", "")
    else:
        s = s.replace(",", "")
    return s

def coerce_numeric(df):
    """Try to convert columns to numbers where possible, for charting."""
    for col in df.columns:
        cleaned = df[col].apply(clean_number)
        numeric = pd.to_numeric(cleaned, errors="coerce")
        if numeric.notna().sum() >= len(df) * 0.5:
            df[col] = numeric
    return df

def extract_numbers_fallback(pdf_path):
    """Last resort: pull 'label: number' style lines if no table works at all."""
    results = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            for line in text.split("\n"):
                match = re.search(r"([A-Za-z][A-Za-z \-]{2,40}?)[\s:]+([\-\$]?[\d.,]+%?)$", line.strip())
                if match:
                    label, value = match.groups()
                    results.append({"label": label.strip(), "value": value.strip(), "page": page_num})
    return pd.DataFrame(results)