import json
import re
from src.rag_chain import get_llm, as_text

CHART_EXTRACTION_PROMPT = """You extract numeric data for charting from the context below, based on the user's request.

Return ONLY a valid JSON array of objects, each with a "label" (string) and "value" (number). No explanation, no markdown, no code fences — just the raw JSON array.

If you cannot find clear numeric data relevant to the request in the context, return an empty array: []

User request: {question}

Context:
{context}

JSON array:"""

def extract_chart_data(question, context_text):
    llm = get_llm(temperature=0)
    prompt = CHART_EXTRACTION_PROMPT.format(question=question, context=context_text)
    response = llm.invoke(prompt)
    raw = as_text(response.content).strip()    
    cleaned = re.sub(r"^```(json)?|```$", "", raw, flags=re.MULTILINE).strip()
    try:
        data = json.loads(cleaned)
        if isinstance(data, list) and all("label" in d and "value" in d for d in data):
            return data, raw
    except (json.JSONDecodeError, TypeError):
        pass
    return [], raw

def wants_chart(question):
    keywords = ["plot", "chart", "graph", "visuali", "dashboard", "bar chart", "pie chart"]
    q = question.lower()
    return any(k in q for k in keywords)