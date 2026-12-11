"""Smart visuals.

The model looks at the document and picks the most suitable visual (bar, line,
scatter, pie, table, or a plot of formulas found in the document). We validate
what it returns and draw it ourselves. Formulas are evaluated by a small
whitelist evaluator, so model-written text is never run as Python code.
"""
import ast
import json
import re

import numpy as np

from src.rag_chain import get_llm, get_retriever, as_text

PALETTE = ["#1C2333", "#C2410C", "#0F766E", "#7C3AED", "#B45309", "#BE185D"]
MAX_POINTS = 500
MAX_FUNCTIONS = 5
MAX_TABLE_ROWS = 50
DEFAULT_X_RANGE = (-5.0, 5.0)

VISUAL_PROMPT = """You create ONE visual for the user from the document context below.

User request: {question}

Choose the most suitable type:
- "bar": compare values across categories (use "data")
- "line": a trend, or several series over x (use "series")
- "scatter": the relationship between two numeric variables (use "series")
- "pie": parts of a whole (use "data")
- "function": the context contains formulas and a plot of them would help (use "functions")
- "table": a comparison that reads best as a table (use "columns" and "rows")
- "none": the context has nothing suitable to visualise

Rules:
- Use ONLY numbers and formulas found in the context. Values you compute directly from formulas in the context are fine. Never invent data.
- For "function": write each formula as an expression in the single variable x, using only + - * / ** ( ), numbers, pi, e, and the functions sin cos tan exp log sqrt abs sinh cosh tanh. Write multiplication explicitly (2*x, not 2x). If a formula has parameters or constants (n, omega, hbar, normalisation constants), set them to simple values such as 1 and say so in "explanation". Give 1 to 5 functions and a sensible "x_range".
- If the document defines a family of functions (for example wavefunctions for n = 0, 1, 2), plot the first few members together.
- If the request is vague (for example "show me suitable plots"), pick the single most informative visual for this document.
- "title" is short. "x_label" and "y_label" include units when known.
- "explanation" is 1-3 sentences: what the visual shows, which page(s) it comes from, and any values you assumed.

Return ONLY one JSON object, with no markdown fences and no extra text, shaped like this (leave out fields that do not apply):
{"type": "...", "title": "...", "x_label": "...", "y_label": "...", "explanation": "...",
 "data": [{"label": "A", "value": 1}],
 "series": [{"name": "s1", "x": [1, 2], "y": [3, 4]}],
 "functions": [{"name": "psi_0", "expr": "exp(-x**2/2)"}], "x_range": [-5, 5],
 "columns": ["a", "b"], "rows": [["1", "2"]]}

Context:
{context}

JSON object:"""


# ---------------------------------------------------------------- intent

_CHART_WORDS = re.compile(
    r"\b(plots?|charts?|graphs?|visuali[sz](?:e|es|ation|ations)|diagrams?|histograms?)\b", re.I
)
_NOT_A_CHART = re.compile(r"\b(plot of (?:the )?(?:story|book|novel|movie|film)|what(?:'s| is) the plot)\b", re.I)


def wants_chart(question):
    return bool(_CHART_WORDS.search(question)) and not _NOT_A_CHART.search(question)


# ------------------------------------------------------- safe formulas

_FUNCS = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "exp": np.exp, "log": np.log,
    "sqrt": np.sqrt, "abs": np.abs, "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
}
_CONSTS = {"pi": np.pi, "e": np.e}
_BINOPS = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply,
           ast.Div: np.divide, ast.Pow: np.power}
_UNARYOPS = {ast.USub: np.negative, ast.UAdd: np.positive}


def safe_eval(expr, x):
    """Evaluate a formula in x with numpy. Only whitelisted maths is allowed."""
    if not isinstance(expr, str) or len(expr) > 200:
        raise ValueError("expression missing or too long")
    tree = ast.parse(expr.strip().replace("^", "**"), mode="eval")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            return np.float64(node.value)  # floats, so 9**9**9 overflows instead of hanging
        if isinstance(node, ast.Name):
            if node.id == "x":
                return x
            if node.id in _CONSTS:
                return np.float64(_CONSTS[node.id])
            raise ValueError(f"unknown name: {node.id}")
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return _BINOPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARYOPS:
            return _UNARYOPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in _FUNCS and len(node.args) == 1 and not node.keywords:
            return _FUNCS[node.func.id](ev(node.args[0]))
        raise ValueError("unsupported expression")

    with np.errstate(all="ignore"):
        y = ev(tree)
    y = np.array(np.broadcast_to(np.asarray(y, dtype=float), x.shape))
    y[~np.isfinite(y)] = np.nan
    return y


# ------------------------------------------------------------ validation

def _none(reason=""):
    return {"type": "none", "title": "", "x_label": "", "y_label": "", "explanation": reason}


def _num(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _x_range(raw):
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        lo, hi = _num(raw[0]), _num(raw[1])
        if lo is not None and hi is not None and lo < hi and abs(lo) <= 1e4 and abs(hi) <= 1e4:
            return [lo, hi]
    return list(DEFAULT_X_RANGE)


def validate_spec(obj):
    """Turn whatever the model (or an older saved chat) gave us into a safe, drawable spec."""
    if isinstance(obj, list):  # charts saved by the first version of the app were bare lists
        obj = {"type": "bar", "data": obj, "explanation": ""}
    if not isinstance(obj, dict):
        return _none()

    kind = str(obj.get("type", "none")).lower()
    spec = {
        "type": kind,
        "title": str(obj.get("title", ""))[:120],
        "x_label": str(obj.get("x_label", ""))[:80],
        "y_label": str(obj.get("y_label", ""))[:80],
        "explanation": str(obj.get("explanation", ""))[:800],
    }

    if kind in ("bar", "pie"):
        data = []
        for item in obj.get("data") or []:
            if isinstance(item, dict) and "label" in item and _num(item.get("value")) is not None:
                data.append({"label": str(item["label"])[:60], "value": _num(item["value"])})
        if not data:
            return _none(spec["explanation"])
        spec["data"] = data[:MAX_POINTS]

    elif kind in ("line", "scatter"):
        series = []
        for s in obj.get("series") or []:
            if not isinstance(s, dict):
                continue
            pairs = [(_num(a), _num(b)) for a, b in zip(s.get("x") or [], s.get("y") or [])]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None][:MAX_POINTS]
            if len(pairs) >= 2:
                series.append({"name": str(s.get("name", ""))[:60],
                               "x": [a for a, _ in pairs], "y": [b for _, b in pairs]})
        if not series:
            return _none(spec["explanation"])
        spec["series"] = series[:MAX_FUNCTIONS]

    elif kind == "function":
        x_range = _x_range(obj.get("x_range"))
        probe = np.linspace(x_range[0], x_range[1], 25)
        functions = []
        for f in obj.get("functions") or []:
            if not isinstance(f, dict):
                continue
            try:
                y = safe_eval(f.get("expr"), probe)
            except (ValueError, SyntaxError, TypeError, RecursionError):
                continue
            if np.isfinite(y).sum() >= 2:
                functions.append({"name": str(f.get("name") or f["expr"])[:60], "expr": f["expr"].strip()})
        if not functions:
            return _none(spec["explanation"] or "I couldn't turn the formulas in the document into a plot.")
        spec["functions"] = functions[:MAX_FUNCTIONS]
        spec["x_range"] = x_range

    elif kind == "table":
        columns = [str(c)[:40] for c in (obj.get("columns") or [])][:10]
        rows = []
        for row in obj.get("rows") or []:
            if isinstance(row, (list, tuple)) and columns:
                cells = [str(c)[:80] for c in row][:len(columns)]
                rows.append(cells + [""] * (len(columns) - len(cells)))
        if not columns or not rows:
            return _none(spec["explanation"])
        spec["columns"] = columns
        spec["rows"] = rows[:MAX_TABLE_ROWS]

    else:
        return _none(spec["explanation"])

    return spec


# --------------------------------------------------------------- drawing

def build_figure(spec):
    """Plotly figure for chart-type specs (None for tables)."""
    import plotly.graph_objects as go

    kind = spec["type"]
    if kind not in ("bar", "pie", "line", "scatter", "function"):
        return None

    fig = go.Figure()
    if kind == "bar":
        fig.add_bar(x=[d["label"] for d in spec["data"]], y=[d["value"] for d in spec["data"]],
                    marker_color=PALETTE[0])
    elif kind == "pie":
        colours = (PALETTE * (len(spec["data"]) // len(PALETTE) + 1))[:len(spec["data"])]
        fig.add_pie(labels=[d["label"] for d in spec["data"]], values=[d["value"] for d in spec["data"]],
                    marker=dict(colors=colours))
    elif kind in ("line", "scatter"):
        mode = "lines+markers" if kind == "line" else "markers"
        for i, s in enumerate(spec["series"]):
            fig.add_scatter(x=s["x"], y=s["y"], mode=mode, name=s["name"],
                            marker=dict(color=PALETTE[i % len(PALETTE)]))
    else:
        x = np.linspace(spec["x_range"][0], spec["x_range"][1], 600)
        for i, f in enumerate(spec["functions"]):
            y = safe_eval(f["expr"], x)
            fig.add_scatter(x=x.tolist(), y=[None if np.isnan(v) else float(v) for v in y],
                            mode="lines", name=f["name"], line=dict(color=PALETTE[i % len(PALETTE)], width=2))

    fig.update_layout(
        title=spec.get("title") or None,
        plot_bgcolor="white", paper_bgcolor="white", font_family="Inter",
        showlegend=kind != "bar" and (kind == "pie" or len(fig.data) > 1),
        margin=dict(l=40, r=20, t=60 if spec.get("title") else 20, b=40),
    )
    if kind != "pie":
        fig.update_xaxes(title=spec.get("x_label") or None, showgrid=True, gridcolor="#E5E4DE", zeroline=True)
        fig.update_yaxes(title=spec.get("y_label") or None, showgrid=True, gridcolor="#E5E4DE", zeroline=True)
    return fig


def render_visual(spec, key=None):
    """Draw a saved or freshly made visual in the Streamlit app."""
    import pandas as pd
    import streamlit as st

    spec = validate_spec(spec)
    if spec["type"] == "table":
        st.table(pd.DataFrame(spec["rows"], columns=spec["columns"]))
    elif spec["type"] != "none":
        st.plotly_chart(build_figure(spec), use_container_width=True, key=key)


# ------------------------------------------------------------ generation

def _build_context(question, vectorstore, summary, history):
    """Vague requests ("show me suitable plots") don't name the topic, so also
    search with the previous question and include the overview and last answer."""
    retriever = get_retriever(vectorstore, k=6)
    queries = [question]
    earlier = [m["content"] for m in history if m["role"] == "user" and not wants_chart(m["content"])]
    if earlier:
        queries.append(earlier[-1])

    seen, parts = set(), []
    for q in queries:
        for doc in retriever.invoke(q):
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                parts.append(f"[Page {doc.metadata.get('page', '?')}]\n{doc.page_content}")

    extras = []
    if summary:
        extras.append("Document overview:\n" + str(summary)[:2000])
    last_answer = next((m["content"] for m in reversed(history)
                        if m["role"] == "assistant" and not m.get("chart_data")), "")
    if last_answer:
        extras.append("Previous answer in this chat:\n" + last_answer[:3000])
    return "\n\n".join(parts + extras)


def _extract_json(raw):
    cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(cleaned[start:end + 1])
    except json.JSONDecodeError:
        return None


def generate_visual(question, vectorstore, summary=None, history=()):
    """Return a validated spec. spec["type"] == "none" means no visual was possible."""
    context = _build_context(question, vectorstore, summary, history)
    prompt = VISUAL_PROMPT.replace("{question}", question).replace("{context}", context)
    try:
        raw = as_text(get_llm(temperature=0).invoke(prompt).content)
    except Exception as e:
        print(f"Visual generation failed: {e}")
        return _none("I couldn't create the visual just now because the model request failed. Please try again.")

    obj = _extract_json(raw)
    if obj is None:
        return _none("I couldn't produce a usable chart for that request. Try asking for a specific one, "
                     "for example \"plot the first three wavefunctions\".")
    spec = validate_spec(obj)
    if spec["type"] == "none" and not spec["explanation"]:
        spec["explanation"] = "I couldn't find anything in the document that suits a chart."
    return spec
