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
MAX_VISUALS_PER_REPLY = 4
MAX_TABLE_POINTS = 25
MAX_CONTEXT_CHARS = 28000
# Extra searches that pull in tables and figures even when the request does not name a topic.
DATA_QUERIES = ["table of yearly values with growth rate", "share in percent by category", "forecast and trend data"]

VISUAL_PROMPT = """You create visuals for the user from the document context below.

User request: {question}

Return ONE JSON object: {"visuals": [ ...1 to 4 visuals... ], "explanation": "..."}
Use several visuals only when the request has several parts (for example "plot it and make a table") or is broad (for example "plot the different parts of the report"); otherwise return exactly one. A separate step writes any long written explanation, so keep every "explanation" to 1-2 sentences.

Each visual has a "type":
- "bar": compare values across categories or years (use "data": [{"label": ..., "value": ...}])
- "line": a trend over x (use "series": [{"name": ..., "x": [...], "y": [...]}]); x can be numbers or labels such as years like "2009-10"
- "scatter": the relationship between two numeric variables (use "series" with numeric x)
- "pie": parts of a whole (use "data")
- "function": formulas from the context (use "functions" and "x_range")
- "function_table": a table of computed values of formulas (use "functions" and "x_values", the x values to tabulate)
- "table": a comparison copied from the document (use "columns" and "rows")
- "none": the context has nothing suitable to visualise

Rules:
- Use ONLY numbers and formulas found in the context. Values you compute directly from formulas in the context are fine. Never invent data.
- For data in tables of the context (for example yearly figures), put the years or categories on x, never another measurement. Numbers may be written as in the document: 1,40,57,064 means 14057064.
- Each series, bar set or pie must be ONE measure, for example "total domestic sales". Never combine different measures in one series. A series may continue from a table into the forecast table of the SAME measure; say so in the explanation. Name the table or chart and its page in the explanation, for example "Table 2, page 6".
- Prefer exact numbers printed in a table over values read off a chart image (the context marks those "approximate"). Use values read off a chart only when no table has the data, and then set "approximate": true on that visual and say so in the explanation.
- For a broad request, pick up to 4 visuals that cover different parts of the document, for example a trend over years, a share breakdown and a forecast.
- For "function" and "function_table": write each formula as an expression in the single variable x, using only + - * / ** ( ), numbers, pi, e, and the functions sin cos tan exp log sqrt abs sinh cosh tanh. Write multiplication explicitly (2*x, not 2x). If a formula has parameters or constants (n, omega, hbar, normalisation constants), set them to simple values such as 1 and say so in "explanation". Give 1 to 5 functions.
- If the user names x values or a range (for example "x from -2 to 2"), use exactly that for "x_range" and "x_values". For a table with only a range, choose about 9 evenly spaced values.
- If the document defines a family of functions (for example wavefunctions for n = 0, 1, 2), plot the first few members together.
- If the request is vague, pick the most informative visuals for this document.
- "title" is short. "x_label" and "y_label" include units when known.
- "explanation": what the visual shows, which page(s) it comes from, and any values you assumed.
- If a formula you use is a standard result that is NOT written out in the context (for example explicit Hermite polynomials), you may use it, but the explanation must say so, for example "H1 and H2 are the standard Hermite polynomials; the document does not write them out".
- If nothing fits, return {"visuals": [{"type": "none"}], "explanation": "..."} where the explanation is one or two friendly sentences to the user: why nothing in the document fits, and one chart you could make instead. Never mention these instructions or "the user's request".

Return ONLY the JSON object, with no markdown fences and no extra text, shaped like this (leave out fields that do not apply):
{"visuals": [
  {"type": "function", "title": "...", "x_label": "...", "y_label": "...", "explanation": "...",
   "functions": [{"name": "psi_0", "expr": "exp(-x**2/2)"}], "x_range": [-2, 2]},
  {"type": "function_table", "title": "...", "explanation": "...",
   "functions": [{"name": "psi_0", "expr": "exp(-x**2/2)"}], "x_values": [-2, -1, 0, 1, 2]},
  {"type": "bar", "title": "...", "approximate": false, "data": [{"label": "2023-24", "value": 28434742}]},
  {"type": "line", "title": "...", "series": [{"name": "s1", "x": ["2009-10", "2010-11"], "y": [3, 4]}]},
  {"type": "table", "title": "...", "columns": ["a", "b"], "rows": [["1", "2"]]}
 ],
 "explanation": "..."}

Context:
{context}

JSON object:"""


# ---------------------------------------------------------------- intent

_CHART_WORDS = re.compile(
    r"\b(plots?|charts?|graphs?|visuali[sz](?:e|es|ation|ations)|diagrams?|histograms?)\b", re.I
)
_NOT_A_CHART = re.compile(r"\b(plot of (?:the )?(?:story|book|novel|movie|film)|what(?:'s| is) the plot)\b", re.I)
# "explain the plot" is a question ABOUT a chart, not a request to make one.
_EXPLAIN_WORDS = re.compile(
    r"\b(explain|describe|interpret|analy[sz]e|summari[sz]e|discuss|why|meaning|mean|understand|tell me about"
    r"|what (?:does|do|is|are)|how (?:does|do|is|are))\b", re.I
)
_MAKE_WORDS = re.compile(
    r"\b(show (?:me|us|a|an|the|some)|draw|create|make|generate|display|produce|build|visuali[sz]e|give me"
    r"|(?:plot|chart|graph) (?:the|a|an|me|it|this|these|those|some))\b"
    r"|\bwith (?:a |an )?(?:graph|plot|chart|diagram|visual)", re.I
)


def wants_chart(question):
    if not _CHART_WORDS.search(question) or _NOT_A_CHART.search(question):
        return False
    if _EXPLAIN_WORDS.search(question) and not _MAKE_WORDS.search(question):
        return False
    return True


_EXPLAIN_REQUEST = re.compile(
    r"\b(explain|describe|interpret|analy[sz]e|discuss|elaborate|walk me through|in detail|in depth)\b", re.I
)


def wants_explanation(question):
    """True when the user also wants a written explanation, not just a visual."""
    return bool(_EXPLAIN_REQUEST.search(question))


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
    return {"type": "none", "title": "", "x_label": "", "y_label": "", "explanation": reason, "approximate": False}


def _num(value):
    if isinstance(value, str):
        value = value.replace(",", "").replace("%", "").replace("\u2212", "-").strip()
    if isinstance(value, bool):
        return None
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


def _clean_text(value):
    """The model writes maths with * and _, which Streamlit would turn into bold and italics."""
    text = str(value)[:800]
    if "$" in text:  # real LaTeX: leave it alone
        return text
    return re.sub(r"(?<!\\)_", r"\\_", text.replace("**", "^").replace("*", "\u00d7"))


_TYPES = ("bar", "line", "scatter", "pie", "function", "function_table", "table", "bundle", "none")
_TYPE_ALIASES = {
    "functions": "function", "function plot": "function", "function_plot": "function", "curve": "function",
    "curves": "function", "formula": "function", "formulas": "function", "equation": "function",
    "equations": "function", "bars": "bar", "bar chart": "bar", "barchart": "bar", "bar_chart": "bar",
    "histogram": "bar", "lines": "line", "line chart": "line", "linechart": "line", "line_chart": "line",
    "line plot": "line", "scatter plot": "scatter", "scatterplot": "scatter", "scatter_plot": "scatter",
    "points": "scatter", "pie chart": "pie", "piechart": "pie", "pie_chart": "pie", "tables": "table",
    "function table": "function_table", "values table": "function_table", "table of values": "function_table",
    "visuals": "bundle", "multiple": "bundle", "multi": "bundle", "null": "none", "no visual": "none",
}


def _normalise_kind(obj):
    """Accept the model's spelling variations ("functions", "bar chart") and infer a missing type."""
    kind = str(obj.get("type", "")).strip().lower()
    kind = _TYPE_ALIASES.get(kind, kind)
    if isinstance(obj.get("visuals"), list) and obj["visuals"] and kind in ("", "bundle"):
        return "bundle"
    if kind in _TYPES:
        return kind
    for key, guess in (("visuals", "bundle"), ("functions", "function"), ("series", "line"),
                       ("rows", "table"), ("data", "bar")):
        if obj.get(key):
            return guess
    return kind or "none"


def _parse_functions(obj, x_range, problems):
    """Keep the formulas that the safe evaluator can compute; explain why the others were dropped."""
    probe = np.linspace(x_range[0], x_range[1], 25)
    functions = []
    for f in obj.get("functions") or []:
        if not isinstance(f, dict):
            continue
        try:
            y = safe_eval(f.get("expr"), probe)
        except (ValueError, SyntaxError, TypeError, RecursionError) as e:
            problems.append(f"formula '{f.get('expr')}' cannot be evaluated ({e}); write it with only x, pi, e, "
                            "numbers, + - * / ** and sin cos tan exp log sqrt abs sinh cosh tanh")
            continue
        if np.isfinite(y).sum() >= 2:
            functions.append({"name": str(f.get("name") or f["expr"])[:60], "expr": f["expr"].strip()})
        else:
            problems.append(f"formula '{f['expr']}' gives no finite values for x from {x_range[0]:g} to {x_range[1]:g}")
    return functions


def validate_spec(obj, problems=None):
    """Turn whatever the model (or an older saved chat) gave us into a safe, drawable spec.
    Reasons for rejecting a chart are appended to `problems` (a list) when one is given."""
    if problems is None:
        problems = []
    if isinstance(obj, list):  # charts saved by the first version of the app were bare lists
        obj = {"type": "bar", "data": obj, "explanation": ""}
    if not isinstance(obj, dict):
        return _none()

    kind = _normalise_kind(obj)
    spec = {
        "type": kind,
        "title": str(obj.get("title", ""))[:120],
        "x_label": str(obj.get("x_label", ""))[:80],
        "y_label": str(obj.get("y_label", ""))[:80],
        "explanation": _clean_text(obj.get("explanation", "")),
        "approximate": obj.get("approximate") is True or str(obj.get("approximate")).strip().lower() == "true",
    }

    if kind in ("bar", "pie"):
        data = []
        for item in obj.get("data") or []:
            if isinstance(item, dict) and "label" in item and _num(item.get("value")) is not None:
                data.append({"label": str(item["label"])[:60], "value": _num(item["value"])})
        if not data:
            problems.append("no data rows with a numeric \"value\"")
            return _none("")
        spec["data"] = data[:MAX_POINTS]

    elif kind in ("line", "scatter"):
        series = []
        for s in obj.get("series") or []:
            if not isinstance(s, dict):
                continue
            pairs = list(zip(s.get("x") or [], s.get("y") or []))
            numeric_x = all(_num(a) is not None for a, _ in pairs)  # otherwise x are labels such as "2009-10"
            cleaned = []
            for a, b in pairs:
                y_value = _num(b)
                if y_value is None:
                    continue
                if numeric_x:
                    cleaned.append((_num(a), y_value))
                elif str(a).strip():
                    cleaned.append((str(a).strip()[:30], y_value))
            cleaned = cleaned[:MAX_POINTS]
            if len(cleaned) >= 2:
                series.append({"name": str(s.get("name", ""))[:60],
                               "x": [a for a, _ in cleaned], "y": [b for _, b in cleaned]})
        if not series:
            problems.append("no series with at least 2 points that have a numeric y")
            return _none("")
        spec["series"] = series[:MAX_FUNCTIONS]

    elif kind in ("function", "function_table"):
        x_range = _x_range(obj.get("x_range"))
        functions = _parse_functions(obj, x_range, problems)
        if not functions:
            if not problems:
                problems.append("no formulas were given")
            return _none("")
        spec["functions"] = functions[:MAX_FUNCTIONS]
        spec["x_range"] = x_range
        if kind == "function_table":
            xs = [_num(v) for v in (obj.get("x_values") or [])]
            xs = [v for v in xs if v is not None and abs(v) <= 1e6][:MAX_TABLE_POINTS]
            spec["x_values"] = xs or [round(float(v), 4) for v in np.linspace(x_range[0], x_range[1], 9)]

    elif kind == "bundle":
        children = []
        for child in (obj.get("visuals") or [])[:MAX_VISUALS_PER_REPLY]:
            if not isinstance(child, dict) or _normalise_kind(child) == "bundle":
                continue
            child_problems = []
            checked = validate_spec(child, child_problems)
            if checked["type"] != "none":
                children.append(checked)
            problems.extend(child_problems)
        if not children:
            if problems:
                return _none("")
            if not obj.get("visuals"):
                problems.append("the visuals list was empty")
                return _none("")
            return _none(spec["explanation"])  # the model deliberately chose "none"
        if len(children) == 1:  # a single visual is stored as itself
            only = children[0]
            only["explanation"] = only["explanation"] or spec["explanation"]
            return only
        spec["visuals"] = children

    elif kind == "table":
        columns = [str(c)[:40] for c in (obj.get("columns") or [])][:10]
        rows = []
        for row in obj.get("rows") or []:
            if isinstance(row, (list, tuple)) and columns:
                cells = [str(c)[:80] for c in row][:len(columns)]
                rows.append(cells + [""] * (len(columns) - len(cells)))
        if not columns or not rows:
            problems.append("a table needs columns and rows")
            return _none("")
        spec["columns"] = columns
        spec["rows"] = rows[:MAX_TABLE_ROWS]

    else:
        if kind != "none":
            problems.append(f"unknown type '{kind}' (use one of: bar, line, scatter, pie, function, table, none)")
            return _none("")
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
        if kind == "line" and any(isinstance(v, str) for s in spec["series"] for v in s["x"]):
            fig.update_xaxes(type="category")
        fig.update_xaxes(title=spec.get("x_label") or None, showgrid=True, gridcolor="#E5E4DE", zeroline=True)
        fig.update_yaxes(title=spec.get("y_label") or None, showgrid=True, gridcolor="#E5E4DE", zeroline=True)
    return fig


def table_frame(spec):
    """(columns, rows) for the table-type visuals."""
    if spec["type"] == "table":
        return spec["columns"], spec["rows"]
    xs = np.array(spec["x_values"], dtype=float)
    columns = ["x"] + [f["name"] for f in spec["functions"]]
    values = [safe_eval(f["expr"], xs) for f in spec["functions"]]
    rows = [[f"{x:g}"] + ["n/a" if np.isnan(v[i]) else f"{v[i] + 0.0:.4g}" for v in values]
            for i, x in enumerate(xs)]
    return columns, rows


def _show_data(spec):
    """The numbers (or formulas) behind a chart, so the user can check them against the document."""
    import pandas as pd
    import streamlit as st

    kind = spec["type"]
    if kind in ("bar", "pie"):
        st.dataframe(pd.DataFrame(spec["data"]), hide_index=True, use_container_width=True)
    elif kind in ("line", "scatter"):
        rows = [{"series": s["name"], "x": x, "y": y} for s in spec["series"] for x, y in zip(s["x"], s["y"])]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    elif kind == "function":
        st.write(f"Formulas drawn, for x from {spec['x_range'][0]:g} to {spec['x_range'][1]:g}:")
        for f in spec["functions"]:
            st.code(f"{f['name']} = {f['expr']}", language=None)


def _render_one(spec, key, caption):
    import pandas as pd
    import streamlit as st

    if spec["type"] in ("table", "function_table"):
        if spec["title"]:
            st.caption(spec["title"])
        columns, rows = table_frame(spec)
        st.table(pd.DataFrame(rows, columns=columns))
    elif spec["type"] != "none":
        st.plotly_chart(build_figure(spec), use_container_width=True, key=key)
        if spec.get("approximate"):
            st.caption("Approximate values: read off a chart image in the document, not exact figures.")
        with st.expander("Show the data behind this chart"):
            _show_data(spec)
    if caption and spec["explanation"]:
        st.caption(spec["explanation"])


def render_visual(spec, key=None):
    """Draw a saved or freshly made visual (or a bundle of them) in the Streamlit app."""
    spec = validate_spec(spec)
    if spec["type"] == "bundle":
        for i, child in enumerate(spec["visuals"]):
            _render_one(child, f"{key}_{i}" if key else None, caption=True)
    else:
        _render_one(spec, key, caption=False)


def _function_notes(spec):
    """Values the app computed for each curve, so the chat can quote them instead of guessing."""
    lo, hi = spec["x_range"]
    xs = np.linspace(lo, hi, 601)
    marks = [lo, lo / 2, 0.0, hi / 2, hi] if lo < 0 < hi else list(np.linspace(lo, hi, 5))
    lines = []
    for f in spec["functions"]:
        try:
            ys = safe_eval(f["expr"], xs)
            at = safe_eval(f["expr"], np.array(marks, dtype=float))
        except (ValueError, SyntaxError, TypeError, RecursionError):
            continue
        if not np.isfinite(ys).any():
            continue
        i_max, i_min = int(np.nanargmax(ys)), int(np.nanargmin(ys))
        points = ", ".join(f"x={m:g}: {a + 0.0:.3g}" for m, a in zip(marks, at) if np.isfinite(a))
        lines.append(f"- {f['name']} = {f['expr']} | values: {points} | "
                     f"max {ys[i_max] + 0.0:.3g} at x={xs[i_max]:.2g}, min {ys[i_min] + 0.0:.3g} at x={xs[i_min]:.2g}")
    return lines


def _describe_one(spec):
    kind = spec["type"]
    head = f"A {kind} visual titled '{spec['title'] or 'untitled'}' was drawn by this app and shown to the user."
    if spec["explanation"]:
        head += f" Note shown with it: {spec['explanation']}"
    if spec.get("approximate"):
        head += " The values are approximate (read off a chart image), not exact figures."
    if kind == "function":
        body = [f"x runs from {spec['x_range'][0]:g} to {spec['x_range'][1]:g}. Values below were computed by the app:"]
        body += _function_notes(spec)
    elif kind in ("function_table", "table"):
        columns, rows = table_frame(spec)
        body = ["Columns: " + ", ".join(columns)]
        body += ["; ".join(f"{c}={v}" for c, v in zip(columns, row)) for row in rows[:25]]
    elif kind in ("bar", "pie"):
        body = ["Values: " + "; ".join(f"{d['label']} = {d['value']:g}" for d in spec["data"][:20])]
    else:
        body = ["Series: " + "; ".join(f"{x['name'] or 'series'} ({len(x['x'])} points)" for x in spec["series"])]
    return "\n".join([head] + body)


def describe_visual(spec):
    """Text description of what was drawn, so the chat can explain it later ("what does the graph show at x=0?")."""
    spec = validate_spec(spec)
    if spec["type"] == "none":
        return ""
    if spec["type"] != "bundle":
        return _describe_one(spec)
    parts = [f"{i}. {_describe_one(child)}" for i, child in enumerate(spec["visuals"], 1)]
    head = f"{len(parts)} visuals were drawn by this app and shown to the user."
    if spec["explanation"]:
        head += f" Overall note: {spec['explanation']}"
    return "\n".join([head] + parts)


# ------------------------------------------------------------ generation

def _build_context(question, vectorstore, summary, history):
    """Vague requests ("plot the different parts of the report") do not name a topic, so also search
    with the previous question and with generic data queries, and include the overview and last answer."""
    main, extra = get_retriever(vectorstore, k=10), get_retriever(vectorstore, k=4)
    searches = [(main, question)]
    earlier = [m["content"] for m in history if m["role"] == "user" and not wants_chart(m["content"])]
    if earlier:
        searches.append((main, earlier[-1]))
    searches += [(extra, q) for q in DATA_QUERIES]

    seen, blocks = set(), []
    for retriever, q in searches:
        for doc in retriever.invoke(q):
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                blocks.append(f"[Page {doc.metadata.get('page', '?')}]\n{doc.page_content}")

    if summary:
        blocks.append("Document overview:\n" + str(summary)[:2000])
    last_answer = next((m["content"] for m in reversed(history)
                        if m["role"] == "assistant" and not m.get("chart_data")), "")
    if last_answer:
        blocks.append("Previous answer in this chat:\n" + last_answer[:3000])

    context, used = [], 0
    for block in blocks:
        if used + len(block) <= MAX_CONTEXT_CHARS:
            context.append(block)
            used += len(block)
    return "\n\n".join(context)


def _extract_json(raw):
    """Find the JSON object in the model's reply, repairing the usual small slips
    (text around it, trailing commas, LaTeX backslashes such as \\xi)."""
    cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        return None
    text = cleaned[start:end + 1]
    no_trailing_commas = re.sub(r",\s*([}\]])", r"\1", text)
    fixed_backslashes = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", no_trailing_commas)
    for candidate in (text, no_trailing_commas, fixed_backslashes):
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def generate_visual(question, vectorstore, summary=None, history=()):
    """Return a validated spec. spec["type"] == "none" means no visual was possible.
    If the model's first attempt cannot be drawn, it gets one more try with the reasons."""
    context = _build_context(question, vectorstore, summary, history)
    prompt = VISUAL_PROMPT.replace("{question}", question).replace("{context}", context)
    attempt_prompt = prompt

    for attempt in (1, 2):
        try:
            raw = as_text(get_llm(temperature=0).invoke(attempt_prompt).content)
        except Exception as e:
            print(f"Visual generation failed: {e}")
            return _none("I couldn't create the visual just now because the model request failed. Please try again.")

        problems = []
        obj = _extract_json(raw)
        if obj is None:
            problems.append("the reply was not a single valid JSON object (reply with the JSON object only, starting with { and ending with })")
            print("Model reply began:", raw[:300].replace("\n", " "))
            spec = None
        else:
            spec = validate_spec(obj, problems)

        if spec is not None and spec["type"] != "none":
            if problems:
                print(f"Some visuals were dropped: {'; '.join(problems)}")
            if not spec["explanation"]:
                spec["explanation"] = "Here is what I made from the document."
            return spec
        if spec is not None and not problems:  # the model deliberately chose "none"
            if not spec["explanation"]:
                spec["explanation"] = "I couldn't find anything in the document that suits a chart."
            return spec

        print(f"Visual attempt {attempt} rejected: {'; '.join(problems)}")
        attempt_prompt = (prompt + "\n\nYour previous reply could not be drawn because: " + "; ".join(problems)
                          + ".\nFix this and return ONLY the corrected JSON object.")

    return _none("I couldn't draw that chart because the formulas or data weren't in a form I can plot. "
                 "Try a more specific request, for example \"plot the first three wavefunctions for x from -3 to 3\".")
