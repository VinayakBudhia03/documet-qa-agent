"""Evaluation harness: ask the real app questions with known answers and score what it says.

It uses the same code as the chat (DocChat for answers, generate_visual for charts), so the score
describes the app a user actually gets. Each document is indexed fresh, tested, then its index is deleted.

    python -m src.eval                      # all documents found in tests/docs
    python -m src.eval --only acme          # just one document
    python -m src.eval --no-vision          # faster: skip reading PDF pages as images
    python -m src.eval --docs path/to/docs  # use another folder
"""
import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path

from src.ingest import load_and_split
from src.chat_storage import used_collection_names
from src.rag_chain import DocChat, build_vectorstore, cleanup_indexes, delete_vectorstore
from src.visuals import generate_visual

DEFAULT_DOCS = Path("tests/docs")  # the test documents; see tests/docs/ANSWER_KEY.md
DEFAULT_SUITE = Path("tests/suite.json")
RESULTS_DIR = Path("tests/results")


# Many ways to say "the document does not contain this". A "not_in_document" case passes with any of them.
ABSENCE_PHRASES = [
    "not mention", "no mention", "not mentioned", "not provided", "not stated", "not specif", "no information",
    "not available", "does not say", "doesn't say", "does not contain", "doesn't contain", "doesn't mention",
    "does not include", "doesn't include", "nothing about", "not covered", "no details", "does not provide",
    "doesn't provide", "no data", "cannot find", "can't find", "not found in", "isn't mentioned", "isn't stated",
]


def normalise(text):
    """Lower-case and drop commas and the rupee sign, so 53,47,315 matches 5347315."""
    return re.sub(r"\s+", " ", str(text).lower().replace("\u20b9", " ").replace(",", ""))


def check_answer(answer, case):
    """A case lists text the answer must contain ("all"), text of which at least one must appear ("any"),
    and text it must not contain ("none")."""
    text, problems = normalise(answer), []
    if case.get("category") == "not_in_document":
        said_absent = any(p in text for p in ABSENCE_PHRASES) or any(normalise(t) in text for t in case.get("any", []))
        return said_absent, [] if said_absent else ["did not say the information is missing from the document"]
    for token in case.get("all", []):
        if normalise(token) not in text:
            problems.append(f"missing '{token}'")
    if case.get("any") and not any(normalise(t) in text for t in case["any"]):
        problems.append("none of " + ", ".join(f"'{t}'" for t in case["any"]))
    for token in case.get("none", []):
        if normalise(token) in text:
            problems.append(f"should not contain '{token}'")
    return not problems, problems


def _visuals(spec):
    return spec["visuals"] if spec.get("type") == "bundle" else [spec]


def spec_numbers(spec):
    numbers = []

    def as_number(value):
        try:
            return float(str(value).replace(",", "").replace("%", ""))
        except ValueError:
            return None

    for visual in _visuals(spec):
        numbers += [d["value"] for d in visual.get("data", [])]
        for series in visual.get("series", []):
            numbers += series["y"]
        for row in visual.get("rows", []):
            numbers += [n for n in map(as_number, row) if n is not None]
    return numbers


def check_chart(spec, case):
    """A chart case lists numbers that must appear in the chart's data (within a tolerance), and
    optionally whether the chart must be flagged as approximate."""
    if spec.get("type") == "none":
        return False, ["no chart was made: " + spec.get("explanation", "")[:120]]
    problems, numbers = [], spec_numbers(spec)
    numbers += [n * 100 for n in numbers if 0 < abs(n) <= 1]  # a rate may be shown as 0.63 or as 63%
    tolerance = case.get("tolerance", 0.005)
    for wanted in case.get("values", []):
        if not any(abs(n - wanted) <= tolerance * abs(wanted) for n in numbers):
            problems.append(f"value {wanted:g} not found in the chart data")
    if case.get("approximate") and not any(v.get("approximate") for v in _visuals(spec)):
        problems.append("chart should be flagged as approximate")
    return not problems, problems


def run_document(entry, docs_dir, use_vision):
    path = Path(docs_dir) / entry["file"]
    if not path.exists():
        print(f"- {entry['file']}: not found in {docs_dir}, skipped" + (" (optional)" if entry.get("optional") else ""))
        return None
    print(f"\n== {entry['file']} ({len(entry['cases'])} cases)")
    chunks = load_and_split(str(path), use_ocr=use_vision and entry.get("vision", True))
    vectorstore, collection = build_vectorstore(chunks)
    results = []
    try:
        for case in entry["cases"]:
            is_chart = case.get("kind") == "chart"
            try:
                if is_chart:
                    spec = generate_visual(case["question"], vectorstore, "", [])
                    passed, problems = check_chart(spec, case)
                    shown = json.dumps(spec, ensure_ascii=False)[:400]
                else:
                    shown = DocChat(vectorstore).invoke({"question": case["question"]})["answer"]
                    passed, problems = check_answer(shown, case)
            except Exception as e:  # an API error counts as a failure but does not stop the run
                passed, problems, shown = False, [f"error: {e}"], ""
            category = case.get("category", "chart" if is_chart else "factual")
            results.append({"file": entry["file"], "category": category, "question": case["question"],
                            "passed": passed, "problems": problems, "answer": shown})
            print(f"  {'PASS' if passed else 'FAIL'}  [{category}] {case['question'][:70]}")
            time.sleep(1)
    finally:
        delete_vectorstore(collection)
    return results


def summarise(results):
    def rate(rows):
        return f"{sum(r['passed'] for r in rows)}/{len(rows)} ({sum(r['passed'] for r in rows) / len(rows):.0%})"

    print("\n" + "=" * 60)
    print("Overall:", rate(results))
    for key, label in (("category", "By type"), ("file", "By document")):
        print(f"\n{label}:")
        for name in sorted({r[key] for r in results}):
            print(f"  {name:28s}", rate([r for r in results if r[key] == name]))
    failed = [r for r in results if not r["passed"]]
    if failed:
        print(f"\nFAILED ({len(failed)}), paste these to see what to improve:")
        for r in failed:
            print(f"- [{r['file']}] {r['question']}\n    why: {'; '.join(r['problems'])}\n    got: {r['answer'][:220]!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--docs", default=str(DEFAULT_DOCS), help="folder that holds the test documents")
    parser.add_argument("--suite", default=str(DEFAULT_SUITE), help="JSON file with the questions and expected answers")
    parser.add_argument("--only", help="run only documents whose file name contains this text")
    parser.add_argument("--no-vision", action="store_true", help="skip AI vision reading of PDF pages (faster)")
    args = parser.parse_args()

    suite = json.loads(Path(args.suite).read_text(encoding="utf-8"))
    if args.only:
        suite = [d for d in suite if args.only.lower() in d["file"].lower()]
    results = []
    for entry in suite:
        results += run_document(entry, args.docs, use_vision=not args.no_vision) or []
    if not results:
        print("\nNothing was tested. Check the --docs folder.")
        return
    summarise(results)
    try:  # remove indexes Windows could not delete while this ran (never touches a saved chat's index)
        removed = cleanup_indexes(used_collection_names(), min_age_seconds=0)
        print(f"\nCleaned up {removed[0]} index(es) and {removed[1]} folder(s) left behind by the test run.")
    except Exception as e:
        print(f"\nIndex cleanup skipped: {e}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"eval_{datetime.now():%Y%m%d_%H%M}.json"
    out.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nFull results saved to {out}")


if __name__ == "__main__":
    main()
