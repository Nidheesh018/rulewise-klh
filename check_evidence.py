"""Replay saved AI text through the evidence supplement without contacting a provider."""

import json
from pathlib import Path
from evaluate import EXPECTED
from rag_engine import supporting_conditions
from pdf_processor import PDF, extract
from hybrid_retriever import Search


def replay():
    search = Search(extract(PDF.read_bytes()))
    records = json.loads(Path(__file__).with_name("live-report.json").read_text())
    for record, (expected, phrases) in zip(records, EXPECTED):
        q = record["question"]
        rows = search.retrieve(q)
        evidence = list(record["evidence"])
        if record["mode"] == "AI synthesis":
            for item in supporting_conditions(q, rows, evidence.copy()):
                page, heading, _ = rows[item["source"]]
                evidence.append(
                    dict(page=page, section=heading, text=item["text"], condition=True)
                )
        pages = {e["page"] for e in evidence}
        text = " ".join(e["text"] for e in evidence).lower()
        yield dict(
            question=q,
            mode=record["mode"],
            evidence=evidence,
            pages=sorted(pages),
            citations=set(expected) <= pages,
            coverage=all(w in text for w in phrases.split("|")),
        )


if __name__ == "__main__":
    results = list(replay())
    Path("replay-report.json").write_text(json.dumps(results, indent=2))
    for i, r in enumerate(results, 1):
        print(i, r["mode"], r["citations"], r["coverage"])
