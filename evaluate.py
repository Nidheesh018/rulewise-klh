import json, time
from pathlib import Path
from rag_engine import answer
from pdf_processor import PDF, extract
from hybrid_retriever import Search

QUESTIONS = json.loads(Path(__file__).with_name("questions.json").read_text())
OUT = [
    "What is the university's current placement percentage?",
    "What is tomorrow's examination timetable?",
    "Who is the current university vice-chancellor?",
    "What is the hostel fee?",
]
EXPECTED = [
    ([11], "85%"),
    ([11], "10%|week|fee|zero"),
    ([12, 13], "60|40|component"),
    ([15], "70|79|8|25"),
    ([10, 17], "7.75|first attempt|minimum years|supplementary"),
    ([16], "6.75|theory|honors|best"),
    ([5, 6], "30|12"),
    ([4], "20|40"),
    ([20, 21], "1000|police|two consecutive|all subjects"),
    ([9, 10], "1%|8|third|seats"),
]


def run(search, config=None, indices=None):
    for i, q in enumerate(QUESTIONS + OUT):
        if indices is not None and i not in indices:
            continue
        start = time.perf_counter()
        items, rows, mode = answer(
            q, search, config is not None and i < len(QUESTIONS), config
        )
        pages = {rows[x["source"]][0] for x in items}
        text = " ".join(x["text"] for x in items)
        expected, words = EXPECTED[i] if i < len(EXPECTED) else ([], "")
        yield dict(
            question=q,
            mode=mode,
            evidence=[
                dict(
                    page=rows[item["source"]][0],
                    section=rows[item["source"]][1],
                    text=item["text"],
                )
                for item in items
            ],
            expected=words or "Abstain",
            pages=sorted(pages),
            retrieval=set(expected) <= {r[0] for r in rows},
            citations=set(expected) <= pages,
            coverage=all(w in text.lower() for w in words.split("|"))
            if words
            else not items,
            ms=round(1000 * (time.perf_counter() - start), 2),
            answer=text,
        )


if __name__ == "__main__":
    results = list(run(Search(extract(PDF.read_bytes()))))
    Path("report.json").write_text(json.dumps(results, indent=2))
    for i, r in enumerate(results):
        print(i + 1, r["pages"], r["coverage"], r["citations"])
        if not r["coverage"]:
            print(r["answer"][:500])
