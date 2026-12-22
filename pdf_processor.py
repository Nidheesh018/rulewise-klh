from pathlib import Path
import pymupdf
import re

PDF = Path(__file__).parent / "data/KLH_Document.pdf"
# Image tables transcribed from the original, keyed to physical pages.
BANDS = [
    (90, 100, "O", 10),
    (80, 89, "A+", 9),
    (70, 79, "A", 8),
    (60, 69, "B+", 7),
    (50, 59, "B", 6),
    (46, 49, "C", 5),
    (40, 45, "P", 4),
    (0, 39, "F", 0),
]
TABLE = "\n".join(f"{a}–{b}% | grade {g} | grade point {n}" for a, b, g, n in BANDS)
TABLE += """
Absent AB 0
Relative grading (m = mean, s = standard deviation)
O 10 ≥90 and ≥m+1.5s
A+ 9 [m+0.5s,m+1.5s)
A 8 [m,m+0.5s)
B+ 7 [m-0.5s,m)
B 6 [m-s,m-0.5s)
C 5 [m-1.25s,m-s)
P 4 [m-1.5s,m-1.25s) or ≥40
F 0 <m-1.5s or ≤39
AB 0 Absent"""


def extract(data):
    if data != PDF.read_bytes():
        raise ValueError("Only the original KLH_Document.pdf is supported.")
    rows = []
    title = "Program objectives"
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            p = page.number + 1
            body = ""

            def flush():
                if body.strip():
                    rows.append((p, title, body.strip()))

            for block in page.get_text("dict", flags=0)["blocks"]:
                if block["bbox"][1] < 43 or block["bbox"][1] > 798:
                    continue
                for line in block.get("lines", []):
                    spans = line["spans"]
                    t = "".join(s["text"] for s in spans).strip()
                    if not t or t == "•":
                        continue
                    if spans[0]["color"] == 16729344:
                        flush()
                        title, body = t, ""
                    else:
                        if len(body) > 950 and body.rstrip().endswith((".", ":")):
                            flush()
                            body = ""
                        body += t + "\n"
            flush()
            if p == 15:
                rows.append(
                    (p, "Grading Process · Absolute and relative grading", TABLE)
                )
            if p == 4:
                rows.append(
                    (
                        p,
                        "Program add-ons · degree matrix",
                        "B.Tech options: no major flexibility, Honors, Honors through Research, Innovation or Experiential Learning. Each column supports no add-on, Specialization, Minor or Second Major (Double Major).",
                    )
                )
    return rows
