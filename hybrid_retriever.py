import re
from collections import Counter
from math import log
import numpy as np


def tokens(text):
    words = re.findall(
        "[a-z0-9]+", text.lower().replace("unauthorised", "unauthorized")
    )
    return [
        w.removesuffix("s")
        for w in words
        if w
        not in "a an and or is the for of to in my i on with can when who does will what how are do it at about from get have which me be if need needed this that there tell".split()
    ]


# Expand concepts, never answers or page IDs.
FACETS = {
    "attendance": [
        "minimum attendance promotion",
        "attendance based marks condonation",
    ],
    "medical|condon": [
        "medical emergencies documentation marginal",
        "summer condonation",
    ],
    "engineering|marks split|pass.*course": [
        "college engineering minimum requirement pass percent",
        "pass component summative assessment",
    ],
    "grading|grade point|letter grade": [
        "absolute grading grade point",
        "relative grading registered students",
    ],
    "distinction": [
        "award class distinction attempt",
        "supplementary option distinction",
    ],
    "betterment": ["betterment theory honors"],
    "maximum.*credit|credit limit|credit.*maximum": [
        "maximum credit load semester",
        "maximum credit load summer term",
    ],
    "minor|double major": ["minor double major additional credits"],
    "copying|impersonat|malpractice": [
        "clause copying unauthorized material",
        "penalty fine impersonator",
    ],
    "branch": ["branch transfer admission", "branch change discretion seats"],
}


class BM25:
    """Precompute Okapi term weights for the small regulation corpus."""

    def __init__(self, documents, k1=1.5, b=0.75):
        counts = [Counter(doc) for doc in documents]
        self.size = len(counts)
        lengths = np.array(list(map(len, documents)))
        if not self.size or not lengths.sum():
            raise ValueError("The document contains no searchable text.")
        norm = k1 * (1 - b + b * lengths / lengths.mean())
        df = Counter(term for doc in counts for term in doc)
        idf = {term: log((self.size - n + 0.5) / (n + 0.5)) for term, n in df.items()}
        floor = 0.25 * sum(idf.values()) / len(idf)
        self.weights = {}
        for term, weight in idf.items():
            freq = np.array([doc[term] for doc in counts])
            self.weights[term] = (floor if weight < 0 else weight) * (
                freq * (k1 + 1) / (freq + norm)
            )

    def get_scores(self, words):
        scores = np.zeros(self.size)
        for word in words:
            if word in self.weights:
                scores += self.weights[word]
        return scores


class Search:
    def __init__(self, rows, dense=False):
        self.rows = rows
        self.docs = [h + " " + t for _, h, t in rows]
        self.words = list(map(tokens, self.docs))
        self.bm = BM25(self.words)
        self.model = None
        if dense:
            import faiss
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            vectors = self.model.encode(self.docs, normalize_embeddings=True)
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)

    def retrieve(self, q):
        terms = set(tokens(q)) - {
            "where",
            "why",
            "university",
            "provide",
            "please",
            "much",
            "explain",
            "there",
            "any",
            "would",
            "could",
            "should",
            "myself",
        }
        # Ignore generic words when deciding whether the query has evidence.
        content = {t for t in terms if not t.isdigit()}
        if not content or len(content.intersection(self.bm.weights)) < len(content) / 2:
            return []
        if not terms or re.search(
            r"\b(today|tomorrow|currently|latest|current|yesterday)\b",
            q,
            re.I,
        ):
            return []
        if max(len(terms.intersection(w)) for w in self.words) < min(2, len(content)):
            return []
        facets = [
            x for key, items in FACETS.items() if re.search(key, q, re.I) for x in items
        ]
        ids = []
        for query in facets + [q]:
            words = tokens(query)
            scores = self.bm.get_scores(words)
            order = np.argsort(-scores)
            fusion = 1 / (10 + np.argsort(order))
            if self.model:
                v = self.model.encode([query], normalize_embeddings=True)
                _, idx = self.index.search(v, len(scores))
                fusion += 0.75 / (10 + np.argsort(idx[0]))
            for i in np.argsort(-fusion)[: 2 if query != q else 3]:
                if scores[i] > 0 and i not in ids:
                    ids.append(int(i))
        result = [self.rows[i] for i in ids[:10]]
        if re.search(r"how much|fee amount|cost of", q, re.I) and "fee" in terms:
            if not any(
                re.search(r"(?:\bRs\.?|\bINR|₹)\s*\d", body, re.I)
                and "fee" in body.lower()
                for _, _, body in result
            ):
                return []
        return result
