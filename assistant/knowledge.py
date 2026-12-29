"""Search over guides and past incidents, using SQLite full-text search (BM25 ranking)."""
import json
import re
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path

STOPWORDS = set("""a an and are as at be been but by can cannot could did do does for from get got had has have how i if
in is it its just me my no not of on or our please since so still that the their them then there they this to us was we
were what when which who will with would you your hi hello thanks am and de din la pe si nu mai cu un o ma mi in ce""".split())


@dataclass(frozen=True)
class Document:
    id: str
    kind: str  # guide | incident
    title: str
    category: str
    status: str  # active | retired
    body: str
    user_steps: str

    def text(self) -> str:
        steps = f"\n\nSteps for the user:\n{self.user_steps}" if self.user_steps else ""
        return f"{self.id} ({self.kind}, {self.category}): {self.title}\n\n{self.body}{steps}"


class KnowledgeBase:
    def __init__(self, documents: list[Document]):
        self.documents = {d.id: d for d in documents}
        self._lock = threading.Lock()  # one in-memory connection is shared by the web threads
        self._db = sqlite3.connect(":memory:", check_same_thread=False)
        self._db.execute(
            "CREATE VIRTUAL TABLE docs USING fts5(id UNINDEXED, title, body, "
            "tokenize = 'porter unicode61 remove_diacritics 2')"
        )
        # Retired documents stay readable by ID but must never be suggested.
        self._db.executemany("INSERT INTO docs VALUES (?, ?, ?)", [
            (d.id, d.title, f"{d.body} {d.user_steps}") for d in documents if d.status == "active"
        ])

    @classmethod
    def load(cls, path: Path) -> "KnowledgeBase":
        return cls([Document(**d) for d in json.loads(path.read_text(encoding="utf-8"))])

    def search(self, query: str, limit: int = 5) -> list[Document]:
        words = [w for w in re.findall(r"\w+", query.lower()) if w not in STOPWORDS and len(w) > 1]
        if not words:
            return []
        # Quoting each word stops user text from being read as FTS query syntax.
        match = " OR ".join(f'"{w}"' for w in dict.fromkeys(words[:60]))
        with self._lock:
            rows = self._db.execute(
                "SELECT id FROM docs WHERE docs MATCH ? ORDER BY bm25(docs, 0, 3.0, 1.0) LIMIT ?", (match, limit)
            ).fetchall()
        return [self.documents[r[0]] for r in rows]
