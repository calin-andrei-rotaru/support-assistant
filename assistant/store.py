"""Tickets and decisions in SQLite."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
  id INTEGER PRIMARY KEY,
  requester TEXT NOT NULL, subject TEXT NOT NULL, body TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'approved', 'taken_over')),
  draft TEXT, final_reply TEXT, decided_at TEXT,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
)"""


class Store:
    def __init__(self, path: Path, samples: Path | None = None):
        self.path = path
        with closing(self._connect()) as db, db:
            db.execute(SCHEMA)
            if samples and not db.execute("SELECT 1 FROM tickets LIMIT 1").fetchone():
                db.executemany("INSERT INTO tickets (requester, subject, body) VALUES (:requester, :subject, :body)",
                               json.loads(samples.read_text(encoding="utf-8")))

    def _connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def _ticket(row) -> dict:
        return dict(row) | {"draft": json.loads(row["draft"]) if row["draft"] else None}

    def all(self) -> list[dict]:
        with closing(self._connect()) as db:
            return [self._ticket(r) for r in db.execute("SELECT * FROM tickets ORDER BY id")]

    def get(self, ticket_id: int) -> dict | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
        return self._ticket(row) if row else None

    def add(self, requester: str, subject: str, body: str) -> int:
        with closing(self._connect()) as db, db:
            return db.execute("INSERT INTO tickets (requester, subject, body) VALUES (?, ?, ?)",
                              (requester, subject, body)).lastrowid

    # Both updates only touch open tickets, so a slow draft cannot overwrite a decision.
    def save_draft(self, ticket_id: int, draft_json: str) -> bool:
        with closing(self._connect()) as db, db:
            return db.execute("UPDATE tickets SET draft = ? WHERE id = ? AND status = 'open'",
                              (draft_json, ticket_id)).rowcount == 1

    def decide(self, ticket_id: int, status: str, reply: str | None) -> bool:
        with closing(self._connect()) as db, db:
            return db.execute(
                "UPDATE tickets SET status = ?, final_reply = ?, decided_at = CURRENT_TIMESTAMP "
                "WHERE id = ? AND status = 'open'", (status, reply, ticket_id)).rowcount == 1
