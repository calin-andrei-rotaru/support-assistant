import os
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, StringConstraints

from assistant.agent import agent_from_settings, draft_ticket
from assistant.knowledge import KnowledgeBase
from assistant.store import Store

ROOT = Path(__file__).parent
kb = KnowledgeBase.load(ROOT / "data" / "knowledge.json")
store = Store(Path(os.environ.get("DESK_DB", ROOT / "desk.db")), ROOT / "data" / "sample_tickets.json")
agent = agent_from_settings(kb)
app = FastAPI(title="Support Assistant")


def text(limit: int, minimum: int = 1):
    return StringConstraints(strip_whitespace=True, min_length=minimum, max_length=limit)


class NewTicket(BaseModel):
    requester: Annotated[str, text(100)]
    subject: Annotated[str, text(200)]
    body: Annotated[str, text(5000)]


class DecisionIn(BaseModel):
    action: Literal["approve", "take_over"]
    reply: Annotated[str, text(5000, 0)] = ""


def find(ticket_id: int) -> dict:
    ticket = store.get(ticket_id)
    if not ticket:
        raise HTTPException(404, "Ticket not found.")
    return ticket


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/tickets")
def tickets():
    return store.all()


@app.post("/api/tickets", status_code=201)
def create(ticket: NewTicket):
    return find(store.add(ticket.requester, ticket.subject, ticket.body))


@app.post("/api/tickets/{ticket_id}/draft")
def draft(ticket_id: int):
    ticket = find(ticket_id)
    if ticket["status"] != "open":
        raise HTTPException(409, "This ticket is already closed.")
    result = draft_ticket(kb, ticket["subject"], ticket["body"], agent)
    if not store.save_draft(ticket_id, result.model_dump_json()):
        raise HTTPException(409, "This ticket was closed while the draft was being written.")
    return find(ticket_id)


@app.post("/api/tickets/{ticket_id}/decision")
def decide(ticket_id: int, decision: DecisionIn):
    find(ticket_id)
    approve = decision.action == "approve"
    if approve and not decision.reply:
        raise HTTPException(422, "Write a reply before approving.")
    if not store.decide(ticket_id, "approved" if approve else "taken_over", decision.reply if approve else None):
        raise HTTPException(409, "This ticket is already closed.")
    return find(ticket_id)


@app.get("/api/documents/{document_id}")
def document(document_id: str):
    found = kb.documents.get(document_id)
    if not found:
        raise HTTPException(404, "Document not found.")
    return found
