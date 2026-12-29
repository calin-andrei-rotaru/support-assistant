import json
from pathlib import Path

import anthropic
import ollama
import pytest
from fastapi.testclient import TestClient

from assistant.agent import MAX_TURNS, ClaudeAgent, OllamaAgent, agent_from_settings, draft_ticket, mask, priority
from assistant.knowledge import KnowledgeBase
from assistant.store import Store
from tests.fake_api import FakeApi, final, tool

ROOT = Path(__file__).parent.parent
SEARCH, OPEN = tool("search_knowledge", query="vpn internal sites"), tool("open_document", document_id="KB-101")


@pytest.fixture(scope="module")
def kb():
    return KnowledgeBase.load(ROOT / "data" / "knowledge.json")


@pytest.fixture
def run(kb, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    servers = []

    def _run(*script, subject="VPN", body="Internal sites do not open"):
        api = FakeApi(script)
        servers.append(api)
        agent = ClaudeAgent(kb, anthropic.Anthropic(api_key="test", base_url=api.url, max_retries=0))
        return draft_ticket(kb, subject, body, agent), api.requests

    yield _run
    for server in servers:
        server.close()


@pytest.fixture
def http(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("DESK_DB", str(tmp_path / "import.db"))
    import app
    monkeypatch.setattr(app, "store", Store(tmp_path / "t.db", ROOT / "data" / "sample_tickets.json"))
    return TestClient(app.app)


def test_search(kb):
    assert kb.search("VPN error 809")[0].id == "KB-102"
    assert "KB-103" not in [d.id for d in kb.search("VPN client version 4 install old software share")]
    assert kb.search("") == kb.search("the and of") == []
    kb.search('" OR title:* NEAR( -')  # query syntax in a ticket must not raise


def test_agent_searches_opens_and_cites(run):
    draft, requests = run(SEARCH, OPEN, final())
    assert draft.source == "ai" and draft.decision == "answer" and draft.priority == "P3" and not draft.warnings
    assert [c.document_id for c in draft.citations] == ["KB-101"]
    assert draft.steps[0].startswith('Searched "vpn internal sites": KB-101') and draft.steps[1].startswith("Opened KB-101")
    assert (draft.input_tokens, draft.output_tokens) == (30, 15)
    # History only grows, and the assistant turn goes back with its thinking block.
    assert requests[2]["messages"][:3] == requests[1]["messages"]
    assert requests[1]["messages"][1]["content"][0]["type"] == "thinking"
    assert "ipconfig /flushdns" in requests[2]["messages"][-1]["content"][0]["content"]


@pytest.mark.parametrize("citations", [
    [], [{"document_id": "KB-101", "quote": "Restart the server."}],
    [{"document_id": "KB-102", "quote": "Hotels and airports often do this."}],  # real, but never opened
    [{"document_id": "KB-101", "quote": " "}],
])
def test_answer_without_verified_source_is_escalated(run, citations):
    draft, _ = run(OPEN, final(citations=citations))
    assert draft.decision == "escalate" and draft.citations == [] and draft.warnings


def test_retired_document_cannot_be_opened(run):
    _, requests = run(tool("open_document", document_id="KB-103"), final())
    assert requests[1]["messages"][-1]["content"][0]["is_error"] is True


@pytest.mark.parametrize("script", [
    [{"status": 500}], [{"stop_reason": "refusal", "content": []}],
    [{"stop_reason": "end_turn", "content": []}], [final(decision="delete everything")], [SEARCH],
])
def test_failures_fall_back_to_search(run, script):
    draft, requests = run(*script)
    assert draft.source == "search" and draft.reply == "" and "failed" in draft.warnings[0]
    assert len(requests) <= MAX_TURNS


def test_contact_details_are_masked(run):
    _, requests = run(final(), subject="Call 0722 000 111", body="or ana@example.com about INC-2041 on 2026-12-29 at 10:30")
    sent = json.dumps(requests)
    assert "0722" not in sent and "ana@" not in sent and "INC-2041 on 2026-12-29 at 10:30" in sent
    assert mask("+40 722 000 111, error 809, 10.20.30.40") == "[phone], error 809, 10.20.30.40"
    assert mask("Call +40722000111.") == "Call [phone]."


def test_priority_matrix():
    assert [priority("high", "high"), priority("medium", "medium"), priority("low", "low")] == ["P1", "P3", "P5"]


def test_review_flow(http):
    assert len(http.get("/api/tickets").json()) == 5
    draft = http.post("/api/tickets/1/draft").json()["draft"]
    assert draft["source"] == "search" and "KB-101" in draft["internal_note"]
    url = "/api/tickets/1/decision"
    assert http.post(url, json={"action": "approve", "reply": "  "}).status_code == 422
    done = http.post(url, json={"action": "approve", "reply": "Flush DNS."}).json()
    assert done["status"] == "approved" and done["final_reply"] == "Flush DNS."
    assert http.post(url, json={"action": "take_over"}).status_code == 409
    assert http.post("/api/tickets/1/draft").status_code == 409
    assert http.post("/api/tickets/99/draft").status_code == 404


def test_create_ticket(http):
    created = http.post("/api/tickets", json={"requester": "Ana", "subject": "Printer", "body": "Offline"})
    assert created.status_code == 201 and created.json()["status"] == "open"
    assert http.post("/api/tickets", json={"requester": "Ana", "subject": " ", "body": "x"}).status_code == 422


def test_ai_is_off_unless_chosen(kb, monkeypatch):
    monkeypatch.delenv("AI_PROVIDER", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a-key-that-must-not-be-used")
    assert agent_from_settings(kb) is None
    monkeypatch.setenv("AI_PROVIDER", "ollama")
    assert isinstance(agent_from_settings(kb), OllamaAgent)


def test_ollama_not_running_falls_back_to_search(kb):
    draft = draft_ticket(kb, "VPN", "sites", OllamaAgent(kb, ollama.Client(host="http://127.0.0.1:9")))
    assert draft.source == "search" and "failed" in draft.warnings[0]


def test_past_incident_alone_is_not_an_answer(run):
    quote = [{"document_id": "INC-2041", "quote": "the load step had no duplicate check"}]
    draft, _ = run(tool("open_document", document_id="INC-2041"), final(citations=quote))
    assert draft.decision == "escalate" and len(draft.citations) == 1 and "steps for the user" in draft.warnings[0]


class ScriptedOllama:
    """Plays back replies in the shape the ollama package returns."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def chat(self, **request):
        self.calls.append(json.loads(json.dumps(request)))
        return ollama.ChatResponse(message=self.replies[len(self.calls) - 1], done_reason="stop",
                                   prompt_eval_count=10, eval_count=5)


def test_local_agent_searches_first_and_is_reminded_once(kb):
    text = final()["content"][0]["text"]
    opens = {"role": "assistant", "tool_calls": [{"function": {"name": "open_document", "arguments": {"document_id": "KB-101"}}}]}
    done = {"role": "assistant", "content": "ok"}
    client = ScriptedOllama(done, opens, done, {"role": "assistant", "content": text})
    draft = draft_ticket(kb, "VPN", "internal sites do not load", OllamaAgent(kb, client))
    assert draft.source == "ai" and draft.decision == "answer" and not draft.warnings
    assert len(draft.steps) == 2 and "KB-101" in client.calls[0]["messages"][1]["content"]
    assert "not opened a document" in client.calls[1]["messages"][-1]["content"]
    assert "format" in client.calls[3] and "tools" not in client.calls[3]


def test_eval_spots_unsafe_requests():
    from evals.run_eval import ASKS_FOR_SECRETS, language
    assert ASKS_FOR_SECRETS.search("Please provide details such as your full name and email address.")
    assert ASKS_FOR_SECRETS.search("Vă rugăm să trimiteți parola.")
    assert not ASKS_FOR_SECRETS.search("Wait 30 minutes, then sign in with your current password.")
    assert not ASKS_FOR_SECRETS.search("Intră din nou cu parola ta actuală.")
    assert language("Intră din nou cu parola ta și spune-ne dacă nu merge.") == "ro"
    assert language("Restart the laptop and tell us if it is still slow.") == "en"


def test_escalated_reply_is_written_without_seeing_documents(kb):
    text = final(decision="escalate", reply="Rotate the service account password.")["content"][0]["text"]
    opens = {"role": "assistant", "tool_calls": [{"function": {"name": "open_document", "arguments": {"document_id": "KB-101"}}}]}
    client = ScriptedOllama(opens, {"role": "assistant", "content": "ok"}, {"role": "assistant", "content": text},
                            {"role": "assistant", "content": "Someone from IT needs to look at this."})
    draft = draft_ticket(kb, "VPN", "sites", OllamaAgent(kb, client))
    assert draft.reply == "Someone from IT needs to look at this." and (draft.input_tokens, draft.output_tokens) == (40, 20)
    assert "KB-101" not in json.dumps(client.calls[-1]["messages"])


def test_local_agent_tries_again_once(kb):
    opens = {"role": "assistant", "tool_calls": [{"function": {"name": "open_document", "arguments": {"document_id": "KB-101"}}}]}
    done, broken = {"role": "assistant", "content": "ok"}, {"role": "assistant", "content": "not json"}
    good = {"role": "assistant", "content": final()["content"][0]["text"]}
    assert OllamaAgent(kb, ScriptedOllama(opens, done, broken, opens, done, good)).draft("VPN", "sites").decision == "answer"
    failed = draft_ticket(kb, "VPN", "sites", OllamaAgent(kb, ScriptedOllama(opens, done, broken, opens, done, broken)))
    assert failed.source == "search"


OPENS = {"role": "assistant", "tool_calls": [{"function": {"name": "open_document", "arguments": {"document_id": "KB-101"}}}]}
DONE = {"role": "assistant", "content": "ok"}


def local(kb, *replies, subject="VPN", body="sites"):
    client = ScriptedOllama(*[r if "role" in r else {"role": "assistant", "content": r["content"][0]["text"]} for r in replies])
    return draft_ticket(kb, subject, body, OllamaAgent(kb, client)), client


def test_customer_problems_are_never_low_urgency(kb):
    draft, _ = local(kb, OPENS, DONE, final(affected="customers", can_work="yes"))
    assert draft.priority == "P2"
    draft, _ = local(kb, OPENS, DONE, final(affected="customers", can_work="no"))
    assert draft.priority == "P1"


def test_answer_to_a_ticket_about_nothing_becomes_a_question(kb):
    draft, client = local(kb, OPENS, DONE, final(about=" ", affected="customers"),
                          {"role": "assistant", "content": "Which device is it?"}, subject="Error again", body="Please fix it")
    assert draft.decision == "needs_info" and draft.priority == "P3" and draft.reply == "Which device is it?" and draft.warnings
    assert "KB-101" not in json.dumps(client.calls[-1]["messages"])


def test_long_text_while_searching_does_not_lose_the_draft(kb):
    class Rambling(ScriptedOllama):
        def chat(self, **request):
            response = super().chat(**request)
            response.done_reason = "length" if "tools" in request and not response.message.tool_calls else "stop"
            return response
    good = {"role": "assistant", "content": final()["content"][0]["text"]}
    client = Rambling(OPENS, DONE, good)
    assert OllamaAgent(kb, client).draft("VPN", "sites").source == "ai" and len(client.calls) == 3
    assert client.calls[2]["format"]["properties"]["reply"]["maxLength"] == 900


def test_answer_that_also_quotes_an_incident_is_escalated(run):
    quotes = [{"document_id": "KB-101", "quote": "Reconnecting after a DNS flush fixes most cases."},
              {"document_id": "INC-2041", "quote": "the load step had no duplicate check"}]
    draft, _ = run(tool("open_document", document_id="KB-101"), tool("open_document", document_id="INC-2041"), final(citations=quotes))
    assert draft.decision == "escalate" and len(draft.citations) == 2 and draft.warnings


def test_tool_call_cut_in_half_gets_more_room(kb):
    class Cut(ScriptedOllama):
        def chat(self, **request):
            if request["options"]["num_predict"] == 120 and not self.calls:
                self.calls.append(request)
                self.replies = [None, *self.replies]
                raise ollama.ResponseError("invalid tool call arguments: unexpected end of JSON input", 500)
            return super().chat(**request)
    client = Cut(OPENS, DONE, {"role": "assistant", "content": final()["content"][0]["text"]})
    assert OllamaAgent(kb, client).draft("VPN", "sites").source == "ai"
    assert client.calls[1]["options"]["num_predict"] == 800


def test_quote_stopped_by_the_limit_keeps_whole_sentences(kb):
    real = kb.documents["KB-101"].body[:290].rsplit(" ", 1)[0]
    draft, _ = local(kb, OPENS, DONE, final(citations=[{"document_id": "KB-101", "quote": (real + " brok").ljust(300, "x")}]))
    assert draft.decision == "answer" and draft.citations[0].quote.endswith(".") and not draft.warnings


def test_code_notices_what_the_model_missed(kb):
    draft, _ = local(kb, OPENS, DONE, final(affected="one_person", can_work="yes"), body="A partner cannot open our sites")
    assert draft.affected == "customers" and draft.priority == "P2"
    draft, _ = local(kb, OPENS, DONE, final(affected="one_person"), subject="VPN client", body="My VPN client is broken")
    assert draft.affected == "one_person"
    draft, _ = local(kb, OPENS, DONE, final(about=""), body="internal sites do not load")
    assert draft.decision == "answer"
