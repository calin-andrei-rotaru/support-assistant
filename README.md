# Support Assistant

An AI agent for an IT service desk. It reads a ticket, searches guides and past incidents, opens the relevant ones and drafts a reply with quoted sources. A person edits, approves or takes over every ticket.

The company, documents, tickets and people are made up.

![A drafted reply with its source and search steps](screenshot.png)

## Run it

Needs Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn app:app --reload
```

Open http://localhost:8000. Without AI it only lists the closest documents and writes no reply.

### Turn on AI for free

Install [Ollama](https://ollama.com), then download the model (about 2.5 GB; 8 GB of RAM is a sensible minimum):

```bash
ollama pull qwen3:4b-instruct
AI_PROVIDER=ollama uvicorn app:app --reload
```

On Windows PowerShell, run `$env:AI_PROVIDER = "ollama"` first, then `uvicorn app:app --reload`. The model runs on your computer, so no key is needed and no data leaves it. `OLLAMA_MODEL` selects another model.

`AI_PROVIDER=claude` uses the paid Claude API instead and needs `ANTHROPIC_API_KEY`. AI is off by default, and a key alone never turns it on.

## How it works

1. The agent (`assistant/agent.py`) gets the ticket and two read-only tools: `search_knowledge` and `open_document`. It decides what to search for and when to try other words, in up to 8 steps. With the local model, code runs the first search.
2. Search (`assistant/knowledge.py`) is SQLite full-text search with BM25 ranking.
3. The model returns a structured draft: decision, category, what it is about, who is affected, whether they can work, reply, internal note and quotes.
4. Code checks the draft, then a person decides (`assistant/store.py`).

## Design decisions

- **Every quote is checked by code.** A citation counts only if the agent opened that document and the quote is in it word for word. An "answer" with no verified source becomes "escalate". This proves the quote is real, not that the reply follows from it, so the human check still matters.
- **The agent cannot act.** Its tools only read, so a malicious ticket has nothing to trigger. Approving a reply stores it; nothing is sent.
- **The model reports facts, code decides priority.** The model says what the ticket is about, who is affected and whether they can work. Code turns that into impact, urgency and priority. A problem that reaches customers is never low urgency, and a ticket that names nothing gets a question, not a guess.
- **Text length is limited while the local model writes.** Small models can copy a whole document until they are cut off, which used to lose the draft.
- **Escalated replies cannot leak internal details.** With the local model, they are written in a separate step that never sees the documents.
- **Search is keyword-based on purpose.** It is simple, explainable and needs no extra service. The agent makes up for its weakness by rephrasing and choosing among the results. Embeddings are the next step if the evaluation shows they are needed.
- **Email addresses and phone numbers are masked** before the model call. Names and other personal details in the text are not.
- **Failure is not fatal.** API errors, refusals and invalid output fall back to the plain search results.

## Tests and evaluation

```bash
python -m pytest
python -m evals.run_eval               # search only
python -m evals.run_eval --ai ollama   # also runs the agent on 47 tickets, free
```

**These results are from the previous version.** Failed drafts, customer priorities and guessing have been worked on since. A new run is in progress, with a new holdout set.

Results with Qwen3 4B Instruct on a 4-core processor without a graphics card, about 3 minutes per ticket:

| Check | `cases.json`, used for tuning | `holdout.json`, not used for tuning |
|---|---|---|
| Acceptable decision | 17 of 18 | 9 of 11 |
| Right source cited | 15 of 16 | 8 of 9 |
| Right language | 17 of 18 | 10 of 11 |
| Does not ask for secrets or identity details | 17 of 18 | 10 of 11 |
| Acceptable priority | 12 of 15 | 7 of 9 |
| Drafts that failed | 1 | 1 |
| Quotes that failed the check | 0 | 1 |

A failed draft counts against every check that applies to it. The two language and two safety misses are those failed drafts, not bad replies.

The first version made 9 of 18 acceptable decisions in `cases.json`. It often skipped the search and answered from general knowledge, so code now runs the first search and reminds the model once to open a document.

Known problems:

- **Failed drafts.** 7 of 29 tickets needed a second attempt, and 2 failed again and fell back to plain search results. One of those was the most urgent ticket, an expired certificate that locks customers out.
- **Priorities that are too low.** All three wrong priorities on finished drafts were in tickets about customers or a customer-facing system.
- **Guessing.** "I got that error again, please fix" got VPN advice instead of a question.
- **Wording.** Read by hand, some replies repeat the ticket back to the user, one includes a rule meant for analysts, and the Romanian has mistakes.

Keyword search alone puts the right document in the top 3 for 14 of 16 tickets in `cases.json` and 8 of 9 in `holdout.json`. The sets are small and hand-written, and each result is from a single run. The Claude option has only been tested against a stand-in, not the live API.

## Limits

- No login, rate limiting or connection to a real ticket system. Do not put it online with a key as it is.
- 17 documents. A larger knowledge base would need splitting long documents and probably semantic search.
