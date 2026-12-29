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
3. The model returns a structured draft: decision, category, who is affected, whether they can work, reply, internal note and quotes.
4. Code checks the draft, then a person decides (`assistant/store.py`).

## Design decisions

- **Every quote is checked by code.** A citation counts only if the agent opened that document and the quote is in it word for word. An "answer" with no verified source becomes "escalate". This proves the quote is real, not that the reply follows from it, so the human check still matters.
- **The agent cannot act.** Its tools only read, so a malicious ticket has nothing to trigger. Approving a reply stores it; nothing is sent.
- **The model reports facts, code decides priority.** The model says who is affected and whether they can work. Code turns that into impact, urgency and priority.
- **Escalated replies cannot leak internal details.** With the local model, they are written in a separate step that never sees the documents.
- **Search is keyword-based on purpose.** It is simple, explainable and needs no extra service. The agent makes up for its weakness by rephrasing and choosing among the results. Embeddings are the next step if the evaluation shows they are needed.
- **Email addresses and phone numbers are masked** before the model call. Names and other personal details in the text are not.
- **Failure is not fatal.** API errors, refusals and invalid output fall back to the plain search results.

## Tests and evaluation

```bash
python -m pytest
python -m evals.run_eval               # search only
python -m evals.run_eval --ai ollama   # also runs the agent on 18 tickets, free
```

**These results are from the previous version.** The agent has changed since, and a new run on 29 tickets, with added checks for reply language, safety and priority, is in progress.

Results with Qwen3 4B Instruct, about 1.5 minutes per ticket on a 4-core processor without a graphics card:

| Tickets | Acceptable decision | Right source cited | Quotes that failed the check |
|---|---|---|---|
| `cases.json`, first version | 9 of 18 | 9 of 16 | 0 |
| `cases.json`, current version | 17 of 18 | 16 of 16 | 0 |
| `holdout.json`, not used for tuning | 6 of 6 | 5 of 5 | 0 |

The first version often skipped the search and answered from general knowledge. Now code runs the first search, reminds the model once to open a document, and does not accept a past incident alone as an answer for the user. The one remaining failure is a ticket that only says "It does not work": the agent guesses instead of asking.

Keyword search alone puts the right document in the top 3 for 14 of 16 tickets in `cases.json`. The agent found the other two.

The evaluation scores decisions and sources, **not the wording of replies**. Reading replies by hand showed two problems it misses: a Romanian ticket was answered in English, and for a stolen phone the reply asked for a name and email instead of offering the video call the guide requires. Priorities also tend to be too low. The sets are small and hand-written. The Claude option has only been tested against a stand-in, not the live API.

## Limits

- No login, rate limiting or connection to a real ticket system. Do not put it online with a key as it is.
- 17 documents. A larger knowledge base would need splitting long documents and probably semantic search.
