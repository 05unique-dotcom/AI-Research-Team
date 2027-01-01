# AI Research Team

A multi-agent AI research assistant built in Python. Give it a topic and a
team of agents plans the research, gathers evidence, writes a report, and
verifies every sentence against its sources.

**Live demo:** https://ai-research-team-n27l.onrender.com/

## How I Used Adaption

This project is built with Adaption. It uses the Adaption Python SDK
(`pip install adaption`) and the Responses API (`client.responses.create`)
to power the reasoning agents.

**Where Adaption is used**
- **Planner agent:** splits the user's topic into 3 research sub-questions
  and returns them as JSON.
- **Writer agent:** writes a short report using only the collected notes,
  with a citation like [S1] after every sentence. If the source check
  rejects any sentence, the writer is called again to fix it.

**How it powers the core workflow**
Each agent calls Adaption with its own `instructions` (role) and `input`
(task). The planner's output decides what gets researched, and the writer's
output is what the checker verifies, so Adaption sits at the start and the
end of the pipeline.

**Why I chose Adaption**
One SDK and one API key cover every reasoning step, and the Responses API
maps cleanly to agent roles through `instructions` and `input`.

## How it works

1. **Plan** - the planner splits the topic into sub-questions (`planner.py`).
2. **Research** - one researcher per sub-question searches Wikipedia and
   saves exact source sentences as notes (`handoff.py`, `tools.py`).
3. **Write** - the writer produces a short cited report from the saved
   notes only.
4. **Verify** - every sentence is checked against the quotes of the sources
   it cites; unsupported sentences are revised once, then removed
   (`checker.py`).

## Key design ideas

- **Scoped handoffs:** each researcher gets only its own sub-question, with
  one retry for transient errors.
- **Typed, cached, capped tools:** arguments are validated, successful calls
  are cached, and each agent has a call limit (`tools.py`).
- **Shared memory:** notes are de-duplicated and every page gets one stable
  source id (`memory.py`).
- **Budgets:** token and call limits are checked before each model call and
  charged after it (`budget.py`).
- **Graceful fallback:** if the planner is slow, default sub-questions are
  used so the run still completes.

## Tech stack

Python, Flask, Gunicorn, Adaption API (Python SDK, Responses API),
Wikipedia API, deployed on Render.

## Run locally

```bash
pip install -r requirements.txt
export ADAPTION_API_KEY=your_key_here
python app.py

Set `ADAPTION_MODEL` to choose a hosted model
(see the Adaption Models page for available IDs).