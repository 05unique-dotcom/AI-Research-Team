# AI Research Team

A multi-agent AI research assistant built in Python. Give it a topic and a team of agents plans the research, gathers evidence, writes a report, and verifies every sentence against its sources.

**Live demo:** https://ai-research-team-n27l.onrender.com/

## How it works

1. **Plan** - a planner splits the topic into 3-4 distinct sub-questions (`planner.py`).
2. **Research** - one researcher per sub-question searches Wikipedia and saves notes with exact quotes (`handoff.py`, `tools.py`).
3. **Write** - a writer produces a short report using only the saved notes, citing sources like [S1].
4. **Verify** - every sentence is checked against the quotes of the sources it cites; unsupported sentences are revised once, then removed (`checker.py`).

## Key design ideas

- **Scoped handoffs:** each researcher gets only its own sub-question, with one retry for transient errors and a retry with feedback for invalid results.
- **Typed, cached, capped tools:** arguments are validated, successful calls are cached, and each agent has a call limit (`tools.py`).
- **Shared memory:** notes are de-duplicated and every page gets one stable source id via URL canonicalisation (`memory.py`).
- **Budgets:** token and call limits are checked before each model call and charged after it (`budget.py`).

## Tech stack

Python, Flask, Gunicorn, Groq API (`openai/gpt-oss-120b`), Wikipedia API, deployed on Render.

## Run locally

```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key_here
python app.py