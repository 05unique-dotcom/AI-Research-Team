import os
from urllib.parse import unquote

import requests
from flask import Flask, request, render_template_string

from planner import parse_plan, PlanError, extract_json
from handoff import handoff, TransientError
from tools import ToolBox
from memory import Memory
from checker import check_report, split_sentences
from budget import Budget, BudgetExceeded

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
WIKI = "https://en.wikipedia.org/w/api.php"
UA = {"User-Agent": "AI-Research-Team/1.0 (student project)"}


# ---------- model ----------
class TeamLLM:
    def __init__(self, budget):
        self.budget = budget

    def ask(self, agent, system, prompt):
        self.budget.check(agent)  # refuse BEFORE the call
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY is not set")
        try:
            r = requests.post(
                GROQ_URL,
                headers={"Authorization": "Bearer " + key},
                json={
                    "model": MODEL,
                    "temperature": 0.2,
                    **({"reasoning_effort": "low"} if "gpt-oss" in MODEL else {}),
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                },
                timeout=40,
            )
        except (requests.Timeout, requests.ConnectionError) as exc:
            raise TransientError(str(exc))
        if r.status_code == 429 or r.status_code >= 500:
            raise TransientError("HTTP %d" % r.status_code)
        r.raise_for_status()
        data = r.json()
        self.budget.charge(agent, int(data.get("usage", {}).get("total_tokens", 0)))  # charge AFTER
        return data["choices"][0]["message"]["content"]


# ---------- tools (Wikipedia, no key needed) ----------
def wiki_search(query, limit=2):
    r = requests.get(WIKI, headers=UA, timeout=15, params={
        "action": "query", "list": "search", "srsearch": query,
        "srlimit": limit, "format": "json"})
    r.raise_for_status()
    return [{"title": h["title"],
             "url": "https://en.wikipedia.org/wiki/" + h["title"].replace(" ", "_")}
            for h in r.json()["query"]["search"]]


def wiki_read(url):
    title = unquote(url.rsplit("/wiki/", 1)[-1]).replace("_", " ")
    r = requests.get(WIKI, headers=UA, timeout=15, params={
        "action": "query", "prop": "extracts", "explaintext": 1,
        "titles": title, "redirects": 1, "format": "json"})
    r.raise_for_status()
    page = next(iter(r.json()["query"]["pages"].values()))
    return (page.get("extract") or "")[:6000]


def make_tools():
    return ToolBox({
        "search": {"fn": wiki_search, "params": {"query": "str", "limit": "int?"}},
        "read": {"fn": wiki_read, "params": {"url": "str"}},
    }, max_calls_per_agent=8)


# ---------- planner ----------
PLAN_SYS = "You are a research planner. Reply with JSON only."


def make_plan(llm, topic):
    prompt = ('Split this topic into 3 or 4 distinct research sub-questions. '
              'Reply only with JSON: {"tasks": [{"question": "...", "why": "..."}]}\n'
              "Topic: " + topic)
    reply = llm.ask("planner", PLAN_SYS, prompt)
    try:
        return parse_plan(reply, max_tasks=4)
    except PlanError as exc:  # exactly one retry, with the error
        reply = llm.ask("planner", PLAN_SYS,
                        prompt + "\n\nYour last reply was unusable: %s. Fix it." % exc)
        return parse_plan(reply, max_tasks=4)


# ---------- researcher ----------
RES_SYS = ('You extract evidence. Reply with JSON only: '
           '{"notes": [{"claim": "...", "quote": "..."}]}. '
           'Each quote must be copied EXACTLY, word for word, from the given text.')


def make_worker(llm, tools, agent):
    def worker(envelope):
        question = envelope["question"]
        found = tools.call(agent, "search", {"query": question, "limit": 2})
        notes = []
        if found["ok"]:
            for hit in found["result"]:
                page = tools.call(agent, "read", {"url": hit["url"]})
                if not page["ok"] or not page["result"]:
                    continue
                text = page["result"]
                prompt = "Question: %s\n\nText:\n%s" % (question, text)
                if envelope.get("feedback"):
                    prompt += "\n\nFix this problem: " + envelope["feedback"]
                reply = llm.ask(agent, RES_SYS, prompt)
                try:
                    items = extract_json(reply).get("notes", [])
                except Exception:
                    continue
                flat = " ".join(text.split())
                for it in items[:3]:
                    if not isinstance(it, dict):
                        continue
                    claim, quote = it.get("claim"), it.get("quote")
                    if not isinstance(claim, str) or not isinstance(quote, str):
                        continue
                    if " ".join(quote.split()) in flat:  # quote must really be in the page
                        notes.append({"claim": claim, "quote": quote,
                                      "url": hit["url"], "title": hit["title"]})
        return {"task_id": envelope["task_id"],
                "status": "done" if notes else "partial",
                "notes": notes}
    return worker


# ---------- writer ----------
WRITE_SYS = ("You write short, factual reports using ONLY the given notes. "
             "Write 5 to 8 plain sentences, no headings. End EVERY sentence "
             "with its source citation like [S1].")


def source_quotes(memory):
    out = {}
    for n in memory.notes:
        out.setdefault(n["source"], {"quotes": []})["quotes"].append(n["quote"])
    return out


def write_report(llm, topic, memory, brief=None):
    notes = "\n".join("[%s] %s" % (n["source"], n["claim"]) for n in memory.notes)
    prompt = "Topic: %s\n\nNotes:\n%s" % (topic, notes)
    if brief:
        prompt += "\n\nThese sentences failed the source check, fix or remove them:\n" + brief
    return llm.ask("writer", WRITE_SYS, prompt)


# ---------- the team ----------
def run_team(topic):
    budget = Budget(total_tokens=120000,
                    per_role={"planner": 8000, "researcher": 15000, "writer": 15000},
                    max_calls=25)
    llm = TeamLLM(budget)
    tools = make_tools()
    memory = Memory()
    log = []

    tasks = make_plan(llm, topic)
    log.append("Plan: %d tasks" % len(tasks))

    for t in tasks:
        if budget.total - budget.used_total < 15000:  # keep a reserve for the writer
            log.append("Stopped research early: budget reserve for the writer")
            break
        agent = "researcher:" + t["id"]
        envelope = {"task_id": t["id"], "question": t["question"]}
        try:
            res = handoff(envelope, make_worker(llm, tools, agent))
        except BudgetExceeded as exc:
            log.append("%s: %s" % (t["id"], exc))
            break
        saved = 0
        for n in res["notes"]:
            if memory.add({**n, "task_id": t["id"], "agent": agent}):
                saved += 1
        log.append("%s: %s, %d notes saved" % (t["id"], res["status"], saved))

    if not memory.notes:
        return {"report": "", "sources": [], "log": log,
                "message": "No usable notes were found. Try a different topic."}

    sources = source_quotes(memory)
    draft = write_report(llm, topic, memory)
    check = check_report(draft, sources)
    if not check["ok"]:
        bad = "\n".join(s["text"] for s in check["sentences"] if s["status"] != "ok")
        draft = write_report(llm, topic, memory, brief=bad)
        check = check_report(draft, sources)
        log.append("Revised once after the source check")
    good = [s["text"] for s in check["sentences"] if s["status"] == "ok"]
    removed = len(check["sentences"]) - len(good)
    if removed:
        log.append("Removed %d unsupported sentence(s)" % removed)

    return {"report": " ".join(good), "sources": memory.source_list(),
            "log": log, "message": "" if good else "No sentence passed the source check.",
            "tokens": budget.summary()["tokens"]}


# ---------- web page ----------
app = Flask(__name__)

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Research Team</title>
<style>
body{font-family:system-ui,sans-serif;max-width:720px;margin:0 auto;padding:16px;line-height:1.5}
input{width:100%;padding:12px;font-size:16px;box-sizing:border-box}
button{margin-top:8px;padding:12px 20px;font-size:16px}
.box{background:#f4f4f8;padding:12px;border-radius:8px;margin-top:16px;white-space:pre-wrap}
small{color:#555}
</style></head><body>
<h1>AI Research Team</h1>
<p>A planner, researchers and a writer. Every sentence is checked against its sources.</p>
<form method="post">
<input name="topic" placeholder="Enter a topic, e.g. solid-state batteries" value="{{ topic }}" required>
<button type="submit">Research</button>
</form>
{% if error %}<div class="box">Error: {{ error }}</div>{% endif %}
{% if out %}
  {% if out.message %}<div class="box">{{ out.message }}</div>{% endif %}
  {% if out.report %}<h2>Report</h2><div class="box">{{ out.report }}</div>{% endif %}
  {% if out.sources %}<h3>Sources</h3>
  {% for s in out.sources %}<p>[{{ s.id }}] <a href="{{ s.url }}">{{ s.title }}</a></p>{% endfor %}{% endif %}
  <h3>Run log</h3><div class="box"><small>{{ out.log | join("\\n") }}
Tokens used: {{ out.tokens }}</small></div>
{% endif %}
</body></html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    topic, out, error = "", None, None
    if request.method == "POST":
        topic = request.form.get("topic", "").strip()[:200]
        if topic:
            try:
                out = run_team(topic)
                out.setdefault("tokens", 0)
            except Exception as exc:
                error = "%s: %s" % (type(exc).__name__, exc)
    return render_template_string(PAGE, topic=topic, out=out, error=error)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))