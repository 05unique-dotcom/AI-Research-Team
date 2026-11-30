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

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Research Team</title>
<style>
:root{--bg:#f5f6fa;--card:#fff;--text:#1b1d29;--muted:#667085;--accent:#3b5bdb;--line:#e4e7ee}
@media (prefers-color-scheme:dark){:root{--bg:#0f1117;--card:#181b25;--text:#eef0f6;--muted:#9aa3b5;--accent:#7c93ff;--line:#2a2f3d}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font-family:system-ui,-apple-system,sans-serif;line-height:1.6}
.wrap{max-width:760px;margin:0 auto;padding:20px 16px 48px}
header h1{margin:8px 0 4px;font-size:1.7rem}
header p{margin:0 0 20px;color:var(--muted)}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px;margin-top:16px}
.card h2{margin:0 0 10px;font-size:1.1rem}
input{width:100%;padding:14px;font-size:16px;border:1px solid var(--line);border-radius:10px;background:var(--bg);color:var(--text)}
button{width:100%;margin-top:10px;padding:14px;font-size:16px;font-weight:600;border:0;border-radius:10px;background:var(--accent);color:#fff}
button:disabled{opacity:.6}
.msg{color:var(--muted)}
.err{border-color:#e03131;color:#e03131}
.report p{margin:0;font-size:1.02rem}
.src{display:block;padding:10px 0;border-top:1px solid var(--line);color:var(--text);text-decoration:none}
.src:first-of-type{border-top:0}
.src b{color:var(--accent)}
details summary{cursor:pointer;font-weight:600}
ul.log{margin:10px 0 0;padding-left:18px;color:var(--muted);font-size:.92rem}
.steps{display:flex;gap:6px;flex-wrap:wrap;margin-top:12px}
.steps span{font-size:.8rem;padding:4px 10px;border-radius:99px;background:var(--bg);border:1px solid var(--line);color:var(--muted)}
#wait{display:none}
</style></head><body><div class="wrap">
<header>
  <h1>AI Research Team</h1>
  <p>Planner, researchers and a writer work together. Every sentence is checked against its sources.</p>
</header>

<form method="post" class="card" onsubmit="document.getElementById('go').disabled=true;document.getElementById('go').textContent='Researching...';document.getElementById('wait').style.display='block'">
  <input name="topic" placeholder="Enter a topic, e.g. solid-state batteries" value="{{ topic }}" required>
  <button id="go" type="submit">Research</button>
  <div class="steps"><span>1 Plan</span><span>2 Research</span><span>3 Write</span><span>4 Verify</span></div>
  <p id="wait" class="msg">The team is working. This can take 1 to 2 minutes, please keep this page open.</p>
</form>

{% if error %}<div class="card err"><h2>Something went wrong</h2>{{ error }}</div>{% endif %}

{% if out %}
  {% if out.message %}<div class="card msg">{{ out.message }}</div>{% endif %}
  {% if out.report %}<div class="card report"><h2>Report</h2><p>{{ out.report }}</p></div>{% endif %}
  {% if out.sources %}<div class="card"><h2>Sources</h2>
    {% for s in out.sources %}<a class="src" href="{{ s.url }}" target="_blank" rel="noopener"><b>[{{ s.id }}]</b> {{ s.title }}</a>{% endfor %}
  </div>{% endif %}
  <div class="card"><details><summary>Run log ({{ out.tokens }} tokens used)</summary>
    <ul class="log">{% for line in out.log %}<li>{{ line }}</li>{% endfor %}</ul>
  </details></div>
{% endif %}
</div></body></html>"""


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