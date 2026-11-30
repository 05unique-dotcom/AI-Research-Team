import logging
import os
import re
import time
from urllib.parse import unquote

import requests
from flask import Flask, request, render_template_string
from markupsafe import Markup, escape

from planner import parse_plan, PlanError, extract_json
from handoff import handoff, TransientError
from tools import ToolBox
from memory import Memory
from checker import check_report
from budget import Budget, BudgetExceeded

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
WIKI = "https://en.wikipedia.org/w/api.php"
UA = {"User-Agent": "AI-Research-Team/1.0 (student project)"}
STAGE_ORDER = ["plan", "research", "write", "verify"]


# ---------- model ----------
class TeamLLM:
    def __init__(self, budget):
        self.budget = budget

    def ask(self, agent, system, prompt):
        self.budget.check(agent)  # refuse BEFORE the call
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY is not set")
        payload = {
            "model": MODEL,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        }
        if "gpt-oss" in MODEL:
            payload["reasoning_effort"] = "low"
        r = None
        for attempt in range(3):
            try:
                r = requests.post(GROQ_URL,
                                  headers={"Authorization": "Bearer " + key},
                                  json=payload, timeout=40)
            except (requests.Timeout, requests.ConnectionError) as exc:
                raise TransientError(str(exc))
            if r.status_code == 429 and attempt < 2:  # rate limit: wait, then retry
                try:
                    wait = float(r.headers.get("retry-after", 2))
                except ValueError:
                    wait = 2
                time.sleep(min(max(wait, 1), 8))
                continue
            break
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
def run_team(topic, stages):
    """stages: dict updated live (pending / active / done / failed)."""
    budget = Budget(total_tokens=120000,
                    per_role={"planner": 8000, "researcher": 15000, "writer": 15000},
                    max_calls=25)
    llm = TeamLLM(budget)
    tools = make_tools()
    memory = Memory()
    log = []

    stages["plan"] = "active"
    tasks = make_plan(llm, topic)
    stages["plan"] = "done"
    log.append("Plan: %d sub-questions" % len(tasks))

    stages["research"] = "active"
    for t in tasks:
        if budget.total - budget.used_total < 15000:  # keep a reserve for the writer
            log.append("Stopped research early to keep a reserve for the writer")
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
        stages["research"] = "failed"
        return {"report": "", "summary": "", "findings": [], "sources": [], "log": log,
                "tokens": budget.summary()["tokens"],
                "message": "The researchers could not find usable evidence for this topic. "
                           "Try a different or more specific topic."}
    stages["research"] = "done"

    stages["write"] = "active"
    sources = source_quotes(memory)
    draft = write_report(llm, topic, memory)
    stages["write"] = "done"

    stages["verify"] = "active"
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
    stages["verify"] = "done" if good else "failed"

    return {"report": " ".join(good),
            "summary": good[0] if good else "",
            "findings": good[1:] if len(good) > 2 else [],
            "sources": memory.source_list(), "log": log,
            "tokens": budget.summary()["tokens"],
            "verified": len(good), "removed": removed,
            "message": "" if good else "No sentence passed the source check."}


# ---------- friendly errors ----------
def friendly_error(exc):
    if isinstance(exc, TransientError):
        msg, retry = "The research service is temporarily busy. Please try again in a moment.", True
    elif isinstance(exc, BudgetExceeded):
        msg, retry = "This topic needs more resources than one run allows. Try a narrower topic.", False
    elif isinstance(exc, PlanError):
        msg, retry = "The planner could not build a research plan. Try rephrasing your topic.", True
    elif isinstance(exc, RuntimeError):
        msg, retry = "The research service is not configured yet. Please contact the site owner.", False
    elif isinstance(exc, requests.HTTPError):
        code = getattr(exc.response, "status_code", 0)
        if code in (401, 403):
            msg, retry = "The research service is not configured yet. Please contact the site owner.", False
        elif code == 404:
            msg, retry = "The AI model is currently unavailable. Please try again later.", False
        else:
            msg, retry = "The research service had a problem. Please try again in a moment.", True
    else:
        msg, retry = "Something unexpected happened. Please try again.", True
    return {"message": msg, "retry": retry}


# ---------- web page ----------
app = Flask(__name__)
logging.basicConfig(level=logging.INFO)
CITE_RE = re.compile(r"\[S\d+\]")


@app.template_filter("cites")
def cites(text):
    parts, marks = CITE_RE.split(text), CITE_RE.findall(text)
    out = ""
    for i, p in enumerate(parts):
        out += str(escape(p))
        if i < len(marks):
            out += '<sup class="cite">%s</sup>' % escape(marks[i])
    return Markup(out)


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Research Team</title>
<style>
:root{--blue:#2563eb;--indigo:#4f46e5;--bg:#f8fafc;--card:#fff;--text:#0f172a;--muted:#64748b;--line:#e2e8f0;--ok:#16a34a;--bad:#dc2626;--r:16px;--shadow:0 1px 2px rgba(15,23,42,.04),0 8px 24px rgba(15,23,42,.06)}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--text);font-family:Inter,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;line-height:1.6;overflow-x:hidden}
.wrap{max-width:880px;margin:0 auto;padding:0 16px 56px}
nav{background:#fff;border-bottom:1px solid var(--line)}
nav .wrap{display:flex;align-items:center;gap:12px;padding:12px 16px}
.logo{width:40px;height:40px;border-radius:12px;background:linear-gradient(135deg,var(--blue),var(--indigo));display:grid;place-items:center;flex:none}
.brand b{display:block;font-size:1.05rem;line-height:1.2}
.brand span{font-size:.8rem;color:var(--muted)}
.hero{background:linear-gradient(180deg,#eef2ff 0%,var(--bg) 100%);padding:40px 0 8px;text-align:center}
.hero h1{margin:0 0 10px;font-size:clamp(1.7rem,6vw,2.6rem);line-height:1.15;letter-spacing:-.02em}
.hero h1 em{font-style:normal;background:linear-gradient(90deg,var(--blue),var(--indigo));-webkit-background-clip:text;background-clip:text;color:transparent}
.hero p{margin:0 auto;max-width:560px;color:var(--muted);font-size:1.02rem}
.card{background:var(--card);border:1px solid var(--line);border-radius:var(--r);box-shadow:var(--shadow);padding:20px;margin-top:20px}
.card h2{margin:0 0 12px;font-size:1.1rem}
.row{display:flex;gap:10px}
input[type=text]{flex:1;min-width:0;padding:16px 20px;font-size:16px;border:1px solid var(--line);border-radius:999px;background:#fff;color:var(--text);transition:border .15s,box-shadow .15s}
input[type=text]:focus{outline:0;border-color:var(--blue);box-shadow:0 0 0 4px rgba(37,99,235,.15)}
.btn{padding:16px 26px;font-size:16px;font-weight:600;border:0;border-radius:999px;background:var(--blue);color:#fff;cursor:pointer;transition:background .15s,transform .05s;white-space:nowrap}
.btn:hover{background:#1d4ed8}.btn:active{transform:scale(.98)}
.btn:disabled{opacity:.65;cursor:not-allowed}
.btn.ghost{background:#fff;color:var(--blue);border:1px solid var(--blue)}
.hint{margin:12px 4px 0;font-size:.88rem;color:var(--muted)}
.spin{display:none;width:16px;height:16px;border:2px solid rgba(255,255,255,.4);border-top-color:#fff;border-radius:50%;animation:sp .8s linear infinite;vertical-align:-3px;margin-right:8px}
.busy .spin{display:inline-block}
@keyframes sp{to{transform:rotate(360deg)}}
.steps{list-style:none;margin:0;padding:0;display:grid;gap:12px}
.step{display:flex;gap:12px;align-items:flex-start;padding:12px;border:1px solid var(--line);border-radius:12px;background:#fff;transition:all .2s}
.dot{flex:none;width:32px;height:32px;border-radius:50%;display:grid;place-items:center;font-weight:700;font-size:.9rem;background:#f1f5f9;color:var(--muted)}
.step b{display:block;font-size:.98rem}
.step small{color:var(--muted);display:block;font-size:.84rem;line-height:1.4}
.tag{display:inline-block;margin-top:4px;font-size:.74rem;font-weight:600;padding:2px 8px;border-radius:99px;background:#f1f5f9;color:var(--muted)}
.step.active{border-color:var(--blue);background:#eff6ff}
.step.active .dot{background:var(--blue);color:#fff;animation:pulse 1.4s infinite}
.step.active .tag{background:#dbeafe;color:var(--blue)}
.step.done .dot{background:var(--ok);color:#fff}
.step.done .tag{background:#dcfce7;color:var(--ok)}
.step.failed{border-color:#fecaca;background:#fef2f2}
.step.failed .dot{background:var(--bad);color:#fff}
.step.failed .tag{background:#fee2e2;color:var(--bad)}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(37,99,235,.4)}50%{box-shadow:0 0 0 8px rgba(37,99,235,0)}}
.note{margin:14px 0 0;font-size:.86rem;color:var(--muted)}
.lead{font-size:1.1rem;margin:0}
.report{margin:0;font-size:1rem}
.cite{color:var(--indigo);font-weight:600;font-size:.72rem;margin-left:2px}
ul.find{margin:0;padding-left:20px}ul.find li{margin:8px 0}
.src{display:flex;gap:10px;padding:12px 0;border-top:1px solid var(--line);color:var(--text);text-decoration:none;word-break:break-word}
.src:first-of-type{border-top:0;padding-top:0}
.src .id{flex:none;font-weight:700;color:var(--indigo)}
.src:hover .t{color:var(--blue);text-decoration:underline}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:4px}
.stat{background:#f8fafc;border:1px solid var(--line);border-radius:12px;padding:10px;text-align:center}
.stat b{display:block;font-size:1.2rem}.stat span{font-size:.78rem;color:var(--muted)}
.alert{border-radius:var(--r);padding:16px 18px;margin-top:20px;display:flex;gap:12px;align-items:flex-start}
.alert.err{background:#fef2f2;border:1px solid #fecaca;color:#7f1d1d}
.alert.info{background:#eff6ff;border:1px solid #bfdbfe;color:#1e3a8a}
.alert p{margin:0 0 10px}.alert form{margin:0}
details summary{cursor:pointer;font-weight:600}
ul.log{margin:10px 0 0;padding-left:18px;color:var(--muted);font-size:.9rem}
footer{text-align:center;color:var(--muted);font-size:.82rem;margin-top:32px}
@media (min-width:700px){.steps{grid-template-columns:repeat(4,1fr)}.step{flex-direction:column;align-items:flex-start}.card{padding:28px}}
@media (max-width:640px){.row{flex-direction:column}.btn{width:100%}.hero{padding-top:28px}.stats{gap:8px}}
</style></head><body>

{% macro step(key, n, title, desc) %}
{% set st = stages[key] %}
<li class="step {{ st }}" id="step-{{ key }}">
  <span class="dot">{% if st == 'done' %}&#10003;{% elif st == 'failed' %}&#10007;{% else %}{{ n }}{% endif %}</span>
  <div><b>{{ title }}</b><small>{{ desc }}</small>
  <span class="tag">{{ {'pending':'Waiting','active':'In progress','done':'Completed','failed':'Failed'}[st] }}</span></div>
</li>
{% endmacro %}

<nav><div class="wrap">
  <div class="logo"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/><path d="M8.5 11h5M11 8.5v5" /></svg></div>
  <div class="brand"><b>AI Research Team</b><span>Research smarter. Discover deeper. Write better.</span></div>
</div></nav>

<header class="hero"><div class="wrap">
  <h1>AI-Powered <em>Research Assistant</em></h1>
  <p>Multiple AI agents collaborate to plan, research, write and verify information, so every sentence in your report is backed by a real source.</p>
</div></header>

<main class="wrap">
  <form method="post" class="card js-submit" id="research-form">
    <h2>Start a new research</h2>
    <div class="row">
      <input type="text" name="topic" placeholder="Enter your research topic..." value="{{ topic }}" maxlength="200" required aria-label="Research topic">
      <button class="btn" type="submit"><span class="spin"></span><span class="lbl">Start Research</span></button>
    </div>
    <p class="hint">Your topic is split into sub-questions, researched on Wikipedia, written up, and every sentence is checked against its sources. This usually takes 1 to 2 minutes.</p>
  </form>

  <section class="card" aria-live="polite">
    <h2>Research workflow</h2>
    <ol class="steps" id="steps">
      {{ step('plan', 1, 'Plan', 'AI creates a research strategy.') }}
      {{ step('research', 2, 'Research', 'AI researchers collect relevant information.') }}
      {{ step('write', 3, 'Write', 'AI writer prepares the research report.') }}
      {{ step('verify', 4, 'Verify', 'Sources and factual claims are checked.') }}
    </ol>
    <p class="note" id="wait" hidden>The team is working. Keep this page open. The final status of each stage appears when the run finishes.</p>
  </section>

  {% if error %}
  <div class="alert err" role="alert"><div>
    <p><b>We could not complete your research.</b><br>{{ error.message }}</p>
    {% if error.retry and topic %}
    <form method="post" class="js-submit"><input type="hidden" name="topic" value="{{ topic }}">
      <button class="btn ghost" type="submit"><span class="spin"></span><span class="lbl">Try again</span></button></form>
    {% endif %}
  </div></div>
  {% endif %}

  {% if out %}
    {% if out.message %}<div class="alert info"><div><p>{{ out.message }}</p></div></div>{% endif %}

    {% if out.summary %}<section class="card"><h2>Research summary</h2><p class="lead">{{ out.summary | cites }}</p></section>{% endif %}

    {% if out.report %}<section class="card"><h2>Detailed report</h2><p class="report">{{ out.report | cites }}</p>
      <div class="stats" style="margin-top:16px">
        <div class="stat"><b>{{ out.verified }}</b><span>Verified sentences</span></div>
        <div class="stat"><b>{{ out.sources | length }}</b><span>Sources</span></div>
        <div class="stat"><b>{{ out.removed }}</b><span>Removed</span></div>
      </div></section>{% endif %}

    {% if out.findings %}<section class="card"><h2>Important findings</h2>
      <ul class="find">{% for f in out.findings %}<li>{{ f | cites }}</li>{% endfor %}</ul></section>{% endif %}

    {% if out.sources %}<section class="card"><h2>Sources and citations</h2>
      {% for s in out.sources %}<a class="src" id="src-{{ s.id }}" href="{{ s.url }}" target="_blank" rel="noopener"><span class="id">[{{ s.id }}]</span><span class="t">{{ s.title }}</span></a>{% endfor %}
    </section>{% endif %}

    <section class="card"><details><summary>Run details ({{ out.tokens }} tokens used)</summary>
      <ul class="log">{% for line in out.log %}<li>{{ line }}</li>{% endfor %}</ul></details></section>
  {% endif %}

  <footer>AI Research Team &middot; Built with a planner, researchers, a writer and a source checker</footer>
</main>

<script>
(function(){
  var sending=false;
  var forms=document.querySelectorAll('form.js-submit');
  for(var i=0;i<forms.length;i++){
    forms[i].addEventListener('submit',function(e){
      if(sending){e.preventDefault();return;}
      sending=true;
      var all=document.querySelectorAll('form.js-submit .btn');
      for(var j=0;j<all.length;j++){all[j].disabled=true;}
      var btn=this.querySelector('.btn');
      btn.classList.add('busy');
      btn.querySelector('.lbl').textContent='Researching...';
      var steps=document.querySelectorAll('#steps .step');
      for(var k=0;k<steps.length;k++){
        steps[k].className='step '+(k===0?'active':'pending');
        steps[k].querySelector('.tag').textContent=(k===0?'In progress':'Waiting');
        steps[k].querySelector('.dot').textContent=String(k+1);
      }
      document.getElementById('wait').hidden=false;
    });
  }
})();
</script>
</body></html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    topic, out, error = "", None, None
    stages = {k: "pending" for k in STAGE_ORDER}
    if request.method == "POST":
        topic = request.form.get("topic", "").strip()[:200]
        if not topic:
            error = {"message": "Please enter a research topic.", "retry": False}
        else:
            try:
                out = run_team(topic, stages)
            except Exception as exc:  # details go to the server log only
                app.logger.exception("research run failed")
                for k in STAGE_ORDER:
                    if stages[k] == "active":
                        stages[k] = "failed"
                error = friendly_error(exc)
    return render_template_string(PAGE, topic=topic, out=out, error=error, stages=stages)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))