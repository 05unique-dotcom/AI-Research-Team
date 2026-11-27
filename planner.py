# Coding round, module 0
import json
import re

# ---- given (already in your repo) ----
FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


def extract_json(text: str):
    """Return the first JSON object or array in `text`. Raises ValueError when there is none."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty reply")
    try:
        return json.loads(text)
    except ValueError:
        pass
    for block in FENCE.findall(text):
        try:
            return json.loads(block)
        except ValueError:
            continue
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                value, _ = decoder.raw_decode(text[i:])
                return value
            except ValueError:
                continue
    raise ValueError("no JSON found in the reply")


class PlanError(ValueError):
    """The planner's reply cannot be used. The message is sent back to the planner on its one retry."""


def _norm_question(q: str) -> str:
    return re.sub(r"\s+", " ", q).strip().rstrip("?").strip().casefold()


def parse_plan(raw: str, max_tasks: int = 5, min_tasks: int = 2) -> list[dict]:
    try:
        data = extract_json(raw)
    except ValueError:
        raise PlanError("no JSON plan in the reply")

    if isinstance(data, dict):
        items = data.get("tasks")
        if not isinstance(items, list):
            raise PlanError('expected {"tasks": [...]} or a list of tasks')
    elif isinstance(data, list):
        items = data
    else:
        raise PlanError("the plan must be an object with tasks or a list")

    tasks = []
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            raise PlanError("each task must be an object")
        question = item.get("question")
        if not isinstance(question, str) or not question.strip():
            raise PlanError('each task needs a non-empty "question"')
        question = question.strip()
        key = _norm_question(question)
        if key in seen:
            continue
        seen.add(key)
        why = item.get("why")
        why = why.strip() if isinstance(why, str) else ""
        tasks.append({"question": question, "why": why})

    tasks = tasks[:max_tasks]
    if len(tasks) < min_tasks:
        raise PlanError(
            f"need at least {min_tasks} distinct questions, got {len(tasks)}"
        )

    return [
        {"id": f"T{i}", "question": t["question"], "why": t["why"]}
        for i, t in enumerate(tasks, 1)
    ]