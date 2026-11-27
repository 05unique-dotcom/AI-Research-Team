# Coding round, module 1

# ---- given (already in your repo) ----
class TransientError(Exception):
    """A failure worth one retry: a rate limit, a timeout, a dropped connection."""


def validate_result(result, envelope: dict) -> str | None:
    if not isinstance(result, dict):
        return "result must be a dict"
    if result.get("task_id") != envelope.get("task_id"):
        return "wrong task_id: expected %r, got %r" % (
            envelope.get("task_id"), result.get("task_id"))
    status = result.get("status")
    if status not in ("done", "partial"):
        return 'status must be "done" or "partial", got %r' % (status,)
    notes = result.get("notes")
    if not isinstance(notes, list):
        return "notes must be a list"
    for i, note in enumerate(notes):
        if not isinstance(note, dict):
            return "note %d must be a dict" % i
        for field in ("claim", "quote", "url"):
            value = note.get(field)
            if not isinstance(value, str) or not value.strip():
                return "note %d needs a non-empty string %s" % (i, field)
        if not note["url"].startswith(("http://", "https://")):
            return "note %d url must start with http:// or https://" % i
    if status == "done" and not notes:
        return 'a "done" result needs at least one note (nothing found = "partial")'
    return None


def handoff(envelope: dict, worker, retries: int = 1) -> dict:
    current = envelope
    attempts = 0
    last_error = None
    last_status = "failed"

    def out(status, notes, error):
        return {
            "task_id": envelope.get("task_id") if isinstance(envelope, dict) else None,
            "status": status,
            "notes": notes,
            "attempts": attempts,
            "error": error,
        }

    while attempts < retries + 1:
        attempts += 1
        try:
            result = worker(current)
        except TransientError as exc:
            last_status = "failed"
            last_error = "TransientError: %s" % exc
            continue
        except Exception as exc:
            return out("failed", [], "%s: %s" % (type(exc).__name__, exc))

        try:
            problem = validate_result(result, envelope)
        except Exception as exc:
            return out("failed", [], "%s: %s" % (type(exc).__name__, exc))

        if problem is None:
            return out(result["status"], result["notes"], None)

        last_status = "invalid"
        last_error = problem
        current = dict(envelope)
        current["feedback"] = problem

    return out(last_status, [], last_error)