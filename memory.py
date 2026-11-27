# Coding round, module 3
import re
import urllib.parse

# ---- given (already in your repo) ----
TRACKING = ("utm_",)
TRACKING_EXACT = {"fbclid", "gclid", "ref", "mc_cid", "mc_eid"}


def _norm_quote(q: str) -> str:
    return re.sub(r"\s+", " ", q).strip().casefold()


def canonical_url(url: str) -> str:
    parts = urllib.parse.urlsplit(url.strip())
    scheme = "https" if parts.scheme.lower() in ("http", "https") else parts.scheme.lower()
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if parts.port and parts.port not in (80, 443):
        host = "%s:%d" % (host, parts.port)

    path = parts.path
    if path.endswith("/") and path != "/":
        path = path.rstrip("/") or "/"
    if path == "":
        path = "/"

    pairs = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
    kept = []
    for name, value in pairs:
        low = name.lower()
        if low.startswith(TRACKING) or low in TRACKING_EXACT:
            continue
        kept.append((name, value))
    kept.sort()
    query = urllib.parse.urlencode(kept)

    return urllib.parse.urlunsplit((scheme, host, path, query, ""))


class Memory:
    def __init__(self):
        self.sources: dict[str, dict] = {}   # canonical url -> source
        self.notes: list[dict] = []

    def add(self, note: dict) -> str | None:
        if not isinstance(note, dict):
            return None
        for field in ("claim", "quote", "url"):
            value = note.get(field)
            if not isinstance(value, str) or not value.strip():
                return None

        key = canonical_url(note["url"])
        source = self.sources.get(key)
        is_new = source is None
        if is_new:
            title = note.get("title")
            if not isinstance(title, str) or not title.strip():
                title = note["url"]
            source = {"id": "S%d" % (len(self.sources) + 1),
                      "url": note["url"],
                      "title": title}

        nq = _norm_quote(note["quote"])
        for existing in self.notes:
            if existing["source"] == source["id"] and _norm_quote(existing["quote"]) == nq:
                return None

        if is_new:
            self.sources[key] = source

        stored = dict(note)
        stored["id"] = "N%d" % (len(self.notes) + 1)
        stored["source"] = source["id"]
        self.notes.append(stored)
        return stored["id"]

    def notes_for(self, task_id: str) -> list[dict]:
        return [n for n in self.notes if n.get("task_id") == task_id]

    def source_list(self) -> list[dict]:
        return sorted(self.sources.values(), key=lambda s: int(s["id"][1:]))