# Coding round, module 4
import re

# ---- given (already in your repo) ----
CITE = re.compile(r"\[S(\d+)\]")
WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
STOP = set("""a an the and or but if of to in on at by for with from as is are was were be been being it its
this that these those which who whom whose what when where why how than then so such not no nor only also
very can could may might must shall should will would do does did has have had having into over under
about after before between during through their there they them his her he she we our you your i
more most other some any each all both few many much one two three per via up down out off""".split())


def split_sentences(text: str) -> list[str]:
    """Sentences of the report body.  (Given.)  Headings and blank lines are skipped,
    dash bullets count as sentences, and a citation after the full stop stays with its sentence."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = re.sub(r"^[-*]\s+", "", line)
        for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", line):
            if part.strip():
                out.append(part.strip())
    return out


def content_words(text: str) -> set[str]:
    """Lower-case words that carry meaning: no stop words, no citation markers.  (Given.)"""
    return {w for w in WORD.findall(CITE.sub(" ", text).lower()) if w not in STOP and len(w) > 1}


def overlap(sentence: str, quote: str) -> float:
    """Share of the sentence's content words that also appear in the quote, 0.0 to 1.0.  (Given.)"""
    words = content_words(sentence)
    return len(words & content_words(quote)) / len(words) if words else 0.0


def check_report(report: str, sources: dict, min_overlap: float = 0.3) -> dict:
    counts = {"ok": 0, "uncited": 0, "unknown_id": 0, "unsupported": 0}
    results = []

    for sentence in split_sentences(report):
        ids = []
        for num in CITE.findall(sentence):
            sid = "S" + num
            if sid not in ids:
                ids.append(sid)

        support = 0.0
        if not ids:
            status = "uncited"
        elif any(sid not in sources for sid in ids):
            status = "unknown_id"
        else:
            best = 0.0
            for sid in ids:
                for quote in sources[sid].get("quotes", []):
                    best = max(best, overlap(sentence, quote))
            support = round(best, 2)
            status = "unsupported" if best < min_overlap else "ok"

        counts[status] += 1
        results.append({"text": sentence, "ids": ids,
                        "status": status, "support": support})

    return {
        "ok": len(results) > 0 and counts["ok"] == len(results),
        "sentences": results,
        "counts": counts,
    }