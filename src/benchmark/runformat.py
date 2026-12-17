"""The run format: what a pipeline writes and evaluate.py reads. Pipelines check their lines with it (lib/runs.py);
evaluate.py checks every line again. Standard library only, so any pipeline environment can import it.

runs/<name>.jsonl, one line per ticket (a later line for the same id replaces an earlier one):
    {"id": "tg-00008", "status": "ok",
     "spans": [{"start": 170, "end": 186, "type": "PERSON_NAME", "score": 0.97, "source": "llm"}],
     "cost_usd": 0.0004, "latency_s": 1.2}
    {"id": "tg-00010", "status": "api_error", "spans": []}

- start, end: character offsets (Python str indices, code points) into the ticket text, start < end.
- type: one of TYPES. A wrong type costs no recall; it shows in the type-confusion table.
- score: optional, in [0, 1]. Without it the span counts as 1.0 and the run is one point, not a curve.
- source: optional, e.g. "regex:iban", "jev", "llm:<model>". Loss is broken down by it.
- status: "ok", or a failure (FAILURES). A failed ticket counts as failed, never as "found nothing": use "ok" with no
  spans only when the pipeline really found nothing.
- cost_usd, latency_s: optional, per ticket.
Extra fields are allowed and ignored.

runs/<name>.meta.json describes the run: {"name", "pipeline", "regex", "config", "target_loss", "notes",
"splits": {split: {...}}}. target_loss (optional): the loss a run without scores aimed at (e.g. 0.02); evaluate.py
then judges it against that limit instead of --budget.
"""

TYPES = [                   # the same list as scoring.TYPES (test_benchmark.py checks)
         "PERSON_NAME", "INFRASTRUCTURE", "EMAIL", "ORGANISATION_ID", "ONLINE_ID", "PHONE", "FINANCIAL",
         "GOVERNMENT_ID", "CREDENTIAL", "ADDRESS", "DATE_OF_BIRTH"]
FAILURES = ("api_error", "parse_error", "timeout", "error")
STATUSES = ("ok",) + FAILURES
META_KEYS = ("name", "pipeline", "config", "splits")


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x


def check_span(s, text):
    """Problems with one span (a dict), as a list of strings; [] = valid."""
    if not isinstance(s, dict):
        return [f"span is not an object: {s!r}"]
    out = []
    a, b = s.get("start"), s.get("end")
    if not (type(a) is int and type(b) is int and 0 <= a < b <= len(text)):
        out.append(f"bad offsets {a!r}..{b!r} (text has {len(text)} characters)")
    if s.get("type") not in TYPES:
        out.append(f"unknown type {s.get('type')!r}")
    if "score" in s and s["score"] is not None and not (_number(s["score"]) and 0 <= s["score"] <= 1):
        out.append(f"score {s['score']!r} not in [0, 1]")
    if s.get("source") is not None and not isinstance(s["source"], str):
        out.append(f"source {s['source']!r} is not a string")
    return out


def check_line(line, text):
    """Problems with one run line (a dict) for a ticket with this text; [] = valid."""
    if not isinstance(line, dict) or not isinstance(line.get("id"), str):
        return ["line is not an object with a string id"]
    out = []
    status = line.get("status")
    if status not in STATUSES:
        out.append(f"status {status!r} is not one of {STATUSES}")
    spans = line.get("spans")
    if not isinstance(spans, list):
        out.append("spans is not a list")
    elif status != "ok" and spans:
        out.append(f"a failed ticket ({status}) must have no spans")
    else:
        for s in spans:
            out += check_span(s, text)
    for k in ("cost_usd", "latency_s"):
        if line.get(k) is not None and not (_number(line[k]) and line[k] >= 0):
            out.append(f"{k} {line[k]!r} is not a number >= 0")
    return out


def check_meta(meta):
    return [f"meta has no {k!r}" for k in META_KEYS if k not in meta]
