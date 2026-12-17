"""Write a run: what every pipeline uses to read the benchmark input and record its output. Standard library only.

    import sys; sys.path.insert(0, "<src>")
    from lib.runs import Run

    with Run("regex+llm-sonnet", pipeline="pipelines/llm", regex="v1_rules",
             config={"model": MODEL, "prompt_sha": SHA, "temperature": 0}) as run:
        for t in run.tickets("dev"):                  # {"id", "text"} from benchmark/data/dev.input.jsonl, done ones skipped
            spans = ...                               # the pipeline sees t["text"] only
            run.save(t["id"], spans, cost_usd=0.0004, latency_s=1.2)
            # or, when it failed: run.fail(t["id"], "api_error")   (also parse_error, timeout, error)
            run.log(t["id"], raw=response_text)       # optional: anything for debugging -> logs/<name>.jsonl
        run.count(unaligned=3)                        # optional counters, summed into the meta file

What it writes (format: benchmark/runformat.py):
    runs/<name>.jsonl       one line per ticket, appended at once (a crash loses at most the ticket in progress)
    runs/<name>.meta.json   name, pipeline, regex, config, target_loss, notes, and per split: start, end, counts
    logs/<name>.jsonl       only what run.log() is given

A span is a dict {"start", "end", "type", "score"?, "source"?} or a tuple (start, end, type[, score[, source]]).
Every line is checked before it is written; an invalid span raises ValueError (a bug in the pipeline, not a failure of the
ticket). save() with no spans means "found nothing"; a failure must be recorded with fail(), never as an empty save().

Resume: opening an existing run skips the tickets whose last line is "ok" and gives the failed ones again. The config,
pipeline and regex must be the same as when the run was started, otherwise Run refuses: use a new name for a new
prompt, model or setting. A run can do dev first and test later; both go into the same file.
"""

import datetime
import json
import sys
from collections import Counter
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "benchmark"))
import runformat as RF  # noqa: E402

DATA = SRC / "benchmark" / "data"
RUNS = SRC / "runs"
LOGS = SRC / "logs"


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def as_span(s):
    if isinstance(s, dict):
        return {k: v for k, v in s.items() if not (k in ("score", "source") and v is None)}
    s = tuple(s)
    if not 3 <= len(s) <= 5:
        raise ValueError(f"a span tuple is (start, end, type[, score[, source]]), got {s!r}")
    out = {"start": s[0], "end": s[1], "type": s[2]}
    if len(s) > 3 and s[3] is not None:
        out["score"] = s[3]
    if len(s) > 4 and s[4] is not None:
        out["source"] = s[4]
    return out


class Run:
    def __init__(self, name, config, pipeline, regex=None, target_loss=None, notes=(), runs=RUNS, data=DATA, logs=LOGS):
        if not name or any(c in name for c in "/\\ ") or name.startswith("."):
            raise ValueError(f"run name {name!r}: no slashes, spaces or leading dot (it becomes a file name)")
        self.name, self.data, self.logs = name, Path(data), Path(logs)
        self.path, self.meta_path = Path(runs) / f"{name}.jsonl", Path(runs) / f"{name}.meta.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fixed = {"pipeline": pipeline, "regex": regex, "config": config, "target_loss": target_loss}
        if self.meta_path.exists():
            self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            changed = [k for k, v in fixed.items() if self.meta.get(k) != json.loads(json.dumps(v))]
            if changed:
                raise SystemExit(f"run {name} exists with a different {', '.join(changed)}. Use a new run name for a new "
                                 f"setting, or delete {self.path} and {self.meta_path} to start over.")
        else:
            self.meta = {"name": name, **fixed, "notes": list(notes), "splits": {}}
        self.status = {}
        if self.path.exists():
            for raw in open(self.path, encoding="utf-8"):
                if raw.strip():
                    p = json.loads(raw)
                    self.status[p["id"]] = p.get("status")
        self.text, self.split, self.counts = {}, None, Counter()
        self.f = open(self.path, "a", encoding="utf-8")

    # ---- reading --------------------------------------------------------------------------------------------------

    def tickets(self, split="dev", limit=None):
        """The split's tickets not done yet, as {"id", "text"}. limit: only the first N (for a smoke test)."""
        path = self.data / f"{split}.input.jsonl"
        if not path.exists():
            raise SystemExit(f"{path} is missing: run benchmark/build.py first")
        self.split = split
        rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
        if limit is not None:
            rows = rows[:limit]
        info = self.meta["splits"].setdefault(split, {})
        info.setdefault("started", now())
        info["tickets"] = len(rows) if limit is None else info.get("tickets", len(rows))
        self._write_meta()
        for r in rows:
            self.text[r["id"]] = r["text"]
            if self.status.get(r["id"]) != "ok":
                yield {"id": r["id"], "text": r["text"]}

    # ---- writing --------------------------------------------------------------------------------------------------

    def _line(self, line):
        text = self.text.get(line["id"])
        if text is None:
            raise ValueError(f"{line['id']}: not a ticket given by tickets()")
        problems = RF.check_line(line, text)
        if problems:
            raise ValueError(f"{line['id']}: " + "; ".join(problems))
        self.f.write(json.dumps(line, ensure_ascii=False) + "\n")
        self.f.flush()
        self.status[line["id"]] = line["status"]
        self.counts[line["status"]] += 1

    def save(self, tid, spans, cost_usd=None, latency_s=None):
        line = {"id": tid, "status": "ok", "spans": [as_span(s) for s in spans]}
        if cost_usd is not None:
            line["cost_usd"] = cost_usd
        if latency_s is not None:
            line["latency_s"] = latency_s
        self._line(line)

    def fail(self, tid, status="error", cost_usd=None, latency_s=None):
        if status not in RF.FAILURES:
            raise ValueError(f"failure status {status!r} is not one of {RF.FAILURES}")
        line = {"id": tid, "status": status, "spans": []}
        if cost_usd is not None:
            line["cost_usd"] = cost_usd
        if latency_s is not None:
            line["latency_s"] = latency_s
        self._line(line)

    def log(self, tid, **info):
        self.logs.mkdir(parents=True, exist_ok=True)
        with open(self.logs / f"{self.name}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": tid, "time": now(), **info}, ensure_ascii=False, default=str) + "\n")

    def count(self, **counters):
        """Add to counters reported in the meta file for the current split (e.g. unaligned strings)."""
        self.counts.update(counters)

    # ---- closing --------------------------------------------------------------------------------------------------

    def _write_meta(self):
        tmp = self.meta_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        tmp.replace(self.meta_path)

    def close(self):
        self.f.close()
        if self.split:
            info = self.meta["splits"][self.split]
            ids = [i for i in self.text]
            done = Counter(self.status.get(i) for i in ids)
            info["finished"] = now()
            info["ok"], info["failed"] = done.get("ok", 0), sum(v for k, v in done.items() if k not in ("ok", None))
            info["not_run"] = done.get(None, 0)
            this = {k: v for k, v in self.counts.items() if k not in RF.STATUSES}
            info["counters"] = dict(Counter(info.get("counters", {})) + Counter(this))
        self._write_meta()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
