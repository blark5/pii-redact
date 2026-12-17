"""Snapshot files: one JSONL file of system output per ticket, plus manifest.json. run_tracer.py records one snapshot per
decoder bias with Recorder; tracer_decode.py reads and writes them with read() and write().

A span is a dict {start, end, type, score?, source?, ...} or a tuple (start, end, type[, score[, source]]). A failed call
is saved with status="api_error" or "parse_error" and no spans.
"""

import json
import re
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "data"
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")
STATUSES = {"ok", "api_error", "parse_error"}
MODES = ("new", "resume", "overwrite")


def norm_span(s):
    if isinstance(s, dict):
        d = dict(s)
    else:
        keys = ("start", "end", "type", "score", "source")
        d = {k: v for k, v in zip(keys, s) if v is not None}
    a, b = d.get("start"), d.get("end")
    if not (isinstance(a, int) and isinstance(b, int) and a < b):
        raise ValueError(f"bad span offsets: {s!r}")
    return d


class Recorder:
    """mode: "new" (refuse to touch a run that has snapshots), "resume" (append; has() skips done tickets; the
    config must match), "overwrite" (delete the run's snapshots and trace first).

    A ticket is done in a snapshot when its last line there is "ok": a failure is retried on resume, and the retry's
    line, appended later, is the one the evaluator and read() keep."""

    def __init__(self, run, config=None, mode="new", root=RUNS):
        if not NAME.match(run):
            raise ValueError(f"run name {run!r}: use letters, digits, . _ + -")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        self.dir = Path(root) / run
        self.manifest_path = self.dir / "manifest.json"
        existing = sorted(self.dir.glob("*.jsonl")) if self.dir.exists() else []
        if existing and mode == "new":
            raise FileExistsError(f"{self.dir} already has snapshots: use mode='resume' or 'overwrite', or a new name")
        if mode == "overwrite":
            for p in existing:
                p.unlink()
            self.manifest_path.unlink(missing_ok=True)
            (self.dir / "operating_points.json").unlink(missing_ok=True)  # dev picks belong to the old snapshots
        self.dir.mkdir(parents=True, exist_ok=True)
        if self.manifest_path.exists():
            self.manifest = json.loads(self.manifest_path.read_text())
            if config is not None and self.manifest.get("config") != config:
                raise ValueError(f"resuming {run} with a different config; start a new run instead")
        else:
            self.manifest = {"run": run, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "config": config,
                             "snapshots": []}
            self._write_manifest()
        self.done = defaultdict(set)
        for name in self.manifest["snapshots"]:
            p = self.dir / f"{name}.jsonl"
            if p.exists():
                self.done[name] = {tid for tid, r in read(p).items() if r.get("status", "ok") == "ok"}
        self._files = {}

    def _write_manifest(self):
        self.manifest_path.write_text(json.dumps(self.manifest, ensure_ascii=False, indent=1) + "\n")

    def has(self, snapshot, ticket_id):
        return ticket_id in self.done[snapshot]

    def save(self, snapshot, ticket_id, spans=(), status="ok", cost_usd=None, latency_s=None, **extra):
        if not NAME.match(snapshot) or snapshot == "trace":
            raise ValueError(f"snapshot name {snapshot!r}: use letters, digits, . _ + -; 'trace' is reserved")
        if status not in STATUSES:
            raise ValueError(f"status must be one of {sorted(STATUSES)}")
        rec = {"id": ticket_id, "status": status, "spans": [norm_span(s) for s in spans] if status == "ok" else []}
        if cost_usd is not None:
            rec["cost_usd"] = cost_usd
        if latency_s is not None:
            rec["latency_s"] = latency_s
        rec.update(extra)
        if snapshot not in self._files:
            if snapshot not in self.manifest["snapshots"]:
                self.manifest["snapshots"].append(snapshot)
                self._write_manifest()
            self._files[snapshot] = open(self.dir / f"{snapshot}.jsonl", "a", encoding="utf-8")
        f = self._files[snapshot]
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        if status == "ok":
            self.done[snapshot].add(ticket_id)
        else:
            self.done[snapshot].discard(ticket_id)

    def log(self, ticket_id, **fields):
        """Free-form trace (request payloads, request ids, raw answers) so any case can be rerun. Not scored."""
        if "trace" not in self._files:
            self._files["trace"] = open(self.dir / "trace.jsonl", "a", encoding="utf-8")
        self._files["trace"].write(json.dumps({"id": ticket_id, **fields}, ensure_ascii=False, default=str) + "\n")
        self._files["trace"].flush()

    def close(self):
        for f in self._files.values():
            f.close()
        self._files = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ---- offline combinations -------------------------------------------------------------------------------------------

def read(path):
    """{ticket id: its last line}, as the evaluator reads a snapshot."""
    return {r["id"]: r for r in (json.loads(line) for line in open(path, encoding="utf-8") if line.strip())}


def write(path, snap, how):
    path = Path(path)
    if not NAME.match(path.stem) or path.stem == "trace" or path.suffix != ".jsonl":
        raise ValueError(f"output must be <name>.jsonl with name of letters, digits, . _ + -: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for tid in sorted(snap):
            f.write(json.dumps(snap[tid], ensure_ascii=False) + "\n")
    mp = path.parent / "manifest.json"
    m = json.loads(mp.read_text()) if mp.exists() else {"run": path.parent.name, "config": None, "snapshots": []}
    if path.stem not in m["snapshots"]:
        m["snapshots"].append(path.stem)
    m.setdefault("derived", {})[path.stem] = how
    mp.write_text(json.dumps(m, ensure_ascii=False, indent=1) + "\n")
    print(f"{len(snap)} tickets -> {path}")
