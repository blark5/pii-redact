# /// script
# requires-python = "==3.12.*"
# dependencies = ["typesafe-sdk==0.7.6"]
# ///
"""Run one Jev system (an attempt): a folder here with an attempt.py, e.g. final/ (run "jev") or final_regex/ ("jev+regex").

    uv run src/pipelines/jev/run.py final --limit 20      # smoke test -> runs/jev.smoke.jsonl
    uv run src/pipelines/jev/run.py final                 # all of dev -> runs/jev.jsonl
    uv run src/pipelines/jev/run.py final --split test    # only the attempt chosen on dev, once
    then: uv run src/benchmark/evaluate.py jev && uv run src/benchmark/compare.py

An attempt (<folder>/attempt.py) defines:
    RUN_NAME = "jev"                the run's name (default: jev-<folder>, prefixed with regex-<variant>+ if REGEX)
    REGEX   = "v1_rules"            the regex variant in src/regex/ whose spans find() receives; None for no regex
                                    (find() gets [])
    MODEL   = "jev-1.14.0"          pinned, not jev-latest
    CONFIG  = {...}                 what else defines the attempt (written to the run's meta file)
    def find(text, regex_spans):    -> (spans, requests)
        spans:    [{"start", "end", "type", "score"?, "source"?}], the regex spans it keeps included
        requests: the req of every common.ask() call (cost, tokens, payload); [] if it asked nothing
    and its docstring, which becomes the run's note.

Requires TYPESAFE_API_KEY. A new attempt is a new folder: the run's config holds a hash of attempt.py (and the other .py
files of its folder) and of common.py, so a run whose code changed can't be resumed under the same name.
The ticket text goes to TypeSafe (US-hosted): synthetic tickets only.
"""

import argparse
import hashlib
import importlib.util
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(HERE))
import common  # noqa: E402
from lib.regexes import load  # noqa: E402
from lib.runs import Run  # noqa: E402

MAX_FAILS_IN_A_ROW = 5          # then stop: the API or the setup is broken, not the tickets


def load_attempt(name):
    folder = HERE / name
    path = folder / "attempt.py"
    if not path.exists():
        have = sorted(p.name for p in HERE.iterdir() if (p / "attempt.py").exists())
        raise SystemExit(f"no {path.relative_to(SRC)} (have: {', '.join(have) or 'none'})")
    spec = importlib.util.spec_from_file_location(f"jev_attempt_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(folder))     # an attempt may import its own helper files
    spec.loader.exec_module(mod)
    for k in ("REGEX", "MODEL", "CONFIG", "find"):
        if not hasattr(mod, k):
            raise SystemExit(f"{path.relative_to(SRC)} defines no {k}")
    h = hashlib.sha256()
    for p in sorted(folder.glob("*.py")) + [HERE / "common.py"]:
        h.update(p.name.encode() + b"\0" + p.read_bytes())
    return mod, h.hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("attempt", help="a folder here with an attempt.py, e.g. final")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--limit", type=int, help="only the first N tickets, under the run name <name>.smoke")
    ap.add_argument("--out", type=Path, help="write runs/ and logs/ under this folder instead of src (tests)")
    a = ap.parse_args()
    attempt = a.attempt.strip("/")
    att, sha = load_attempt(attempt)
    detect = load(att.REGEX) if att.REGEX else (lambda text: [])
    regex = "v1" if att.REGEX == "v1_rules" else att.REGEX
    prefix = f"regex-{regex}+" if att.REGEX else ""
    name = getattr(att, "RUN_NAME", None) or f"{prefix}jev-{attempt.replace('_', '-')}"
    name += ".smoke" if a.limit else ""
    where = {"runs": a.out / "runs", "logs": a.out / "logs"} if a.out else {}
    notes = [" ".join((att.__doc__ or "").split())] if att.__doc__ else []

    with Run(name, pipeline=f"pipelines/jev/{attempt}", regex=att.REGEX,
             config={"model": att.MODEL, "code_sha": sha, **att.CONFIG}, notes=notes, **where) as run:
        done = fails = in_a_row = 0
        cost = 0.0
        for t in run.tickets(a.split, limit=a.limit):
            t0 = time.perf_counter()
            regex_spans = [{k: s[k] for k in ("start", "end", "type", "score", "source")} for s in detect(t["text"])]
            try:
                spans, reqs = att.find(t["text"], regex_spans)
            except common.SETUP_ERRORS:
                raise                   # bad key, no access, unknown model: every ticket would fail the same way
            except common.TICKET_ERRORS as e:
                run.fail(t["id"], "api_error", latency_s=round(time.perf_counter() - t0, 3))
                run.log(t["id"], error=repr(e), status=getattr(e, "status", None),
                        request_id=getattr(e, "request_id", None))
                fails += 1
                in_a_row += 1
                if in_a_row >= MAX_FAILS_IN_A_ROW:
                    raise SystemExit(f"{in_a_row} API errors in a row, stopped (see logs/{name}.jsonl). "
                                     "Run the same command again to resume.")
                continue
            in_a_row = 0
            c = sum(r.get("cost_usd", 0.0) for r in reqs)
            run.save(t["id"], spans, cost_usd=c, latency_s=round(time.perf_counter() - t0, 3))
            run.log(t["id"], requests=reqs)
            run.count(requests=sum(1 for r in reqs if r.get("questions")),
                      questions=sum(len(r.get("questions", {})) for r in reqs),
                      input_tokens=sum(r.get("input_tokens", 0) for r in reqs))
            done += 1
            cost += c
    print(f"-> {run.path} ({done} tickets written, {fails} failed, ${cost:.4f})")


if __name__ == "__main__":
    main()
