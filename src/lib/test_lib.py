# /// script
# requires-python = "==3.12.*"
# dependencies = []
# ///
"""Checks of lib/: the run writer (runs.py), the regex loader and regex/v1_rules.

    uv run src/lib/test_lib.py          # a few seconds
"""

import json
import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from lib.align import occurrences  # noqa: E402
from lib.regexes import available, load  # noqa: E402
from lib.runs import Run  # noqa: E402


def lines(path):
    return [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]


def make_data(d):
    d.mkdir(parents=True)
    rows = [{"id": "a", "text": "Ann's phone is 0501234567."}, {"id": "b", "text": "Nothing here."},
            {"id": "c", "text": "Mail bob@example.com"}]
    (d / "dev.input.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def test_run_write_resume_refuse():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        make_data(tmp / "data")
        kw = dict(runs=tmp / "runs", data=tmp / "data", logs=tmp / "logs")
        cfg = {"model": "m1"}
        with Run("r", cfg, pipeline="p", regex="v1_rules", **kw) as run:
            got = list(run.tickets("dev"))
            assert [t["id"] for t in got] == ["a", "b", "c"] and set(got[0]) == {"id", "text"}
            run.save("a", [(0, 3, "PERSON_NAME"), {"start": 15, "end": 25, "type": "PHONE", "score": 0.9, "source": "x"}],
                     cost_usd=0.001, latency_s=0.5)
            run.save("b", [])
            run.fail("c", "api_error")
            run.log("c", raw="HTTP 500")
            run.count(unaligned=2)
            for bad in ([(3, 1, "PHONE")], [(0, 3, "NAME")], [(0, 99, "PHONE")], [(0, 3, "PHONE", 2.0)]):
                try:
                    run.save("b", bad)
                    raise AssertionError(f"invalid span accepted: {bad}")
                except ValueError:
                    pass
            try:
                run.fail("b", "nothing")
                raise AssertionError("unknown failure status accepted")
            except ValueError:
                pass
        out = lines(tmp / "runs/r.jsonl")
        assert [x["status"] for x in out] == ["ok", "ok", "api_error"]
        assert out[0]["spans"][0] == {"start": 0, "end": 3, "type": "PERSON_NAME"}        # no score: optional
        assert out[0]["cost_usd"] == 0.001 and out[1]["spans"] == []
        meta = json.loads((tmp / "runs/r.meta.json").read_text())
        assert meta["config"] == cfg and meta["pipeline"] == "p" and meta["regex"] == "v1_rules"
        assert meta["splits"]["dev"]["ok"] == 2 and meta["splits"]["dev"]["failed"] == 1
        assert meta["splits"]["dev"]["counters"] == {"unaligned": 2}
        assert lines(tmp / "logs/r.jsonl")[0]["raw"] == "HTTP 500"

        # resume: only the failed ticket comes back; the new line replaces it
        with Run("r", cfg, pipeline="p", regex="v1_rules", **kw) as run:
            again = [t["id"] for t in run.tickets("dev")]
            assert again == ["c"], again
            run.save("c", [(5, 20, "EMAIL")])
        meta = json.loads((tmp / "runs/r.meta.json").read_text())
        assert meta["splits"]["dev"]["ok"] == 3 and meta["splits"]["dev"]["failed"] == 0
        with Run("r", cfg, pipeline="p", regex="v1_rules", **kw) as run:
            assert list(run.tickets("dev")) == []

        # a different setting under the same name is refused
        for change in ({"config": {"model": "m2"}}, {"pipeline": "q"}, {"regex": "other"}):
            args = {"config": cfg, "pipeline": "p", "regex": "v1_rules", **change}
            try:
                Run("r", args["config"], pipeline=args["pipeline"], regex=args["regex"], **kw)
                raise AssertionError(f"resume with a changed {change} accepted")
            except SystemExit:
                pass
        for bad in ("a/b", "a b", ".x", ""):
            try:
                Run(bad, cfg, pipeline="p", **kw)
                raise AssertionError(f"run name {bad!r} accepted")
            except ValueError:
                pass


def test_align_basics():
    assert occurrences("Ann", "Ann and Ann") == [(0, 3), (8, 11)]
    assert occurrences("UA21 3223", "IBAN UA213223 ok") == [(5, 13)]          # whitespace folded
    assert occurrences("12", "call 0501234567", whole=True) == []              # glued to digits: dropped
    assert occurrences("  ", "a  b") == []


def test_regex_v1_rules_same_as_saved_run():
    """regex/v1_rules gives exactly the spans of the saved run runs/regex.jsonl, on every ticket."""
    assert "v1_rules" in available()
    assert load("v1_rules") is load("v1_rules")          # loaded once
    path = SRC / "runs" / "regex.jsonl"
    if not path.exists():
        print("  skipped: unpack the runs first (tar -xzf src/runs/runs.tar.gz -C src/runs)")
        return
    detect = load("v1_rules")
    saved = {r["id"]: r for r in lines(path)}
    texts = {r["id"]: r["text"] for split in ("dev", "test") for r in lines(SRC / f"benchmark/data/{split}.input.jsonl")}
    keep = ("start", "end", "type", "score", "source")
    for i, text in texts.items():
        assert [{k: s[k] for k in keep} for s in detect(text)] == [{k: s[k] for k in keep} for s in saved[i]["spans"]], i
    print(f"  v1_rules = runs/regex.jsonl on {len(texts)} tickets")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
