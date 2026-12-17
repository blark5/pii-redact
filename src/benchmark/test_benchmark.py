# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.5.5", "matplotlib==3.11.2"]
# ///
"""Checks of the benchmark: the data files, the run format, and the dev/test protocol.

    uv run src/benchmark/test_benchmark.py          # a few seconds
"""

import hashlib
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as E  # noqa: E402
import runformat as RF  # noqa: E402
import scoring as S  # noqa: E402

SRC = HERE.parent
ROOT = SRC.parent


def test_types():
    assert RF.TYPES == S.TYPES


def test_check_line():
    text = "Call Ann at +380501234567."
    good = {"id": "x", "status": "ok", "spans": [{"start": 5, "end": 8, "type": "PERSON_NAME"},
                                                 {"start": 12, "end": 25, "type": "PHONE", "score": 0.9, "source": "llm"}]}
    assert RF.check_line(good, text) == []
    assert RF.check_line({"id": "x", "status": "ok", "spans": []}, text) == []
    assert RF.check_line({"id": "x", "status": "api_error", "spans": []}, text) == []
    bad = [
        {"id": "x", "status": "ok", "spans": [{"start": 5, "end": 5, "type": "PERSON_NAME"}]},          # empty span
        {"id": "x", "status": "ok", "spans": [{"start": 20, "end": 99, "type": "PHONE"}]},               # past the end
        {"id": "x", "status": "ok", "spans": [{"start": 5, "end": 8, "type": "NAME"}]},                  # unknown type
        {"id": "x", "status": "ok", "spans": [{"start": 5, "end": 8, "type": "PERSON_NAME", "score": 1.5}]},
        {"id": "x", "status": "ok", "spans": [{"start": 5.0, "end": 8, "type": "PERSON_NAME"}]},         # float offset
        {"id": "x", "status": "api_error", "spans": [{"start": 5, "end": 8, "type": "PERSON_NAME"}]},    # failed + spans
        {"id": "x", "status": "done", "spans": []},
        {"id": "x", "status": "ok"},
        {"id": "x", "status": "ok", "spans": [], "cost_usd": -1},
    ]
    for line in bad:
        assert RF.check_line(line, text), line


def test_data():
    rows = [json.loads(x) for x in open(ROOT / "data/dataset.jsonl", encoding="utf-8")]
    sp = json.loads((HERE / "split.json").read_text())
    strata = {i: list(k) for k, ids in S.strata(rows).items() for i in ids}
    for split in S.SPLITS:
        gold = [json.loads(x) for x in open(HERE / f"data/{split}.gold.jsonl", encoding="utf-8")]
        inp = [json.loads(x) for x in open(HERE / f"data/{split}.input.jsonl", encoding="utf-8")]
        want = [r for r in rows if r["id"] in set(sp[split])]                 # dataset order
        assert [g["id"] for g in gold] == [r["id"] for r in want] == [x["id"] for x in inp], split
        assert all(set(x) == {"id", "text"} for x in inp), "input files must hold id and text only"
        for g, r, x in zip(gold, want, inp):
            assert g["text"] == r["text"] == x["text"]
            assert g["spans"] == r["spans"] and g["negatives"] == r["negatives"]
            assert g["meta"]["split"] == split and g["meta"]["stratum"] == strata[g["id"]]
    build = json.loads((HERE / "data/build.json").read_text())
    assert build["dataset"]["sha256"] == hashlib.sha256((ROOT / "data/dataset.jsonl").read_bytes()).hexdigest(), \
        "data/dataset.jsonl changed since build.py: run it again (and evaluate every run again)"


def test_one_point_and_test_protocol():
    """A run without scores is one point; a test evaluation needs the dev cutoff and refuses a changed run."""
    golds = S.load_gold("dev")
    lines = {g.id: {"id": g.id, "status": "ok", "spans": [{"start": s["start"], "end": s["end"], "type": s["type"]}
                                                           for s in g.spans[:1]]} for g in golds}
    preds = {g.id: {"status": "ok", "spans": [(s["start"], s["end"], s["type"], 1.0, None) for s in g.spans[:1]],
                    "bad": 0, "cost": None, "latency": None} for g in golds}
    sweep = S.Sweep(golds, preds)
    assert not sweep.scored
    t, how, _ = E.choose_cutoff("x", sweep, "dev", S.BUDGET, lines, golds)
    assert how.startswith("one point")
    with tempfile.TemporaryDirectory() as tmp:
        E.RESULTS = Path(tmp)
        preds2 = {i: {**p, "spans": [(a, b, ty, 0.5 + 0.5 * (n % 2), src) for a, b, ty, _, src in p["spans"]]}
                  for n, (i, p) in enumerate(preds.items())}     # two score values over the tickets: a curve
        sw2 = S.Sweep(golds, preds2)
        assert sw2.scored
        try:
            E.choose_cutoff("x", sw2, "test", S.BUDGET, lines, golds)
            raise AssertionError("a test evaluation without a dev cutoff must be refused")
        except SystemExit:
            pass
        d = Path(tmp) / "x" / "dev"
        d.mkdir(parents=True)
        (d / E.OP_FILE).write_text(json.dumps({"threshold": 0.5, "budget": S.BUDGET, "dev_fingerprint": E.fingerprint(lines, golds)}))
        assert E.choose_cutoff("x", sw2, "test", S.BUDGET, lines, golds)[0] == 0.5
        changed = {**lines, golds[0].id: {**lines[golds[0].id], "spans": []}}
        try:
            E.choose_cutoff("x", sw2, "test", S.BUDGET, changed, golds)
            raise AssertionError("a run whose dev lines changed must be refused on test")
        except SystemExit:
            pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
