# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.5.5", "numba==0.68.1", "scikit-learn==1.9.1"]
# ///
"""Train the learned scorer on dev and write the run pii-tracer (dev and test). CPU, a few minutes.

    uv run src/pipelines/pii_tracer/train.py            # -> data/model.pkl, data/pii-tracer.jsonl

Needs data/pii-tracer-scored/raw.jsonl (run_tracer.py on a GPU, then tracer_decode.py scored). Steps:
1. Regex input: the regex (src/regex/v1_rules, hard hits 1.0, soft 0.5) on every ticket -> data/rules/hard+soft.jsonl.
2. Dev, cross-fitted: 5 ticket folds; each fold's tickets are scored by a model trained on the other four
   (stack.crossfit). These probabilities are the run's dev lines, so no dev ticket is scored by a model that saw it.
3. Test: one more model trained on all dev tickets (the final model, saved as data/model.pkl) scores every test ticket.
4. The run is written to data/ and compared with src/runs/pii-tracer.jsonl when that file is there.
   Spans below a probability of 0.002 are left out, as in the saved run. evaluate.py then picks the cutoff on dev.
"""

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]
sys.path[:0] = [str(HERE), str(SRC)]
import stack  # noqa: E402  (first: it sets the thread limits)
from core import DATA, folds, load  # noqa: E402
from lib.regexes import load as load_regex  # noqa: E402

NAME = "pii-tracer"
FLOOR = 0.002


def jsonl(path):
    return {r["id"]: r for r in (json.loads(x) for x in open(path, encoding="utf-8") if x.strip())}


def tickets(split):
    return [json.loads(x) for x in open(SRC / f"benchmark/data/{split}.input.jsonl", encoding="utf-8") if x.strip()]


def as_dicts(spans):
    return [{"start": int(a), "end": int(b), "type": ty, "score": float(sc), "source": src} for a, b, ty, sc, src in spans]


def same(a, b):
    key = lambda s: (s["start"], s["end"], s["type"], s.get("source"))      # noqa: E731
    return len(a) == len(b) and all(key(x) == key(y) and abs(x["score"] - y["score"]) <= 1e-6
                                    for x, y in zip(sorted(a, key=key), sorted(b, key=key)))


def main():
    t0 = time.time()
    tracer_path = DATA / "pii-tracer-scored/raw.jsonl"
    if not tracer_path.exists():
        raise SystemExit(f"no {tracer_path}: run run_tracer.py (GPU), then tracer_decode.py scored")
    dev, test = tickets("dev"), tickets("test")

    detect = load_regex("v1_rules")
    keep = ("start", "end", "type", "score", "source")
    rules_path = DATA / "rules/hard+soft.jsonl"
    rules_path.parent.mkdir(parents=True, exist_ok=True)
    with open(rules_path, "w", encoding="utf-8") as f:
        for t in dev + test:
            spans = [{k: s[k] for k in keep} for s in detect(t["text"])]
            f.write(json.dumps({"id": t["id"], "status": "ok", "spans": spans}, ensure_ascii=False) + "\n")
    print(f"1. regex on {len(dev) + len(test)} tickets -> {rules_path.relative_to(SRC)}")

    D = load()
    X = stack.features(D, stack.DEFAULT)
    P = stack.crossfit(D, X, F=folds(D), final=True)
    P.golds = D.golds
    stack.save_model(P, X, stack.DEFAULT, thresholds={})
    dev_lines = stack.snapshot(D, P.p, P.types, floor=FLOOR)
    print(f"2. features {X.x.shape[0]} tokens x {X.x.shape[1]} columns; 5 fold models + the final one "
          f"-> {stack.MODEL.relative_to(SRC)} ({time.time() - t0:.0f}s)")

    tracer, rules = jsonl(tracer_path), jsonl(rules_path)
    out = stack.apply(stack.load_model(), test, {t["id"]: tracer[t["id"]]["spans"] for t in test},
                      {t["id"]: rules[t["id"]]["spans"] for t in test}, production=True)
    print(f"3. final model on {len(test)} test tickets")

    lines = {i: {"id": i, "status": "ok", "spans": as_dicts(r["spans"])} for i, r in dev_lines.items()}
    lines.update({i: {"id": i, "status": "ok", "spans": as_dicts(s for s in r["spans"] if s[3] >= FLOOR)} for i, r in out.items()})
    path = DATA / f"{NAME}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for t in dev + test:
            f.write(json.dumps(lines[t["id"]], ensure_ascii=False) + "\n")
    print(f"4. -> {path.relative_to(SRC)} ({time.time() - t0:.0f}s)")

    saved = SRC / "runs" / f"{NAME}.jsonl"
    if saved.exists():
        ref = jsonl(saved)
        for split, ts in (("dev", dev), ("test", test)):
            bad = [t["id"] for t in ts if not same(lines[t["id"]]["spans"], ref[t["id"]]["spans"])]
            print(f"   {split}: {'identical to' if not bad else f'{len(bad)} tickets differ from'} {saved.relative_to(SRC)}"
                  + (f", e.g. {bad[:3]}" if bad else ""))


if __name__ == "__main__":
    main()
