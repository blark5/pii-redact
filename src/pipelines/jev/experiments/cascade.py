# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""A two-round cascade, simulated exactly from two existing word runs (questions don't see each other).

    uv run src/pipelines/jev/experiments/cascade.py V0 W3                       # tune; the default bands
    uv run src/pipelines/jev/experiments/cascade.py V0 W3 --band 0.3 0.9 --set check --skip

Round 1 asks every chunk with FIRST (cheap: e.g. V0, one question per value, no context). Chunks whose round-1 score is
inside [lo, hi] are asked again with SECOND (e.g. W3, ±3 chunks of context) in one more request, and take its score.
Skipped words (--skip) are asked in neither round.
Cost per ticket: FIRST's full cost + SECOND's state + SECOND's average question cost x the questions re-asked (only
for tickets that re-ask anything). Choose the band on tune; check it on check.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))    # jev/: design.py
import design as D  # noqa: E402
import score as SC  # noqa: E402
from score import S, load  # noqa: E402

BANDS = [(0.4, 0.8), (0.3, 0.9), (0.2, 0.95), (0.1, 0.98)]


def run(golds, v1, v2, hard, ratio, lo, hi):
    preds, cost, share = {}, [], []
    for g in golds:
        r1, r2 = v1["rows"][g.id], v2["rows"][g.id]
        p2 = {(c["start"], c["end"]): c["p"] for c in r2["chunks"]}
        spans, again = [], set()
        for c in r1["chunks"]:
            p = c["p"]
            if p > 0 and lo <= p <= hi:            # p = 0 only for a skipped word: never asked
                p = p2[(c["start"], c["end"])]
                again.add((c["start"], c["end"]))
            spans.append((c["start"], c["end"], "PERSON_NAME", p, "jev"))
        preds[g.id] = {"status": "ok", "spans": spans + hard.get(g.id, []), "bad": 0, "cost": None, "latency": None}
        f1, f2 = SC.full_tokens(r1, ratio), SC.full_tokens(r2, ratio)
        state = len(D.canon(D.state_of(g.text, v2["meta"]["config"]))) / D.CHARS_PER_TOKEN * (
            SC.ticket_ratio(r2, ratio) or 1.0)
        per_q = (f2 - state) / max(r2.get("questions_kept", r2["questions"]), 1)
        cost.append(f1 + (state + per_q * len(again) if again else 0.0))
        share.append(len(again) / max(len(r1["chunks"]), 1))
    sw = S.Sweep(golds, preds)
    t = S.operating_point(sw.points)
    h, cnt = dict(sw.points)[t], sw.counts(t)
    half = float(np.mean([cnt[("half", ty)] / cnt[("n", ty)] for ty in S.TYPES if cnt[("n", ty)]]))
    tok = float(np.mean(cost))
    return {"again": float(np.mean(share)), "t": t, "h": h, "half": half, "tok": tok}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("first")
    ap.add_argument("second")
    ap.add_argument("--band", nargs=2, type=float, metavar=("LO", "HI"), help="one band instead of the default list")
    ap.add_argument("--set", default="tune", choices=["tune", "confirm", "check"])
    ap.add_argument("--skip", nargs="?", const=str(HERE.parent / "skip_words.txt"), metavar="FILE")
    ap.add_argument("--jev-only", action="store_true")
    ap.add_argument("--scores", default=str(HERE / "scores"))
    a = ap.parse_args()
    ids = set(json.loads((HERE / "sets.json").read_text(encoding="utf-8"))[a.set])
    golds = [g for g in S.load_gold("dev") if g.id in ids]
    for g in golds:
        g.stratum = (g.label,)
    v1, v2 = SC.load_variant(a.first, a.set, a.scores), SC.load_variant(a.second, a.set, a.scores)
    if v1["kind"] != "word" or v2["kind"] != "word" or v1["agg"] or v2["agg"]:
        raise SystemExit("give two raw word variants")
    golds = [g for g in golds if SC.status(v1, g) == "ok" and SC.status(v2, g) == "ok"]
    if a.skip:
        skip = SC.load_skip(a.skip)
        for v in (v1, v2):
            SC.apply_skip(v, golds, skip)
    ratio = SC.pooled_ratio(a.scores)
    detect = load("v1_rules")
    hard = {} if a.jev_only else {g.id: [(s["start"], s["end"], s["type"], 1.0, s["source"])
                                         for s in detect(g.text) if s["score"] >= 1.0] for g in golds}
    print(f"set {a.set}: {len(golds)} tickets | round 1 {a.first}, round 2 {a.second}"
          + (f" | skip list {Path(a.skip).name}" if a.skip else ""))
    rows = [("round 1 only", 2.0, 2.0)] + [(f"[{lo:.2f}, {hi:.2f}]", lo, hi) for lo, hi in
                                            ([tuple(a.band)] if a.band else BANDS)] + [("round 2 for all", 1e-9, 1.0)]
    for label, lo, hi in rows:
        r = run(golds, v1, v2, hard, ratio, lo, hi)
        h = r["h"]
        print(f"  {label:16s} re-asked {100 * r['again']:5.1f}% | macro {100 * h['recall_macro']:5.1f}  ≥50% "
              f"{100 * r['half']:5.1f}  FPR {100 * h['standalone_fpr']:.2f}%  safe {100 * h['safe_tickets']:5.1f} | "
              f"{r['tok'] / 1000:5.1f}k tokens/ticket, ${1000 * r['tok'] * 0.042e-6:.3f}/1k tickets")


if __name__ == "__main__":
    sys.exit(main())
