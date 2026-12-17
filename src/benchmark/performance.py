# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.5.5"]
# ///
"""One page that compares two systems, on dev and on test: src/benchmark/performance.html. Two pickers choose
the systems (DEFAULT: Jev, cutoff for relaxed recall, against PII-Tracer + regex); every number, chart and the ticket
viewer follow them. Differences are paired (same resampled tickets), for every pair of SYSTEMS.

    uv run src/benchmark/performance.py          # about a minute per split with lines; reads runs/*.jsonl, calls nothing

The systems are listed in SYSTEMS below: a run (src/runs/<run>.jsonl) and how its cutoff is chosen. To show another
run, change the run names there. A run file holds lines of both splits; the page shows a
split for a system once the run has a line for every ticket of that split (benchmark/data/<split>.gold.jsonl); failed
tickets count as nothing hidden and are reported. Before that it says "not run on test yet", or how far the run is.

Cutoffs (spans with score >= cutoff are hidden) are always chosen on dev and reused unchanged on test:
    "macro"    the benchmark's operating point, as evaluate.py chooses it: best macro recall with loss <= 1%
    "relaxed"  among cutoffs with loss <= 1%, the best relaxed macro recall (>= 50% of an item hidden); then the lowest-
               loss cutoff whose relaxed macro recall is within RELAXED_TOL of that best. Searched over the sweep's own
               thresholds and RELAXED_GRID.
A run without scores is one point and needs no cutoff. Every number comes from scoring.py (the same functions and
bootstrap draws as evaluate.py); dev numbers at the operating point are checked against results/<run>/dev/metrics.json.
The design is in performance_template.html (the data replaces /*DATA*/null). The ticket viewer holds every ticket of each
split that some system was run on: per system only the missed items and the hidden normal text (the page derives the
rest), and the ticket texts gzipped, which the browser unpacks itself. The page stays one offline file.
"""

import base64
import bisect
import datetime
import gzip
import hashlib
import json
import tempfile
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evaluate import OP_FILE, RESULTS, RUNS, fingerprint, read_lines  # noqa: E402
from scoring import (BOOT_REPS, BUDGET, K_SPILL, MIN_N, PAUC_SPAN, SPLITS, TYPES, Sweep, boot_headline,  # noqa: E402
                     headline, headline_arr, load_gold, load_snapshot, operating_point, ratio, weights)

# The systems the pickers offer, in this order. key: a short id; label: the name readers see; run: runs/<run>.jsonl;
# cutoff: "macro" or "relaxed" (see the docstring); what: one short line on what it is (the run's skip list, meta config
# "skip_list", is added). The page opens on DEFAULT: the system reviewed, and the one it is compared with.
SYSTEMS = [
    {"key": "jev-macro", "label": "Jev, standard cutoff", "run": "jev", "cutoff": "macro",
     "what": "Cutoff tuned for standard recall."},
    {"key": "jev-relaxed", "label": "Jev, relaxed cutoff", "run": "jev", "cutoff": "relaxed",
     "what": "Cutoff tuned for relaxed recall."},
    {"key": "regex", "label": "Regex", "run": "regex", "cutoff": "macro",
     "what": "Regex rules only."},
    {"key": "tracer", "label": "PII-Tracer + regex", "run": "pii-tracer", "cutoff": "macro",
     "what": "Regex + PII-Tracer + learned scorer."},
    {"key": "jev-regex", "label": "Jev + regex", "run": "jev+regex", "cutoff": "macro",
     "what": "Jev answers plus regex hits."},
]
DEFAULT = ("jev-relaxed", "tracer")
RELAXED_TOL = 0.0005                                    # 0.05 points of relaxed macro recall
RELAXED_GRID = [round(0.30 + 0.01 * i, 2) for i in range(69)]   # 0.30 .. 0.98
CURVE_MAX_FPR = 2.5 * PAUC_SPAN * BUDGET                # curve points beyond this loss are not drawn
DIFF_KEYS = ["recall_macro", "recall_macro_half", "recall_micro", "standalone_fpr", "safe_tickets", "precision"]
LANG = {"uk+en": "Ukrainian with English terms", "uk": "Ukrainian", "en": "English", "ru+en": "Russian with English terms",
        "en+uk": "English with some Ukrainian", "uk+ru-quote": "Ukrainian quoting Russian", "uk+ru/surzhyk": "Ukrainian-Russian mix"}
GEN = {"gemini": "Written by Gemini", "claude": "Written by Claude"}
OUT = HERE / "performance.html"


# ---- one ticket as a system shows it ------------------------------------------------------------------------------

def utf16(text):
    """Code-point offset -> offset in JavaScript's UTF-16 string (an emoji takes two units there)."""
    extra = np.cumsum([0] + [ord(c) > 0xFFFF for c in text])
    return lambda i: int(i + extra[i])


def ticket_view(g, pred, t, ok, js):
    """[missed, runs, lost] for the viewer, at cutoff t (ok: the item flags score_ticket gave at t).
    missed: flat [item, hidden letters/digits, all letters/digits] for each item not protected; the page derives
    "partly hidden" (at least half hidden: relaxed recall accepts it) from the two counts.
    runs: flat [gap, length, class] of hidden normal text outside items, in UTF-16 units from the end of the previous
    run: class 1 = hidden next to PII (spill, free), 3 = hidden on its own (loss). Spaces and punctuation inside a hidden
    region take the class of the word before, lost: standalone words (the loss of this ticket)."""
    text, n = g.text, len(g.text)
    kept = sorted(((a, b) for a, b, _, sc, _ in pred["spans"] if sc >= t), key=lambda s: s)
    mask, regions = bytearray(n), []
    for a, b in kept:
        mask[a:b] = b"\x01" * (b - a)
        if regions and (a <= regions[-1][1] or not text[regions[-1][1]:a].strip()):
            regions[-1][1] = max(regions[-1][1], b)
        else:
            regions.append([a, b])
    starts = [a for a, _ in regions]
    red = [1 in mask[a:b] for a, b in g.toks]
    region = [bisect.bisect_right(starts, a + mask[a:b].index(1)) - 1 if r else -1 for (a, b), r in zip(g.toks, red)]
    near = defaultdict(list)
    for i, r in enumerate(region):
        if r >= 0 and g.tok_item[i] >= 0:
            near[r].append(i)
    cls, lost, in_item = [0] * n, 0, bytearray(n)
    for i, (a, b) in enumerate(g.toks):
        if g.tok_item[i] < 0 and red[i]:
            alone = not any(g.tok_chunk[j] == g.tok_chunk[i] or abs(j - i) <= K_SPILL for j in near[region[i]])
            lost += alone
            cls[a:b] = [3 if alone else 1] * (b - a)
    for s in g.spans:
        cls[s["start"]:s["end"]] = [1] * (s["end"] - s["start"])
        in_item[s["start"]:s["end"]] = b"\x01" * (s["end"] - s["start"])
    for a, b in regions:
        for i in range(a, b):
            if cls[i] == 0:
                cls[i] = cls[i - 1] if i > a else next((cls[k] for k in range(i, b) if cls[k]), 0)
    runs, i, end = [], 0, 0
    while i < n:
        k = 0 if in_item[i] else cls[i]
        if not k:
            i += 1
            continue
        j = i
        while j < n and not in_item[j] and cls[j] == k:
            j += 1
        a, b = js(i), js(j)
        runs += [a - end, b - a, k]
        end, i = b, j
    missed = []
    for i, o in enumerate(ok):
        if not o:
            pos = g.item_alnum[i]
            missed += [i, sum(mask[p] for p in pos), len(pos)]
    return [missed, runs, lost]


def packed(texts):
    """The ticket texts as base64 of gzipped JSON: about a third of their size. The page unpacks them with the
    browser's own DecompressionStream, so the file stays one offline page."""
    raw = json.dumps(texts, ensure_ascii=False).encode("utf-8")
    return base64.b64encode(gzip.compress(raw, 9, mtime=0)).decode("ascii")


def place(hard):
    return {"-": "Ordinary place"}.get(hard, hard.replace("_", " ").capitalize())


def no_nan(x):
    """NaN (a recall with nothing to find) -> None, so that it is null in JSON."""
    if isinstance(x, dict):
        return {k: no_nan(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [no_nan(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if x != x else float(x)
    return x


# ---- cutoffs ------------------------------------------------------------------------------------------------------

def point_at(sweep, t):
    sweep.add(t)
    return headline_arr(sweep.M[t].sum(0))


def relaxed_cutoff(sweep, budget=BUDGET):
    """Among cutoffs with loss <= budget, the best relaxed macro recall; then the lowest-loss cutoff within
    RELAXED_TOL of it (ties: the higher relaxed recall, then the higher cutoff)."""
    ts = sorted(set(sweep.ts) | set(RELAXED_GRID))
    pts = {t: point_at(sweep, t) for t in ts}
    fits = [t for t in ts if pts[t]["standalone_fpr"] <= budget]
    if not fits:
        return min(ts, key=lambda t: pts[t]["standalone_fpr"])
    best = max(pts[t]["recall_macro_half"] for t in fits)
    near = [t for t in fits if pts[t]["recall_macro_half"] >= best - RELAXED_TOL]
    return min(near, key=lambda t: (pts[t]["standalone_fpr"], -pts[t]["recall_macro_half"], -t))


def dev_cutoff(name, rule, sweep, lines, golds):
    """The cutoff chosen on dev, or None for a run without scores (one point). The macro one must equal what
    evaluate.py saved (when the run is unchanged since)."""
    if not sweep.scored:
        return None
    if rule == "relaxed":
        return relaxed_cutoff(sweep)
    t = operating_point(sweep.points, BUDGET)
    op = RESULTS / name / "dev" / OP_FILE
    if op.exists():
        saved = json.loads(op.read_text(encoding="utf-8"))
        if saved["dev_fingerprint"] == fingerprint(lines, golds) and saved["budget"] == BUDGET:
            assert saved["threshold"] == t, f"{name}: dev cutoff {t} here, {saved['threshold']} in {op}"
        else:
            print(f"  note: {op} is from older dev lines of {name}; using the cutoff chosen here ({t:g})")
    return t


# ---- one system on one split --------------------------------------------------------------------------------------

def summarise(sweep, t, W, golds):
    """The numbers of one run at cutoff t, as the page shows them."""
    sweep.add(t)
    per, M = sweep.per[t], sweep.M[t]
    c = sum(per, Counter())
    h, ci = headline(c), boot_headline(M, W)
    num = lambda k: {"v": h[k], "lo": ci[k][0], "hi": ci[k][1]}         # noqa: E731
    with np.errstate(invalid="ignore", divide="ignore"):
        strict = float(np.nanmean([ratio(c["strict", ty], c["n", ty]) for ty in TYPES]))
    groups = [{"group": grp, "name": names.get(v, v), "n": c["sn", key, v], "found": c["sp", key, v]}
              for grp, key, names in (("Language", "language", LANG), ("Ticket", "generator", GEN))
              for v in sorted({k[2] for k in c if isinstance(k, tuple) and k[:2] == ("sn", key)})]
    groups += [{"group": "Where the PII is", "name": place(v), "n": c["sn", "hard", v], "found": c["sp", "hard", v]}
               for v in sorted({k[2] for k in c if isinstance(k, tuple) and k[:2] == ("sn", "hard")}) if "only" not in v]
    decoys = [{"name": k[1].replace("_", " ").replace("unplanned/", "other, "), "n": n, "hidden": c["dd", k[1]]}
              for k, n in c.items() if isinstance(k, tuple) and k[0] == "dn"]
    return {
        "cutoff": t, "recall": num("recall_macro"), "relaxed": num("recall_macro_half"), "micro": num("recall_micro"),
        "strict": strict, "loss": num("standalone_fpr"), "safe": num("safe_tickets"), "precision": num("precision"),
        "items": sum(c["n", ty] for ty in TYPES),
        "missed": sum(c["n", ty] - c["prot", ty] for ty in TYPES),
        "missed_relaxed": sum(c["n", ty] - c["half", ty] for ty in TYPES),
        "tickets_pii": c["tix_pii"], "tickets_leak": c["tix_pii"] - c["tix_safe"],
        "lost_words": (c["sa_decoy"] + c["sa_other"]) / len(golds),
        "failed": c["failed"], "missing": c["missing"],
        "cost": ratio(c["cost_sum"], c["cost_n"]) if c["cost_n"] else None,
        "types": [{"name": ty, "n": c["n", ty], "found": c["prot", ty], "half": c["half", ty], "strict": c["strict", ty],
                   **num(f"recall/{ty}")} for ty in TYPES],
        "groups": [x for x in groups if x["n"] >= MIN_N],
        "decoys": sorted([d for d in decoys if d["n"] >= MIN_N], key=lambda d: d["name"]),
    }, h, ci


def check_results(name, split, res, h, ci, lines, golds):
    """At the operating point, the numbers must equal evaluate.py's metrics.json, when the run's lines for this split
    are the ones it evaluated (its split fingerprint: lines of the other split added since don't matter)."""
    f = RESULTS / name / split / "metrics.json"
    if not f.exists():
        return "no results/<run>/<split>/metrics.json to check against"
    m = json.loads(f.read_text(encoding="utf-8"))
    if m["split_fingerprint"] != fingerprint(lines, golds):
        return "metrics.json is from other lines of the run: not checked"
    assert m["threshold"] == res["cutoff"], (name, split, m["threshold"], res["cutoff"])
    for k, v in h.items():
        w = m["headline"].get(k)
        assert (w is None and v != v) or w == v, (name, split, k, v, w)
        if m["ci"] and k in ci and w is not None:
            assert list(ci[k]) == list(m["ci"][k]), (name, split, k, ci[k], m["ci"][k])
    return "matches metrics.json exactly"


def curve(sweep):
    """[[cutoff, loss, macro recall, relaxed macro recall]] over every cutoff evaluated, highest cutoff first."""
    if not sweep.scored:
        return []
    out = []
    for t in sorted(sweep.M, reverse=True):
        p = headline_arr(sweep.M[t].sum(0))
        out.append([t, round(float(p["standalone_fpr"]), 7), round(float(p["recall_macro"]), 6),
                    round(float(p["recall_macro_half"]), 6)])
    keep = [q for q in out if q[1] <= CURVE_MAX_FPR]
    return keep + [q for q in out if q[1] > CURVE_MAX_FPR][:1]


# ---- runs ---------------------------------------------------------------------------------------------------------

def run_info(name, tmp):
    """The run as it is now. A pipeline may still be appending to it, so its complete lines are copied once to tmp and
    everything is read from that copy; sha is the SHA-256 of what was read (the file's, when it is complete)."""
    path, meta_path = RUNS / f"{name}.jsonl", RUNS / f"{name}.meta.json"
    if not path.exists():
        raise SystemExit(f"no run {path}: fix SYSTEMS in {Path(__file__).name}")
    raw = path.read_bytes()
    raw = raw[:raw.rfind(b"\n") + 1]
    copy = Path(tmp) / f"{name}.jsonl"
    with open(copy, "w", encoding="utf-8") as f:
        for line in raw.decode("utf-8").splitlines():
            try:
                if isinstance(json.loads(line), dict):
                    f.write(line + "\n")
            except json.JSONDecodeError:
                pass
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    cfg = meta.get("config") or {}
    return {"name": name, "path": copy, "sha": hashlib.sha256(raw).hexdigest(), "skip_list": cfg.get("skip_list"),
            "cost_note": cfg.get("cost")}


def main():
    with tempfile.TemporaryDirectory() as tmp:
        build_page(tmp)


def build_page(tmp):
    budget = BUDGET
    runs = {s["run"]: run_info(s["run"], tmp) for s in SYSTEMS}
    golds_of = {sp: load_gold(sp) for sp in SPLITS}
    lines_of = {}
    for name, r in runs.items():
        lines_of[name], broken = read_lines(r["path"])
        if broken:
            print(f"  note: {name} has {broken} unreadable lines")
    cutoffs, splits = {}, {}
    for sp in SPLITS:                                   # dev first: test reuses its cutoffs
        golds = golds_of[sp]
        W = weights(golds)
        print(f"split {sp}: {len(golds)} tickets")
        state, sweeps, preds_of = {}, {}, {}
        for name, r in runs.items():
            lines = lines_of[name]
            covered = sum(g.id in lines for g in golds)
            failed = sum(1 for g in golds if g.id in lines and lines[g.id].get("status", "ok") != "ok")
            state[name] = {"tickets": len(golds), "with_line": covered, "missing": len(golds) - covered, "failed": failed}
            if covered < len(golds):                  # not run, or still running: no numbers yet
                print(f"  {name}: {covered} of {len(golds)} {sp} tickets have a line" + (", not shown" if covered else ""))
                continue
            preds_of[name] = load_snapshot(r["path"], golds)
            sweeps[name] = Sweep(golds, preds_of[name], budget)
        results, M_of = {}, {}
        for s in SYSTEMS:
            name, key = s["run"], s["key"]
            st = dict(state[name])
            if name not in sweeps:
                results[key] = {"status": "partial" if st["with_line"] else "not_run", **st}
                continue
            sweep = sweeps[name]
            if sp == "dev":
                cutoffs[key] = dev_cutoff(name, s["cutoff"], sweep, lines_of[name], golds)
            elif key not in cutoffs:
                results[key] = {"status": "no_dev_cutoff", **st}
                print(f"  {key}: has {sp} lines but no dev cutoff (run it on dev first)")
                continue
            t = sweep.ts[0] if cutoffs[key] is None else cutoffs[key]     # the dev cutoff, also on test
            res, h, ci = summarise(sweep, t, W, golds)
            res.update(st, status="ok" if st["failed"] == 0 else "incomplete",
                       scored=cutoffs[key] is not None)
            if s["cutoff"] == "macro":
                res["check"] = check_results(name, sp, res, h, ci, lines_of[name], golds)
            M_of[key] = sweep.M[t]
            results[key] = res
            print(f"  {key:12} t={t:<8g} macro {100 * h['recall_macro']:.2f}  relaxed {100 * h['recall_macro_half']:.2f}  "
                  f"loss {100 * h['standalone_fpr']:.3f}%  safe {100 * h['safe_tickets']:.2f}  {res.get('check', '')}")
        # paired differences of every pair (a before b in SYSTEMS), on the same resampled tickets; b - a is the negation
        diffs, keys = {}, list(M_of)
        for x, a in enumerate(keys):
            for b in keys[x + 1:]:
                pa, pb, d = headline_arr(M_of[a].sum(0)), headline_arr(M_of[b].sum(0)), boot_headline(M_of[a], W, M_of[b])
                diffs[f"{a}|{b}"] = {k: [float(pa[k] - pb[k]), d[k][0], d[k][1]] for k in DIFF_KEYS}
        # the viewer: every ticket of the split, if any system has lines for it
        shown = [i for i, s in enumerate(SYSTEMS) if results[s["key"]]["status"] in ("ok", "incomplete")]
        tickets = []
        if shown:
            places = sorted({place(it.get("hard") or "-") for g in golds_of["dev"] for it in g.spans} |
                            {place(it.get("hard") or "-") for g in golds for it in g.spans})
            for gi, g in enumerate(golds):
                js = utf16(g.text)
                views = [None] * len(SYSTEMS)
                for i in shown:
                    s = SYSTEMS[i]
                    sweep, t = sweeps[s["run"]], results[s["key"]]["cutoff"]
                    views[i] = ticket_view(g, preds_of[s["run"]][g.id], t, sweep.prot[t][gi], js)
                    c = sweep.per[t][gi]
                    assert views[i][2] == c["sa_decoy"] + c["sa_other"], (g.id, s["key"])
                tickets.append({"id": g.id, "lang": LANG.get(g.lang, g.lang), "v": views,
                                "items": [[js(it["start"]), js(it["end"]), TYPES.index(it["type"]),
                                           places.index(place(it.get("hard") or "-"))] for it in g.spans]})
        else:
            places = []
        splits[sp] = {"tickets_n": len(golds), "items": sum(len(g.spans) for g in golds),
                      "tickets_pii": sum(1 for g in golds if g.label), "systems": results, "diffs": diffs,
                      "curves": {name: curve(sw) for name, sw in sweeps.items()}, "places": places, "tickets": tickets,
                      "texts": packed([g.text for g in golds]) if tickets else None}
    build = json.loads((HERE / "data" / "build.json").read_text(encoding="utf-8"))
    data = {
        "generated": datetime.datetime.now().isoformat(timespec="minutes"), "budget": budget, "boot": BOOT_REPS,
        "xmax": PAUC_SPAN * budget, "types": TYPES, "default": DEFAULT,
        "data_sha": {k: v["sha256"][:12] for k, v in build["files"].items() if k.endswith(".gold.jsonl")},
        "systems": [{"key": s["key"], "label": s["label"], "run": s["run"], "rule": s["cutoff"],
                     "what": s["what"]} for s in SYSTEMS],
        "runs": {n: {"sha": r["sha"][:12], "cost_note": r["cost_note"]} for n, r in runs.items()},
        "splits": splits,
    }
    js = json.dumps(no_nan(data), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = (HERE / "performance_template.html").read_text(encoding="utf-8")
    assert page.count("/*DATA*/null") == 1
    OUT.write_text(page.replace("/*DATA*/null", js), encoding="utf-8")
    n_t = {sp: len(splits[sp]["tickets"]) for sp in SPLITS}
    print(f"-> {OUT} {OUT.stat().st_size / 1e6:.2f} MB, {len(SYSTEMS)} systems, tickets in the viewer: {n_t}")


if __name__ == "__main__":
    main()
