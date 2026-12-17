# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.5.5", "matplotlib==3.11.2"]
# ///
"""Evaluate each run in src/runs/ on its own, and write its results to benchmark/results/<run>/<split>/.

    uv run src/benchmark/evaluate.py                      # every runs/*.jsonl, dev split
    uv run src/benchmark/evaluate.py NAME [NAME ...]      # some runs (a name, or a path to runs/<name>.jsonl)
      --split dev|test     default dev. Test is scored once, at the end, with the cutoffs chosen on dev.
      --budget 0.01        loss budget (standalone FPR) for choosing the operating point
      --boot 1000          bootstrap resamples for the 95% intervals (0 = none)
      --examples N         add N random misses and N standalone-other redactions to report.md, to read
      --stability          dev only: re-pick the cutoff in every resample, to see how much it moves

Writes, for each run:
    report.md            the full text report
    metrics.json         headline metrics with 95% CIs, per type, counts, cost, the sweep, the cutoff and how it was chosen
    per_ticket.jsonl     the counts of every ticket at the cutoff, and which gold items were protected (compare.py
                         uses them for paired comparisons)
    curve.png            macro recall against standalone FPR over all cutoffs; one point for a run without scores
    recall_by_type.png   recall per PII type with its 95% CI
    operating_point.json (dev only) the cutoff chosen on dev, which the test evaluation reuses

The cutoff: a run with scores gets the one with the highest macro recall within the budget, chosen on dev and saved;
on test the dev cutoff is reused, and refused if the run's dev lines changed since. A run without scores (or with one
score value) is one point and needs no cutoff. Metric definitions: README.md (Metrics).
"""

import argparse
import contextlib
import datetime
import hashlib
import io
import json
import logging
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import runformat as RF  # noqa: E402
from scoring import (BOOT_REPS, BUDGET, HKEYS, MIN_N, PAUC_SPAN, RELAXED_PAUC_SPAN, TYPES, Sweep, boot_headline, boot_pauc,  # noqa: E402
                     candidate_matrices, headline, interval, load_gold, load_snapshot, operating_point, rank_metrics,
                     ratio, score_ticket, stability, weights)

SRC = HERE.parent
RUNS = SRC / "runs"
RESULTS = HERE / "results"
OP_FILE = "operating_point.json"
TRANSFER_KEYS = ("recall_macro", "standalone_fpr")


def pct(x, w=5):
    return f"{'n/a':>{w}}" if x != x else f"{100 * x:{w}.1f}"


def ci_str(v, ci):
    lo, hi = ci if ci else (float("nan"),) * 2
    return f"{pct(v)} [{pct(lo, 0)}–{pct(hi, 0)}]" if lo == lo else pct(v)


def key_str(k):
    return "|".join(map(str, k)) if isinstance(k, tuple) else k


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---- reading and checking a run ------------------------------------------------------------------------------------

def read_lines(path):
    """{id: last line for it}, number of lines that are not JSON objects with a string id."""
    lines, broken = {}, 0
    for raw in open(path, encoding="utf-8"):
        if not raw.strip():
            continue
        try:
            p = json.loads(raw)
        except json.JSONDecodeError:
            broken += 1
            continue
        if isinstance(p, dict) and isinstance(p.get("id"), str):
            lines[p["id"]] = p
        else:
            broken += 1
    return lines, broken


def fingerprint(lines, golds):
    """Hash of the run's lines for these tickets only: test lines added later don't change the dev fingerprint."""
    h = hashlib.sha256()
    for g in golds:
        h.update(json.dumps(lines.get(g.id), sort_keys=True, ensure_ascii=False).encode() + b"\n")
    return h.hexdigest()[:16]


def check(lines, broken, golds):
    """Format problems of the lines for this split: counts per problem, and a few examples."""
    problems, examples = Counter(), []
    for g in golds:
        p = lines.get(g.id)
        if p is None:
            continue
        for msg in RF.check_line(p, g.text):
            kind = msg.split(" ")[0] if not msg.startswith(("bad offsets", "unknown type")) else " ".join(msg.split(" ")[:2])
            problems[kind] += 1
            if len(examples) < 5:
                examples.append(f"{g.id}: {msg}")
    if broken:
        problems["unreadable lines"] += broken
    return problems, examples


# ---- the cutoff ----------------------------------------------------------------------------------------------------

def choose_cutoff(name, sweep, split, budget, lines, dev_golds):
    """(cutoff, how, dev entry or None). Refuses (SystemExit) a test evaluation without a valid dev cutoff."""
    if not sweep.scored:
        return sweep.ts[0], "one point: the run has no scores to cut at", None
    if split == "dev":
        return operating_point(sweep.points, budget), f"chosen on dev (best macro recall within {100 * budget:g}% loss)", None
    op = RESULTS / name / "dev" / OP_FILE
    if not op.exists():
        raise SystemExit(f"{name}: no dev cutoff yet. Evaluate it on dev first.")
    entry = json.loads(op.read_text(encoding="utf-8"))
    if entry["dev_fingerprint"] != fingerprint(lines, dev_golds):
        raise SystemExit(f"{name}: the run's dev lines changed since its dev cutoff was chosen. Evaluate it on dev again.")
    if entry["budget"] != budget:
        raise SystemExit(f"{name}: the dev cutoff was chosen with budget {entry['budget']}, not {budget}.")
    return entry["threshold"], "from dev (chosen there, applied unchanged)", entry


def transfer_check(entry, h, ci):
    """Does the dev cutoff carry over to test? Test value against dev value, using both CIs (normal approximation)."""
    dev_ci = (entry or {}).get("ci")
    if not dev_ci or not ci:
        return "threshold transfer: not checked (needs bootstrap CIs on both dev and test)"
    out = []
    for k in TRANSFER_KEYS:
        (dlo, dhi), (tlo, thi) = dev_ci[k], ci[k]
        se = ((dhi - dlo) ** 2 + (thi - tlo) ** 2) ** 0.5 / 3.92
        diff = h[k] - entry[k]
        if se > 0 and abs(diff) > 1.96 * se:
            out.append(f"{k} test {pct(h[k], 0)}% vs dev {pct(entry[k], 0)}% (diff {100 * diff:+.2f}, ±{100 * 1.96 * se:.2f})")
    return ("threshold transfer: ** FAILED: " + "; ".join(out) + " **") if out else \
        "threshold transfer: ok (test macro recall and standalone FPR match dev within sampling noise)"


# ---- the text report -----------------------------------------------------------------------------------

def report(path, golds, sweep, t, how, a, W, transfer=None):
    name = Path(path).stem
    c = sweep.counts(t)
    h = headline(c)
    ci = boot_headline(sweep.M[t], W) if W is not None else {}
    within = h["standalone_fpr"] <= a.budget
    print(f"\n=== {name}  |  split {a.split}: {len(golds)} tickets  |  threshold {t:g} ({how})  |  "
          f"failed {c['failed']}, missing {c['missing']}, invalid spans {c['bad_spans']}")
    if transfer:
        print(transfer)
    if c["cost_n"] or c["lat_n"]:
        print(f"cost/ticket ${ratio(c['cost_sum'], c['cost_n']):.5f}   latency/ticket "
              f"{ratio(c['lat_sum'], c['lat_n']):.2f}s")
    print(f"\nrecall macro {ci_str(h['recall_macro'], ci.get('recall_macro'))}   "
          f"micro {ci_str(h['recall_micro'], ci.get('recall_micro'))}   "
          f"relaxed macro (≥50% hidden) {ci_str(h['recall_macro_half'], ci.get('recall_macro_half'))}\n"
          f"standalone FPR {ci_str(h['standalone_fpr'], ci.get('standalone_fpr'))} "
          f"{'(within' if within else '** OVER'} the {100 * a.budget:g}% budget{')' if within else ' **'}")
    print(f"safe tickets (PII tickets with no leak) {c['tix_safe']}/{c['tix_pii']} = "
          f"{ci_str(h['safe_tickets'], ci.get('safe_tickets'))}   clean tickets with any redaction "
          f"{c['tix_clean_flagged']}/{c['tix_clean']}   redaction precision {ci_str(h['precision'], ci.get('precision'))}")
    print(f"non-PII tokens {c['tok_nonpii']:,}; redacted: spill {c['spill']:,} ({pct(h['spill_fpr'], 0)}%, free), "
          f"standalone decoy {c['sa_decoy']:,}, standalone other {c['sa_other']:,}")
    if sweep.scored:
        lim = PAUC_SPAN * a.budget
        pa = boot_pauc(sweep, W, a.budget) if a.boot else None
        gap = sweep.pauc_gap(a.budget)
        print(f"partial AUC (mean recall-within-budget over budgets 0–{100 * lim:g}%): "
              f"{ci_str(sweep.pauc(a.budget), pa)}"
              + (f"  (threshold grid: the exact value is at most {100 * gap:.2f} points higher)" if gap >= 0.0005 else ""))
        pr = boot_pauc(sweep, W, a.budget, key="recall_macro_half", span=RELAXED_PAUC_SPAN) if a.boot else None
        print(f"relaxed partial AUC (mean relaxed macro recall within budget over budgets 0–{100 * a.budget:g}%): "
              f"{ci_str(sweep.pauc_half(a.budget), pr)}")

    print(f"\nby gold type     {'items':>6} {'recall [95% CI]':>19} {'strict':>6} {'>=50%':>6} {'chars':>6} "
          f"{'values':>6} {'tickets':>7}")
    for ty in TYPES:
        if c["n", ty]:
            print(f"{ty:16} {c['n', ty]:6} {ci_str(h['recall/' + ty], ci.get('recall/' + ty)):>19} "
                  f"{pct(ratio(c['strict', ty], c['n', ty])):>6} {pct(ratio(c['half', ty], c['n', ty])):>6} "
                  f"{pct(ratio(c['chred', ty], c['ch', ty])):>6} {pct(ratio(c['vp', ty], c['vn', ty])):>6} "
                  f"{pct(ratio(c['tp', ty], c['tn', ty])):>7}")
    print("  recall: <= min(2, n/4) letters/digits left visible | strict: none visible | chars: share of letters/digits"
          " redacted\n  values: every mention of the value protected | tickets: every item of this type in the ticket"
          " protected")

    sa_total = c["sa_decoy"] + c["sa_other"]
    ptypes = sorted({k[1] for k in c if isinstance(k, tuple) and k[0] == "pt"}, key=lambda v: (-c["pt", v], v))
    if ptypes:
        print(f"\nby predicted type {'spans':>6} {'touch PII':>9} {'token prec':>10} {'standalone tok':>14} "
              f"{'share of loss':>13}")
        for ty in ptypes:
            print(f"{ty:17} {c['pt', ty]:6} {pct(ratio(c['pt_hit', ty], c['pt', ty])):>9} "
                  f"{pct(1 - ratio(c['ptok_sa', ty], c['ptok', ty])):>10} {c['ptok_sa', ty]:14} "
                  f"{pct(ratio(c['ptok_sa', ty], sa_total)):>13}")
        print("  touch PII: spans overlapping any gold item | token prec: redacted tokens that are PII or spill")
    srcs = sorted({k[1] for k in c if isinstance(k, tuple) and k[0] == "ps"}, key=lambda v: (-c["stok_sa", v], -c["ps", v], v))
    if srcs:
        print(f"\nby source (top 15 by loss) {'spans':>6} {'touch PII':>9} {'token prec':>10} {'standalone tok':>14}")
        for s in srcs[:15]:
            print(f"{s[:26]:26} {c['ps', s]:6} {pct(ratio(c['ps_hit', s], c['ps', s])):>9} "
                  f"{pct(1 - ratio(c['stok_sa', s], c['stok', s])):>10} {c['stok_sa', s]:14}")

    for sl in ("hard", "origin", "kind", "language", "generator"):
        vals = sorted({k[2] for k in c if isinstance(k, tuple) and k[:2] == ("sn", sl)}, key=lambda v: (-c["sn", sl, v], str(v)))
        print(f"\nslice {sl}: " + "   ".join(
            f"{v} {pct(ratio(c['sp', sl, v], c['sn', sl, v]), 0)}% (n={c['sn', sl, v]})" if c["sn", sl, v] >= MIN_N
            else f"{v} {c['sn', sl, v] - c['sp', sl, v]} of {c['sn', sl, v]} missed" for v in vals))

    kinds = sorted({k[1] for k in c if isinstance(k, tuple) and k[0] == "dn"}, key=lambda v: (-c["dn", v], v))
    print("\ndecoys destroyed (a standalone token redacted; +s = only spill, free), by kind:\n" + "   ".join(
        f"{k} {c['dd', k]}/{c['dn', k]}" + (f" +{c['dd_spill', k]}s" if c["dd_spill", k] else "") for k in kinds))
    conf = Counter({(k[1], k[2]): v for k, v in c.items() if isinstance(k, tuple) and k[0] == "conf"
                    and k[1] != k[2] and k[2] != "MISS"})
    if conf:
        print("\ntype confusion (gold -> predicted, top 10): " + ", ".join(f"{x}->{y} {v}" for (x, y), v in conf.most_common(10)))

    if len(sweep.points) > 1:
        # on test the best point is not marked: thresholds come from dev, and marking it invites tuning on test
        best = operating_point(sweep.points, a.budget) if a.split != "test" else None
        legend = "* = best within budget here; ^ = threshold used" if best is not None else \
            "^ = threshold used; the best point on test is deliberately not marked"
        print(f"\nthreshold sweep on this split ({legend})\n"
              f"{'t':>9} {'R mac':>6} {'R mic':>6} {'sa FPR':>7} {'spill':>6} {'prec':>6} {'safe':>6}")
        for tt, hh in sweep.points:
            mark = ("*" if tt == best else " ") + ("^" if tt == t else " ")
            print(f"{mark}{tt:7.3f} {pct(hh['recall_macro']):>6} {pct(hh['recall_micro']):>6} "
                  f"{100 * hh['standalone_fpr']:6.2f}% {100 * hh['spill_fpr']:5.2f}% {pct(hh['precision']):>6} "
                  f"{pct(hh['safe_tickets']):>6}")

    if sweep.scored:
        calib = Counter()
        for g in golds:
            for st, en, _, sc, _ in sweep.preds[g.id]["spans"]:
                b = min(int(sc * 10), 9)
                calib["n", b] += 1
                calib["hit", b] += g.touches_pii(st, en)
        print("\ncalibration (share of predicted spans touching gold PII, by score): " + "  ".join(
            f"{b / 10:.1f}–{(b + 1) / 10:.1f} {pct(ratio(calib['hit', b], calib['n', b]), 0)}% (n={calib['n', b]})"
            for b in range(10) if calib["n", b]))
        us, P, N = candidate_matrices(golds, sweep.preds)
        auc, ap = rank_metrics(P.sum(0), N.sum(0))
        if a.boot:
            auc_d, ap_d = rank_metrics(W @ P, W @ N)
            auc_ci, ap_ci = interval(auc_d), interval(ap_d)
        else:
            auc_ci = ap_ci = None
        print(f"candidate ranking (every predicted span; positive = touches gold PII; {int(P.sum())} pos / "
              f"{int(N.sum())} neg): ROC AUC {ci_str(float(auc), auc_ci)}   average precision {ci_str(float(ap), ap_ci)}")

    if a.stability and sweep.scored and a.split == "test":
        print("\nthreshold stability: not run on test. It re-picks the best threshold on the split it runs on, which "
              "is a dev diagnostic; run it with --split dev.")
    elif a.stability and sweep.scored:
        Ws = W if W is not None else weights(golds, BOOT_REPS)
        chosen, rec, fpr = stability(sweep, Ws, a.budget)
        best = operating_point(sweep.points, a.budget)
        common = Counter(chosen.tolist()).most_common(4)
        print(f"\nthreshold stability ({len(chosen)} resamples of this split, operating point re-picked in each):\n"
              f"  pick on the full split {best:g}; resamples: median {np.median(chosen):g}, 95% range "
              f"{np.percentile(chosen, 2.5):g}–{np.percentile(chosen, 97.5):g}; most common: "
              + ", ".join(f"{tt:g} ({100 * n / len(chosen):.0f}%)" for tt, n in common)
              + f"\n  macro recall at the re-picked point: 95% range {pct(np.percentile(rec, 2.5), 0)}–"
              f"{pct(np.percentile(rec, 97.5), 0)}%; standalone FPR {100 * np.percentile(fpr, 2.5):.2f}–"
              f"{100 * np.percentile(fpr, 97.5):.2f}%; no threshold within budget in "
              f"{100 * np.mean(fpr > a.budget):.0f}% of resamples")

    if a.examples:
        ex = {"miss": [], "loss": []}
        for g in golds:
            score_ticket(g, sweep.preds[g.id], t, ex)
        rng = random.Random(1)
        print(f"\n--- {a.examples} random misses (█ = redacted) ---")
        for tid, ty, kind, shown, ctx in rng.sample(ex["miss"], min(a.examples, len(ex["miss"]))):
            print(f"{tid} {ty:15} [{kind}] {shown!r}   …{ctx!r}…")
        print(f"\n--- {a.examples} random standalone-other redactions ---")
        for tid, tok, ctx in rng.sample(ex["loss"], min(a.examples, len(ex["loss"]))):
            print(f"{tid} {tok!r:24} …{ctx!r}…")
    return h, ci, c


# ---- files of one evaluation ---------------------------------------------------------------------------------------

def per_type(c, h, ci):
    out = {}
    for ty in TYPES:
        if c["n", ty]:
            out[ty] = {"items": c["n", ty], "recall": h["recall/" + ty], "ci": ci.get("recall/" + ty),
                       "strict": ratio(c["strict", ty], c["n", ty]), "half": ratio(c["half", ty], c["n", ty]),
                       "chars": ratio(c["chred", ty], c["ch", ty]), "values": ratio(c["vp", ty], c["vn", ty]),
                       "tickets": ratio(c["tp", ty], c["tn", ty])}
    return out


def nan_to_none(x):
    if isinstance(x, float) and x != x:
        return None
    if isinstance(x, dict):
        return {k: nan_to_none(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [nan_to_none(v) for v in x]
    return x


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # "findfont: ..." noise on some Macs
    return plt


def plot_curve(path, name, split, sweep, t, budget):
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=130)
    fpr = [100 * h["standalone_fpr"] for _, h in sweep.points]
    rec = [100 * h["recall_macro"] for _, h in sweep.points]
    half = [100 * h["recall_macro_half"] for _, h in sweep.points]
    if sweep.scored:
        ax.plot(fpr, rec, "-", color="#3b6ea8", lw=1.6, label="macro recall, all cutoffs")
        # the relaxed curve as the relaxed partial AUC sees it: best relaxed recall within each loss
        order = np.argsort(fpr, kind="stable")
        xs, ys = np.asarray(fpr)[order], np.maximum.accumulate(np.asarray(half)[order])
        ax.step(np.concatenate([[0], xs]), np.concatenate([[0], ys]), where="post", color="#d68910", lw=1.4,
                label="relaxed macro (≥50% hidden), best within loss")
        ax.axvspan(0, 100 * budget * RELAXED_PAUC_SPAN, color="#d68910", alpha=0.06, label="relaxed pAUC range")
    h = dict(sweep.points).get(t) or headline(sweep.counts(t))
    ax.plot([100 * h["standalone_fpr"]], [100 * h["recall_macro"]], "o", color="#c0392b", ms=7,
            label=f"cutoff used ({t:g})" if sweep.scored else "the run (one point)")
    ax.axvline(100 * budget, color="#888", ls="--", lw=1, label=f"{100 * budget:g}% loss budget")
    ax.set_xlim(0, max(PAUC_SPAN * 100 * budget * 1.5, 100 * h["standalone_fpr"] * 1.2))
    ax.set_ylim(max(0, min([100 * h["recall_macro"]] + [r for f, r in zip(fpr + fpr, rec + half) if f <= ax.get_xlim()[1]]) - 5), 100.5)
    ax.set_xlabel("standalone FPR, % of non-PII tokens (loss)")
    ax.set_ylabel("macro recall, %")
    ax.set_title(f"{name} — {split}", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_types(path, name, split, types):
    plt = pyplot()
    names = list(types)[::-1]
    vals = [100 * types[k]["recall"] for k in names]
    err = None
    if all(types[k]["ci"] for k in names):
        err = np.array([[100 * (types[k]["recall"] - types[k]["ci"][0]) for k in names],
                        [100 * (types[k]["ci"][1] - types[k]["recall"]) for k in names]]).clip(0)
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(names) + 1.2), dpi=130)
    ax.barh(names, vals, xerr=err, color="#3b6ea8", ecolor="#333", capsize=2)
    for i, (k, v) in enumerate(zip(names, vals)):
        ax.text(1, i, f"{v:.1f}%  (n={types[k]['items']})", va="center", fontsize=7, color="white")
    ax.set_xlim(0, 100)
    ax.set_xlabel("recall, % of items protected (95% CI)")
    ax.set_title(f"{name} — {split}: recall by type", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def evaluate_run(name, a, golds, dev_golds, W):
    path = RUNS / f"{name}.jsonl"
    meta_path = RUNS / f"{name}.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
    lines, broken = read_lines(path)
    covered = sum(g.id in lines for g in golds)
    if not covered:
        print(f"{name}: no {a.split} tickets in this run, skipped")
        return None
    problems, bad_examples = check(lines, broken, golds)
    preds = load_snapshot(path, golds)
    sweep = Sweep(golds, preds, a.budget)
    t, how, dev_entry = choose_cutoff(name, sweep, a.split, a.budget, lines, dev_golds)
    target = (meta or {}).get("target_loss")
    limit = target if (target and not sweep.scored) else a.budget     # a one-point run is judged by the loss it aimed at
    sweep.add(t)
    c = sweep.counts(t)
    h = headline(c)
    ci = boot_headline(sweep.M[t], W) if W is not None else {}
    transfer = transfer_check(dev_entry, h, ci) if a.split == "test" and sweep.scored else None

    out = RESULTS / name / a.split
    out.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        report(path, golds, sweep, t, how, a, W, transfer)
    head = [f"# {name} — {a.split}", ""]
    if meta is None:
        head.append(f"**No {meta_path.name}**: this run doesn't say how it was made.")
    else:
        for k in RF.check_meta(meta):
            head.append(f"**meta problem:** {k}")
        head += [f"- pipeline: `{meta.get('pipeline')}`, regex: `{meta.get('regex')}`"
                 + (f", aims at loss <= {100 * meta['target_loss']:g}%" if meta.get("target_loss") else ""),
                 f"- config: `{json.dumps(meta.get('config'), ensure_ascii=False)}`"]
        for note in meta.get("notes") or []:
            head.append(f"- note: {note}")
    head.append(f"- tickets with a line: {covered} of {len(golds)} (a ticket without a line counts as nothing redacted)")
    if problems:
        head.append("- **format problems** (invalid spans are dropped): " + ", ".join(f"{k} {v}" for k, v in problems.items()))
        head += [f"  - {e}" for e in bad_examples]
    (out / "report.md").write_text("\n".join(head) + "\n\n```\n" + buf.getvalue().strip("\n") + "\n```\n", encoding="utf-8")

    pauc = sweep.pauc(a.budget) if sweep.scored else None
    types = per_type(c, h, ci)
    metrics = {
        "run": name, "split": a.split, "tickets": len(golds), "tickets_with_line": covered,
        "run_sha256": sha(path), "split_fingerprint": fingerprint(lines, golds),
        "evaluated": datetime.datetime.now().isoformat(timespec="seconds"), "meta": meta,
        "scored": sweep.scored, "threshold": t, "threshold_how": how, "budget": a.budget,
        "target_loss": target, "loss_limit": limit, "within_budget": h["standalone_fpr"] <= limit, "headline": h, "ci": ci,
        "pauc": pauc, "pauc_ci": boot_pauc(sweep, W, a.budget) if (sweep.scored and W is not None) else None,
        "pauc_half": sweep.pauc_half(a.budget) if sweep.scored else None,
        "pauc_half_ci": boot_pauc(sweep, W, a.budget, key="recall_macro_half", span=RELAXED_PAUC_SPAN)
        if (sweep.scored and W is not None) else None,
        "per_type": types,
        "counts": {"failed": c["failed"], "missing": c["missing"], "invalid_spans": c["bad_spans"],
                   "format_problems": dict(problems), "tokens_nonpii": c["tok_nonpii"], "spill": c["spill"],
                   "standalone_decoy": c["sa_decoy"], "standalone_other": c["sa_other"],
                   "tickets_pii": c["tix_pii"], "tickets_safe": c["tix_safe"],
                   "tickets_clean": c["tix_clean"], "tickets_clean_flagged": c["tix_clean_flagged"]},
        "cost_per_ticket": ratio(c["cost_sum"], c["cost_n"]) if c["cost_n"] else None,
        "latency_per_ticket": ratio(c["lat_sum"], c["lat_n"]) if c["lat_n"] else None,
        "transfer": transfer,
        "sweep": [{"threshold": tt, **hh} for tt, hh in sweep.points],
    }
    (out / "metrics.json").write_text(json.dumps(nan_to_none(metrics), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    with open(out / "per_ticket.jsonl", "w", encoding="utf-8") as f:
        for g, cnt, prot in zip(golds, sweep.per[t], sweep.prot[t]):
            f.write(json.dumps({"id": g.id, "status": preds[g.id]["status"],
                                "counts": {key_str(k): cnt[k] for k in HKEYS if cnt[k]}, "protected": prot}) + "\n")
    plot_curve(out / "curve.png", name, a.split, sweep, t, a.budget)
    plot_types(out / "recall_by_type.png", name, a.split, types)
    if a.split == "dev" and sweep.scored:
        (out / OP_FILE).write_text(json.dumps(nan_to_none({
            "threshold": t, "budget": a.budget, "recall_macro": h["recall_macro"], "standalone_fpr": h["standalone_fpr"],
            "ci": {k: ci[k] for k in TRANSFER_KEYS} if ci else None, "dev_fingerprint": fingerprint(lines, golds)}),
            indent=1) + "\n", encoding="utf-8")
    elif a.split == "dev":
        (out / OP_FILE).unlink(missing_ok=True)
    flag = "" if metrics["within_budget"] else f"  ** over its {100 * limit:g}% limit **"
    print(f"{name:44} macro {ci_str(h['recall_macro'], ci.get('recall_macro')):>19}   loss "
          f"{100 * h['standalone_fpr']:5.2f}%{flag}   failed {c['failed']}, missing {c['missing']}   -> {out.relative_to(SRC) if out.is_relative_to(SRC) else out}")
    return metrics


def run_names(targets):
    if not targets:
        return sorted(p.stem for p in RUNS.glob("*.jsonl"))
    out = []
    for x in targets:
        p = Path(x)
        name = p.stem if p.suffix == ".jsonl" else x
        if not (RUNS / f"{name}.jsonl").exists():
            raise SystemExit(f"no run {RUNS / (name + '.jsonl')}")
        out.append(name)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="run names or runs/<name>.jsonl paths (default: every run)")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--budget", type=float, default=BUDGET)
    ap.add_argument("--boot", type=int, default=BOOT_REPS)
    ap.add_argument("--examples", type=int, default=0)
    ap.add_argument("--stability", action="store_true")
    a = ap.parse_args()
    names = run_names(a.runs)
    golds = load_gold(a.split)
    dev_golds = golds if a.split == "dev" else load_gold("dev")
    W = weights(golds, a.boot) if a.boot else None
    print(f"split {a.split}: {len(golds)} tickets, {len(names)} runs, budget {100 * a.budget:g}% loss")
    for name in names:
        evaluate_run(name, a, golds, dev_golds, W)


if __name__ == "__main__":
    main()
