# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.5.5", "matplotlib==3.11.2"]
# ///
"""Compare every evaluated run on the same tickets: benchmark/results/*/<split>/ -> benchmark/results/comparison.<split>.*

    uv run src/benchmark/compare.py                     # dev; every run evaluate.py has results for
    uv run src/benchmark/compare.py NAME NAME ...       # only these runs
      --split dev|test
      --reference NAME     the run the others are compared with (default: best macro recall within its loss limit)
      --boot 1000          bootstrap resamples (the same draws as evaluate.py, so the intervals agree)

Writes comparison.<split>.md (tables), comparison.<split>.json (the same numbers) and comparison.<split>.png
(macro recall against loss: a curve for each run with scores, a point with 95% intervals for each operating point).

Fair comparison, as built in:
- Every run is scored on the same tickets with the same scorer; a ticket without a line counts as nothing redacted,
  a failed one as failed. Results from an older version of a run are refused (run evaluate.py again).
- Differences are paired: the same bootstrap resamples of tickets for both runs, so ticket difficulty cancels out.
  A difference counts only if its 95% interval excludes 0 (marked *).
- Recall is only comparable at similar loss. Each row shows its loss and whether it is within its limit; read
  recall differences together with the loss differences, or on the plot.
"""

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scoring import BOOT_REPS, HKEYS, TYPES, boot_headline, headline_arr, item_diff, load_gold, weights  # noqa: E402

SRC = HERE.parent
RUNS = SRC / "runs"
RESULTS = HERE / "results"
DIFF_KEYS = ["recall_macro", "recall_macro_half", "recall_micro", "standalone_fpr", "safe_tickets", "precision"]
LABEL = {"recall_macro": "macro recall", "recall_macro_half": "relaxed macro (≥50%)", "recall_micro": "micro recall", "standalone_fpr": "loss (standalone FPR)",
         "safe_tickets": "safe tickets", "precision": "precision"}


def pct(x, d=1):
    return "–" if x is None or x != x else f"{100 * x:.{d}f}"


def ci_str(v, ci, d=1):
    return f"{pct(v, d)} [{pct(ci[0], d)}–{pct(ci[1], d)}]" if ci else pct(v, d)


def signed(v, ci, d=2):
    lo, hi = ci
    star = " *" if not lo <= 0 <= hi else ""
    return f"{100 * v:+.{d}f} [{100 * lo:+.{d}f}, {100 * hi:+.{d}f}]{star}"


def key_str(k):
    return "|".join(map(str, k)) if isinstance(k, tuple) else k


def load_result(name, split, golds):
    d = RESULTS / name / split
    m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    if "recall_macro_half" not in m["headline"] or "pauc_half" not in m:
        raise SystemExit(f"{name}: evaluated before relaxed recall was added. Run evaluate.py {name} --split {split}.")
    run = RUNS / f"{name}.jsonl"
    if not run.exists():
        raise SystemExit(f"{name}: results exist but runs/{name}.jsonl is gone. Remove {d} or restore the run.")
    if hashlib.sha256(run.read_bytes()).hexdigest() != m["run_sha256"]:
        raise SystemExit(f"{name}: runs/{name}.jsonl changed since it was evaluated. Run evaluate.py {name} --split {split}.")
    rows = [json.loads(x) for x in open(d / "per_ticket.jsonl", encoding="utf-8")]
    if [r["id"] for r in rows] != [g.id for g in golds]:
        raise SystemExit(f"{name}: per_ticket.jsonl is not over the {split} tickets in benchmark order. Evaluate it again.")
    keys = [key_str(k) for k in HKEYS]
    m["M"] = np.array([[r["counts"].get(k, 0) for k in keys] for r in rows], dtype=float)
    m["prot"] = [r["protected"] for r in rows]
    return m


def plot(path, res, split):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=130)
    colors = plt.cm.tab10.colors
    xmax = 2.6
    for i, (name, m) in enumerate(res.items()):
        col = colors[i % len(colors)]
        h, ci = m["headline"], m.get("ci") or {}
        if m["scored"]:
            pts = [(100 * p["standalone_fpr"], 100 * p["recall_macro"]) for p in m["sweep"]]
            ax.plot(*zip(*pts), "-", color=col, lw=1.2, alpha=0.8)
        x, y = 100 * h["standalone_fpr"], 100 * h["recall_macro"]
        xerr = yerr = None
        if ci.get("standalone_fpr") and ci.get("recall_macro"):
            xerr = [[x - 100 * ci["standalone_fpr"][0]], [100 * ci["standalone_fpr"][1] - x]]
            yerr = [[y - 100 * ci["recall_macro"][0]], [100 * ci["recall_macro"][1] - y]]
        ax.errorbar([x], [y], xerr=xerr, yerr=yerr, fmt="o" if m["scored"] else "s", color=col, ms=6, capsize=3,
                    label=f"{name} ({'cutoff ' + format(m['threshold'], 'g') if m['scored'] else 'one point'})")
        xmax = max(xmax, x * 1.15)
    for b in (1, 2):
        ax.axvline(b, color="#999", ls="--", lw=0.8)
    ys = [100 * m["headline"]["recall_macro"] for m in res.values()]
    ax.set_xlim(0, xmax)
    ax.set_ylim(max(0, min(ys) - 8), 100.5)
    ax.set_xlabel("loss: standalone FPR, % of non-PII tokens")
    ax.set_ylabel("macro recall, %")
    ax.set_title(f"All runs on {split} ({len(next(iter(res.values()))['prot'])} tickets), 95% intervals", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--reference")
    ap.add_argument("--boot", type=int, default=BOOT_REPS)
    a = ap.parse_args()
    names = a.runs or sorted(p.parent.parent.name for p in RESULTS.glob(f"*/{a.split}/metrics.json"))
    if len(names) < 2:
        raise SystemExit(f"need at least two evaluated runs on {a.split}, found {names}")
    golds = load_gold(a.split)
    W = weights(golds, a.boot)
    res = {n: load_result(n, a.split, golds) for n in names}
    for m in res.values():
        if a.boot and not m.get("ci"):
            m["ci"] = boot_headline(m["M"], W)
    ok = [n for n in names if res[n]["within_budget"]] or names
    ref = a.reference or max(ok, key=lambda n: res[n]["headline"]["recall_macro"])
    if ref not in res:
        raise SystemExit(f"--reference {ref}: not among {names}")
    order = sorted(names, key=lambda n: -res[n]["headline"]["recall_macro"])

    md = [f"# Comparison on {a.split}: {len(golds)} tickets, {len(names)} runs", "",
          "All runs scored by the same scorer on the same tickets. 95% intervals from a stratified bootstrap over tickets "
          f"({a.boot} resamples). Recall is comparable only at similar loss: read it with the loss column. "
          "Definitions: README.md (Metrics).", "", "## Overview", "",
          "| run | kind | cutoff | macro recall | relaxed macro (≥50%) | relaxed pAUC (0–1%) | micro recall | loss % | within limit | safe tickets | precision | "
          "failed / missing | $ / ticket | s / ticket |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in order:
        m, h, ci = res[n], res[n]["headline"], res[n].get("ci") or {}
        lim = m.get("loss_limit") or m["budget"]
        kind = "curve" if m["scored"] else "one point"
        cut = format(m["threshold"], "g") if m["scored"] else "–"
        cost = f"{m['cost_per_ticket']:.5f}" if m.get("cost_per_ticket") is not None else "–"
        lat = f"{m['latency_per_ticket']:.3f}" if m.get("latency_per_ticket") is not None else "–"
        md.append(f"| {n}{' (reference)' if n == ref else ''} | {kind} | {cut} | {ci_str(h['recall_macro'], ci.get('recall_macro'))} | "
                  f"{ci_str(h['recall_macro_half'], ci.get('recall_macro_half'))} | "
                  f"{ci_str(m['pauc_half'], m.get('pauc_half_ci')) if m.get('pauc_half') is not None else '–'} | {pct(h['recall_micro'])} | {ci_str(h['standalone_fpr'], ci.get('standalone_fpr'), 2)} | "
                  f"{'yes' if m['within_budget'] else '**no**'} (≤ {100 * lim:g}%) | {pct(h['safe_tickets'])} | "
                  f"{pct(h['precision'])} | {m['counts']['failed']} / {m['counts']['missing']} | {cost} | {lat} |")

    md += ["", "## Recall by PII type (%)", "", "| type | items | " + " | ".join(order) + " |",
           "|---|---|" + "---|" * len(order)]
    first = res[order[0]]["per_type"]
    for ty in TYPES:
        if ty in first:
            md.append(f"| {ty} | {first[ty]['items']} | " + " | ".join(
                pct(res[n]["per_type"].get(ty, {}).get("recall")) for n in order) + " |")

    out_json = {"split": a.split, "tickets": len(golds), "reference": ref, "boot": a.boot, "runs": {}, "vs_reference": {},
                "pairwise_macro": {}}
    for n in order:
        m = res[n]
        out_json["runs"][n] = {k: m.get(k) for k in ("scored", "threshold", "threshold_how", "loss_limit", "within_budget",
                                                     "headline", "ci", "pauc", "pauc_half", "pauc_half_ci", "per_type", "counts", "cost_per_ticket",
                                                     "latency_per_ticket", "run_sha256")}
        out_json["runs"][n]["notes"] = (m.get("meta") or {}).get("notes")

    md += ["", f"## Paired differences: each run minus {ref}", "",
           "Points; * = the 95% interval excludes 0. Items: gold PII items protected only by this run / only by the reference.",
           "", "| run | " + " | ".join(LABEL[k] for k in DIFF_KEYS) + " | items only this / only reference |",
           "|---|" + "---|" * (len(DIFF_KEYS) + 1)]
    rh = headline_arr(res[ref]["M"].sum(0))
    for n in order:
        if n == ref:
            continue
        dci = boot_headline(res[n]["M"], W, res[ref]["M"])
        nh = headline_arr(res[n]["M"].sum(0))
        d = item_diff(golds, res[n]["prot"], res[ref]["prot"])["ALL"]
        md.append(f"| {n} | " + " | ".join(signed(float(nh[k] - rh[k]), dci[k]) for k in DIFF_KEYS)
                  + f" | {d['only_a']} / {d['only_b']} |")
        out_json["vs_reference"][n] = {k: {"diff": float(nh[k] - rh[k]), "ci": dci[k]} for k in DIFF_KEYS + [f"recall/{t}" for t in TYPES]
                                       if k in dci} | {"items_only_this": d["only_a"], "items_only_reference": d["only_b"]}

    md += ["", "## Macro recall, row minus column (points; * = interval excludes 0)", "",
           "| | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]
    for x in order:
        cells = []
        for y in order:
            if x == y:
                cells.append("–")
                continue
            lo, hi = boot_headline(res[x]["M"], W, res[y]["M"])["recall_macro"]
            v = float(headline_arr(res[x]["M"].sum(0))["recall_macro"] - headline_arr(res[y]["M"].sum(0))["recall_macro"])
            cells.append(f"{100 * v:+.2f}{' *' if not lo <= 0 <= hi else ''}")
            out_json["pairwise_macro"].setdefault(x, {})[y] = {"diff": v, "ci": [lo, hi]}
        md.append(f"| {x} | " + " | ".join(cells) + " |")

    notes = [(n, note) for n in order for note in ((res[n].get("meta") or {}).get("notes") or [])]
    over = [n for n in order if not res[n]["within_budget"]]
    md += ["", "## Read before concluding", ""]
    if over:
        md.append(f"- Over their loss limit: {', '.join(over)}. Their recall is bought with more loss than allowed.")
    md.append("- Runs marked *one point* have no scores: they can't be moved along the loss axis, so compare them with a "
              "curve at the same loss (plot), not only by the table.")
    md += [f"- {n}: {note}" for n, note in notes]
    md += ["", f"![macro recall against loss](comparison.{a.split}.png)", ""]

    base = RESULTS / f"comparison.{a.split}"
    Path(f"{base}.md").write_text("\n".join(md), encoding="utf-8")
    Path(f"{base}.json").write_text(json.dumps(out_json, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    plot(f"{base}.png", res, a.split)
    print(f"-> {Path(f'{base}.md').relative_to(SRC)} (+ .json, .png); reference {ref}")


if __name__ == "__main__":
    main()
