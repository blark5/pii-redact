# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.5.5"]
# ///
"""Score Jev design variants on a ticket set and compare them with a paired bootstrap.

    uv run src/pipelines/jev/experiments/score.py D2 D2r --base D2 --noise D2r                # stage 1
    uv run src/pipelines/jev/experiments/score.py D2 D2:max D2:mean D2:noisyor V0 V1 --base D2  # values, offline
    uv run src/pipelines/jev/experiments/score.py L LP LC --base L                             # line variants
    options: --set tune|confirm   --limit 50 (screening)   --jev-only (no regex)   --examples N   --budget 0.01

A variant is read from scores/<variant>.<set>.jsonl. `name:agg` scores a word variant after giving every occurrence of a
value (the same chunk string in a ticket) one score: the max, mean or noisy-OR of its occurrences' scores.

Word variants. The system scored is regex v1 hard hits (score 1.0) plus one span per chunk with Jev's score, scored by
benchmark/scoring.py exactly as evaluate.py scores a run, on the set's tickets only:
  - primary:   macro item recall at the operating point (best macro recall with standalone FPR <= budget)
  - secondary: Jev alone, chunk recall at <= budget of non-PII chunks passed (a chunk is PII if it touches a gold item)
Line variants: item recall against the share of chunks in passed lines.

Comparisons with --base are paired: every bootstrap resample draws the same tickets for both variants, and each variant's
operating point is re-picked inside the resample (scoring.stability). A difference is marked * when its 95% interval
excludes 0. --noise names the repeat of the base (D2r): its difference from the base is Jev's run-to-run noise, and a
variant counts as better only if it is marked * and beats the base by more than that.

The bootstrap resamples tickets within two strata, PII and no-PII tickets. The split's 21 strata are too fine for 100
tickets: many would hold one ticket, which would then appear in every resample and hide its variance.
"""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2]
sys.path.insert(0, str(SRC / "benchmark"))
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(HERE.parent))    # jev/: design.py
import scoring as S  # noqa: E402
from lib.regexes import load  # noqa: E402

AGGS = {"max": max, "mean": lambda ps: sum(ps) / len(ps),
        "noisyor": lambda ps: 1 - float(np.prod([1 - p for p in ps]))}


# ---- loading --------------------------------------------------------------------------------------------------------

def load_variant(spec, set_name, folder):
    name, _, agg = spec.partition(":")
    if agg and agg not in AGGS:
        raise SystemExit(f"{spec}: unknown aggregation {agg!r} (have: {', '.join(AGGS)})")
    path = Path(folder) / f"{name}.{set_name}.jsonl"
    if not path.exists():
        raise SystemExit(f"no {path}: run run_variant.py {name} --set {set_name} first")
    meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    rows, paid = {}, {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            rows[r["id"]] = r            # the last line of a ticket wins (a retry after a failure)
            paid[r["id"]] = paid.get(r["id"], 0) + r.get("input_tokens", 0)   # every attempt's requests
    kind = meta["config"]["kind"]
    if agg and kind != "word":
        raise SystemExit(f"{spec}: aggregation applies to word variants only")
    return {"spec": spec, "name": name, "agg": agg or None, "kind": kind, "meta": meta, "rows": rows, "paid": paid}


def chunks_of(row, agg):
    cs = row["chunks"]
    if not agg:
        return cs
    by = defaultdict(list)
    for c in cs:
        by[c["text"]].append(c["p"])
    val = {k: AGGS[agg](ps) for k, ps in by.items()}
    return [dict(c, p=val[c["text"]]) for c in cs]


def status(v, g):
    r = v["rows"].get(g.id)
    return "missing" if r is None else r["status"]


def pooled_ratio(folder):
    """Real / estimated input tokens over every request in the score files: turns estimates into real tokens."""
    real = est = 0
    for path in Path(folder).glob("*.jsonl"):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r.get("est_tokens") and r.get("input_tokens"):
                    real, est = real + r["input_tokens"], est + r["est_tokens"]
    return real / est if est else None


def ticket_ratio(row, pooled):
    """Real / estimated tokens for one ticket: its own ratio when it sent at least half of its questions (its requests
    then look like the full one: same ticket, same language mix), else the ratio pooled over all runs (None if none)."""
    if row.get("est_tokens") and row.get("input_tokens") and row.get("sent", 0) * 2 >= row.get("questions", 1):
        return row["input_tokens"] / row["est_tokens"]
    return pooled


def load_skip(path):
    return {w.strip() for w in open(path, encoding="utf-8") if w.strip() and not w.startswith("#")}


def apply_skip(v, golds, skip):
    """Simulate not asking the words on the skip list (skip_words.txt): questions don't see each other, so a skipped
    chunk is a chunk scored 0, and its question is not paid for. Rebuilds each ticket's questions with the run's own
    config to find which questions only skipped chunks asked, and stores the share of the request that remains.
    Returns the share of chunks skipped."""
    import design as D
    if v["kind"] != "word" or not skip:
        return 0.0
    cfg, n, k = v["meta"]["config"], 0, 0
    for g in golds:
        r = v["rows"].get(g.id)
        if not r or status(v, g) != "ok":
            continue
        state, units, qs, assign = D.build(g.text, cfg)
        if [(u["start"], u["end"]) for u in units] != [(c["start"], c["end"]) for c in r["chunks"]]:
            raise SystemExit(f"{v['spec']} {g.id}: the chunks no longer match design.py; can't simulate the skip list")
        kept = {assign[i] for i, u in enumerate(units) if u["text"] not in skip}
        size = lambda x: len(D.canon(x))  # noqa: E731
        total = size(state) + sum(size(q) for q in qs.values())
        r["skip_keep_share"] = (size(state) + sum(size(qs[q]) for q in kept)) / total
        r["questions_kept"] = len(kept)
        for c in r["chunks"]:
            n += 1
            if c["text"] in skip:
                c["p"], k = 0.0, k + 1
    return k / max(n, 1)


def full_tokens(row, ratio):
    """What the ticket costs with nothing cached: its state plus all its distinct questions, in real tokens
    (estimated: full_est_tokens x ticket_ratio). The tokens actually paid depend on what earlier runs had cached."""
    r = ticket_ratio(row, ratio)
    return None if r is None or "full_est_tokens" not in row else row["full_est_tokens"] * r * row.get(
        "skip_keep_share", 1.0)


def counts_line(v, golds):
    st = Counter(status(v, g) for g in golds)
    ok = [v["rows"][g.id] for g in golds if status(v, g) == "ok"]
    n = max(len(ok), 1)
    full = [full_tokens(r, v.get("ratio")) for r in ok]
    cost = ("full cost n/a" if not ok or None in full else
            f"full cost {sum(full) / n / 1000:.1f}k tokens/ticket, ${1000 * sum(full) / n * 0.042e-6:.3f}/1k tickets")
    return (f"tickets ok {st['ok']}, failed {sum(c for s, c in st.items() if s not in ('ok', 'missing'))}, "
            f"missing {st['missing']} | questions/ticket {sum(r.get('questions_kept', r['questions']) for r in ok) / n:.0f}"
            f" | {cost} | "
            f"paid here {sum(v.get('paid', {}).get(r['id'], r['input_tokens']) for r in ok) / n / 1000:.1f}k/ticket"), st


# ---- word variants --------------------------------------------------------------------------------------------------

def preds_word(v, golds, hard):
    out = {}
    for g in golds:
        s = status(v, g)
        spans = []
        if s == "ok":
            spans = [(c["start"], c["end"], "PERSON_NAME", float(c["p"]), "jev")
                     for c in chunks_of(v["rows"][g.id], v["agg"])]
            spans += hard.get(g.id, [])
        r = v["rows"].get(g.id, {})
        out[g.id] = {"status": s, "spans": spans, "bad": 0, "cost": r.get("cost_usd"), "latency": r.get("latency_s")}
    return out


def chunk_matrices(v, golds, decimals=4):
    rows = []
    for g in golds:
        cs = chunks_of(v["rows"][g.id], v["agg"]) if status(v, g) == "ok" else []
        rows.append([(round(c["p"], decimals), g.touches_pii(c["start"], c["end"])) for c in cs])
    us = sorted({p for row in rows for p, _ in row}) or [0.0]
    ui = {u: i for i, u in enumerate(us)}
    P, N = np.zeros((len(golds), len(us))), np.zeros((len(golds), len(us)))
    for k, row in enumerate(rows):
        for p, pos in row:
            (P if pos else N)[k, ui[p]] += 1
    return P, N


def recall_at_fpr(P, N, budget):
    """P, N: (..., U) positive / negative chunk counts per distinct score, ascending. Best recall with the share of
    negatives passed <= budget, passing whole score levels from the top."""
    tp, fp = np.cumsum(P[..., ::-1], -1), np.cumsum(N[..., ::-1], -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rec = tp / P.sum(-1, keepdims=True)
        fpr = fp / N.sum(-1, keepdims=True)
    return np.max(np.where(fpr <= budget, np.nan_to_num(rec), 0.0), axis=-1)


def score_word(v, golds, hard, W, budget):
    preds = preds_word(v, golds, hard)
    sw = S.Sweep(golds, preds, budget)
    t = S.operating_point(sw.points, budget)
    h = dict(sw.points)[t]
    _, rec_draws, _ = S.stability(sw, W, budget)
    P, N = chunk_matrices(v, golds)
    return {"v": v, "preds": preds, "sweep": sw, "t": t, "h": h, "ci": S.boot_headline(sw.M[t], W),
            "rec_draws": rec_draws, "chunk": float(recall_at_fpr(P.sum(0), N.sum(0), budget)),
            "chunk_draws": recall_at_fpr(W @ P, W @ N, budget)}


def pct(x):
    return "  n/a" if x is None or np.isnan(x) else f"{100 * x:5.1f}"


def ci(lo_hi):
    return f"[{pct(lo_hi[0]).strip()}–{pct(lo_hi[1]).strip()}]"


def report_word(r, budget):
    h, c = r["h"], r["ci"]
    line, _ = counts_line(r["v"], r["sweep"].golds)
    print(f"\n## {r['v']['spec']}   ({line})")
    print(f"  operating point t = {r['t']:.4f}: macro recall {pct(h['recall_macro'])} {ci(c['recall_macro'])} | "
          f"standalone FPR {100 * h['standalone_fpr']:.2f}% | micro recall {pct(h['recall_micro'])} | "
          f"safe tickets {pct(h['safe_tickets'])}")
    print(f"  Jev alone: chunk recall at {100 * budget:g}% of non-PII chunks {pct(r['chunk'])} "
          f"{ci(S.interval(r['chunk_draws']))}")
    print("  recall by type: " + ", ".join(f"{ty} {pct(h['recall/' + ty]).strip()}" for ty in S.TYPES))
    cnt = r["sweep"].counts(r["t"])
    half = {ty: cnt[("half", ty)] / cnt[("n", ty)] for ty in S.TYPES if cnt[("n", ty)]}
    print(f"  ≥50% of an item redacted (partial redaction counts): macro {pct(float(np.mean(list(half.values()))))} | "
          + ", ".join(f"{ty} {pct(x).strip()}" for ty, x in half.items() if x < 1))
    kinds = Counter({k[1]: n for k, n in r["sweep"].counts(r["t"]).items()
                     if isinstance(k, tuple) and k[0] == "sa_decoy_k"})
    if kinds:
        print("  standalone decoy tokens: " + ", ".join(f"{k} {n}" for k, n in kinds.most_common(8)))


def compare_word(rs, base):
    if len(rs) < 2:
        return
    b = rs[base]
    print(f"\n## paired differences against {base} (95% interval; * = excludes 0)")
    print(f"  {'variant':16s} {'Δ macro recall':>16s} {'interval':>16s}   {'Δ chunk recall':>16s} {'interval':>16s}")
    for spec, r in rs.items():
        if spec == base:
            continue
        d_rec = r["h"]["recall_macro"] - b["h"]["recall_macro"]
        i_rec = S.interval(r["rec_draws"] - b["rec_draws"])
        d_ch = r["chunk"] - b["chunk"]
        i_ch = S.interval(r["chunk_draws"] - b["chunk_draws"])
        star = lambda i: "*" if i[0] > 0 or i[1] < 0 else " "  # noqa: E731
        print(f"  {spec:16s} {100 * d_rec:+15.1f} {ci(i_rec):>16s}{star(i_rec)}  {100 * d_ch:+15.1f} "
              f"{ci(i_ch):>16s}{star(i_ch)}")


def noise_check(bv, nv, golds, hard, budget):
    """The repeat run (nv) against the base (bv), on the tickets ok in both, which may be fewer than the other
    variants' (D2r is run in full only if Jev isn't deterministic). Raw scores, chunks paired by their offsets."""
    gs = [g for g in golds if status(nv, g) == "ok"]
    print(f"\n## noise: {nv['spec']} vs {bv['spec']}, on the {len(gs)} tickets ok in both")
    if not gs:
        return
    diffs, unpaired = [], 0
    for g in gs:
        b = {(c["start"], c["end"]): c["p"] for c in bv["rows"][g.id]["chunks"]}
        n = {(c["start"], c["end"]): c["p"] for c in nv["rows"][g.id]["chunks"]}
        unpaired += len(b.keys() ^ n.keys())
        diffs += [abs(b[k] - n[k]) for k in b.keys() & n.keys()]
    if unpaired:
        print(f"  ! {unpaired} chunks are in one run only: the two runs were built by different code")
    d = np.array(diffs)
    print(f"  per chunk |Δp| over {len(d)} chunks: max {d.max():.4f}, mean {d.mean():.4f}, > 0.01 on "
          f"{100 * np.mean(d > 0.01):.1f}%" + ("  → identical answers: Jev is deterministic here, there is no run-to-run "
                                              "noise, and the paired bootstrap alone decides. No full run of the repeat "
                                              "is needed." if d.max() == 0 else ""))
    if d.max() > 0 and len(gs) >= 20:
        W = S.weights(gs)
        rb, rn = score_word(bv, gs, hard, W, budget), score_word(nv, gs, hard, W, budget)
        dr, dc = rn["h"]["recall_macro"] - rb["h"]["recall_macro"], rn["chunk"] - rb["chunk"]
        print(f"  noise floor: Δ macro recall {100 * dr:+.1f} {ci(S.interval(rn['rec_draws'] - rb['rec_draws']))}, "
              f"Δ chunk recall {100 * dc:+.1f}. A variant counts as better only if marked * and its gain exceeds "
              f"|Δ| here.")
    elif d.max() > 0:
        print("  answers differ: run the repeat in full for the noise floor (too few tickets here to measure it)")


def snippet(text, a, b, width=70):
    s, e = text.rfind("\n", 0, a) + 1, text.find("\n", b)
    e = len(text) if e < 0 else e
    s, e = max(s, a - width), min(e, b + width)
    return (text[s:a] + "⟦" + text[a:b] + "⟧" + text[b:e]).replace("\n", " ")


def examples(r, n, seed=0):
    sw, t = r["sweep"], r["t"]
    misses, alarms = [], []
    for g, prot in zip(sw.golds, sw.prot[t]):
        jev = [sp for sp in r["preds"][g.id]["spans"] if sp[4] == "jev"]
        for s, ok in zip(g.spans, prot):
            if not ok:
                best = max((sp[3] for sp in jev if sp[0] < s["end"] and s["start"] < sp[1]), default=None)
                misses.append(f"{s['type']:15s} p={'-' if best is None else f'{best:.2f}'}  "
                              f"{snippet(g.text, s['start'], s['end'])}")
        for a, b, _, p, _ in jev:
            if p >= t and not g.touches_pii(a, b):
                kind = next((d.get("kind") or "?" for d in g.negs if d["start"] < b and a < d["end"]), "")
                alarms.append(f"p={p:.2f} {kind:15s} {snippet(g.text, a, b)}")
    rng = random.Random(seed)
    for title, xs in ((f"misses ({len(misses)})", misses), (f"false alarms, Jev ({len(alarms)})", alarms)):
        print(f"  {title}:")
        for x in rng.sample(xs, min(n, len(xs))):
            print("    " + x)


# ---- line variants --------------------------------------------------------------------------------------------------

def line_matrices(v, golds, decimals=4):
    """Per ticket and threshold: items kept (the item overlaps a line or piece scored >= t) and chunks passed."""
    tix = []
    for g in golds:
        units = v["rows"][g.id]["lines"] if status(v, g) == "ok" else []
        item_p = [max((round(u["p"], decimals) for u in units if u["start"] < s["end"] and s["start"] < u["end"]),
                      default=-1.0) for s in g.spans]
        tix.append((item_p, [(round(u["p"], decimals), u["n_chunks"]) for u in units],
                    [s["type"] for s in g.spans]))
    T = np.array(sorted({p for _, us, _ in tix for p, _ in us}, reverse=True) or [0.0])   # strict to lenient
    K, C = np.zeros((len(golds), len(T))), np.zeros((len(golds), len(T)))
    n_items, n_chunks = np.zeros(len(golds)), np.zeros(len(golds))
    for k, (item_p, us, _) in enumerate(tix):
        ip = np.array(item_p)
        K[k] = (ip[None, :] >= T[:, None]).sum(1) if len(ip) else 0
        for p, nc in us:
            C[k] += nc * (p >= T)
        n_items[k], n_chunks[k] = len(item_p), sum(nc for _, nc in us)
    return T, K, C, n_items, n_chunks, tix


def share_at_recall(K, C, n_items, n_chunks, target):
    """(..., T) counts summed over tickets, thresholds strict to lenient. Smallest share of chunks passed whose item
    recall reaches the target (1.0 when none does)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        rec = K / n_items[..., None]
        share = C / n_chunks[..., None]
    return np.min(np.where(rec >= target, share, 1.0), axis=-1)


def report_lines(vs, golds, W, base):
    res = {}
    for v in vs:
        T, K, C, ni, nc, tix = line_matrices(v, golds)
        line, _ = counts_line(v, golds)
        print(f"\n## {v['spec']}   ({line})")
        k, c, n_i, n_c = K.sum(0), C.sum(0), ni.sum(), nc.sum()
        for target in (0.99, 0.995, 1.0):
            s = float(share_at_recall(k, c, n_i, n_c, target))
            draws = share_at_recall(W @ K, W @ C, W @ ni, W @ nc, target)
            j = int(np.argmax(k / n_i >= target)) if (k / n_i >= target).any() else len(T) - 1
            missed = Counter(ty for item_p, _, types in tix for p, ty in zip(item_p, types) if p < T[j])
            print(f"  item recall >= {100 * target:5.1f}%: {pct(s)}% of chunks passed {ci(S.interval(draws))} "
                  f"(t = {T[j]:.4f}; missed: {', '.join(f'{ty} {n}' for ty, n in missed.most_common()) or 'none'})")
        for share in (0.3, 0.4, 0.5):
            ok = c / n_c <= share
            print(f"  at <= {100 * share:.0f}% of chunks passed: item recall {pct(float(np.max(np.where(ok, k / n_i, 0))))}")
        res[v["spec"]] = share_at_recall(W @ K, W @ C, W @ ni, W @ nc, 0.995), \
            float(share_at_recall(k, c, n_i, n_c, 0.995))
    if base:
        print(f"\n## paired differences against {base}: share of chunks passed at 99.5% item recall "
              f"(negative = a better filter)")
        bd, bp = res[base]
        for spec, (d, p) in res.items():
            if spec != base:
                i = S.interval(d - bd)
                print(f"  {spec:16s} {100 * (p - bp):+6.1f} {ci(i)}{'*' if i[0] > 0 or i[1] < 0 else ''}")


# ---- main -----------------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("variants", nargs="+", help="variant names, or name:max / name:mean / name:noisyor")
    ap.add_argument("--set", default="tune", choices=["tune", "confirm", "check"])
    ap.add_argument("--limit", type=int, help="only the first N tickets of the set (tune: the first 50 are a "
                                              "stratified half, for screening)")
    ap.add_argument("--base", help="compare every variant with this one (paired bootstrap)")
    ap.add_argument("--noise", help="the repeat of the base, for the noise floor (e.g. D2r)")
    ap.add_argument("--jev-only", action="store_true", help="word variants: leave out regex hard hits")
    ap.add_argument("--examples", type=int, default=0, help="print N misses and N false alarms per word variant")
    ap.add_argument("--budget", type=float, default=S.BUDGET)
    ap.add_argument("--scores", default=str(HERE / "scores"), help="folder of the score files (tests)")
    ap.add_argument("--skip", nargs="?", const=str(HERE.parent / "skip_words.txt"), metavar="FILE",
                    help="simulate never asking the words on this list (default: skip_words.txt)")
    a = ap.parse_args()

    ids = set(json.loads((HERE / "sets.json").read_text(encoding="utf-8"))[a.set][:a.limit])
    golds = [g for g in S.load_gold("dev") if g.id in ids]
    for g in golds:
        g.stratum = (g.label,)
    vs = [load_variant(s, a.set, a.scores) for s in a.variants]
    if a.skip:
        skip = load_skip(a.skip)
        for v in vs:
            share = apply_skip(v, golds, skip)
            if v["kind"] == "word":
                print(f"skip list {Path(a.skip).name} ({len(skip)} words): {v['spec']}: {100 * share:.1f}% of chunks "
                      f"not asked (scored 0)")
    ratio = pooled_ratio(a.scores)
    for v in vs:
        v["ratio"] = ratio
    for spec in (a.base, a.noise):
        if spec and spec not in a.variants:
            raise SystemExit(f"{spec} must be one of the variants listed")
    if a.noise and not a.base:
        raise SystemExit("--noise needs --base")
    kinds = {v["kind"] for v in vs}
    if len(kinds) > 1:
        raise SystemExit("score word variants and line variants in separate calls")
    for v in vs:
        _, st = counts_line(v, golds)
        if st["ok"] < len(golds) and v["spec"] != a.noise:
            print(f"! {v['spec']}: {len(golds) - st['ok']} tickets not ok (failed or not run). Run run_variant.py "
                  f"{v['name']} again to retry them.")
    # Compare like with like: only tickets every variant answered. A failed ticket would otherwise lose its regex hits
    # too, and show up as a significant loss that has nothing to do with the wording.
    # The noise run takes no part in this: it is checked on its own overlap with the base (noise_check).
    n_all, golds_all, vs_all = len(golds), golds, vs
    vs = [v for v in vs if v["spec"] != a.noise]
    golds = [g for g in golds if all(status(v, g) == "ok" for v in vs)]
    if len(golds) < n_all:
        print(f"! scoring the {len(golds)} of {n_all} tickets that are ok in every variant listed")
    if not golds:
        raise SystemExit("no ticket is ok in every variant")
    W = S.weights(golds)
    print(f"set {a.set}: {len(golds)} tickets ({sum(g.label for g in golds)} with PII), "
          f"{sum(len(g.spans) for g in golds)} gold items; budget {100 * a.budget:g}%"
          + ("" if ratio else "; full cost n/a until a run has real token counts"))

    if kinds == {"line"}:
        if a.noise:
            print("(--noise is for word variants; ignored)")
        return report_lines(vs, golds, W, a.base)

    detect = load("v1_rules")
    hard = {} if a.jev_only else {g.id: [(s["start"], s["end"], s["type"], 1.0, s["source"])
                                         for s in detect(g.text) if s["score"] >= 1.0] for g in golds_all}
    print("system: " + ("Jev alone" if a.jev_only else "regex v1 hard hits + Jev"))
    rs = {v["spec"]: score_word(v, golds, hard, W, a.budget) for v in vs}
    for r in rs.values():
        report_word(r, a.budget)
        if a.examples:
            examples(r, a.examples)
    if a.base:
        compare_word(rs, a.base)
    if a.noise:
        nv = next(v for v in vs_all if v["spec"] == a.noise)
        if nv["agg"] or rs[a.base]["v"]["agg"]:
            print("\n(noise check skipped: compare raw runs, without :max / :mean / :noisyor)")
        else:
            noise_check(rs[a.base]["v"], nv, golds_all, hard, a.budget)


if __name__ == "__main__":
    main()
