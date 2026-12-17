"""Scoring core: gold preparation, per-ticket counts, metrics, threshold sweeps, bootstrap, curves.

load_gold() reads benchmark/data/<split>.gold.jsonl (written by build.py) and takes each ticket's bootstrap stratum
from its meta, where build.py stored it as computed on the whole dataset. Metric definitions: README.md (Metrics).
evaluate.py writes the reports; nothing here prints or calls a model.

A run file (system output) is loaded as {ticket_id: {"status", "spans": [(start, end, type, score, source)], ...}}.
"""

import bisect
import json
import re
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"                 # <split>.gold.jsonl and <split>.input.jsonl, written by build.py
SPLITS = ("dev", "test")

TYPES = ["PERSON_NAME", "INFRASTRUCTURE", "EMAIL", "ORGANISATION_ID", "ONLINE_ID", "PHONE", "FINANCIAL",
         "GOVERNMENT_ID", "CREDENTIAL", "ADDRESS", "DATE_OF_BIRTH"]
TOKEN = re.compile(r"[^\W_]+")      # a maximal run of letters/digits; punctuation, "_" and spaces separate tokens
ALNUM = re.compile(r"[^\W_]")
CHUNK = re.compile(r"\S+")
MAX_MISSED, MISSED_SHARE = 2, 0.25  # an item is protected if at most min(2, n // 4) of its n letters/digits show
K_SPILL = 3                         # redacted non-PII tokens within 3 tokens of a redacted PII token are spill
BUDGET = 0.01                       # operating point: best macro recall with standalone token FPR <= 1%
PAUC_SPAN = 2.0                     # partial AUC averages recall-within-budget over budgets 0 .. 2 x BUDGET
RELAXED_PAUC_SPAN = 1   # relaxed partial AUC: budgets 0 to the budget itself (strict: 0 to PAUC_SPAN x budget)
MAX_THRESHOLDS = 25                 # coarse sweep: this many score quantiles, then refined (Sweep.refine)
PAUC_TOL, MAX_EVALS = 0.001, 40     # refine until partial AUC is known to within 0.1 point; at most 40 extra thresholds
BOOT_REPS, SEED = 1000, 0
MIN_STRATUM = 4                     # split strata smaller than this are merged (stratified bootstrap)
MIN_N = 30                          # slices below this get a miss count, not a percentage


def tolerance(n):
    return min(MAX_MISSED, int(n * MISSED_SHARE))


def lang(meta):
    lg = meta["language"]
    return {"Ukrainian with English technical terms": "uk+en", "Ukrainian": "uk", "English": "en",
            "Russian with English technical terms": "ru+en", "mostly English, some sentences in Ukrainian": "en+uk",
            "Ukrainian, with a customer's message quoted in Russian": "uk+ru-quote"}.get(
        lg, "uk+ru/surzhyk" if "surzhyk" in lg else lg)


# ---- gold side, prepared once per ticket ----------------------------------------------------------------------------

class Gold:
    def __init__(self, r):
        self.r, self.id, self.text, self.label = r, r["id"], r["text"], r["label"]
        text, n = self.text, len(self.text)
        self.spans, self.negs = r["spans"], r["negatives"]
        self.toks = [m.span() for m in TOKEN.finditer(text)]
        self.tok_ends = [b for _, b in self.toks]
        chunk_of = [0] * n
        for ci, m in enumerate(CHUNK.finditer(text)):
            chunk_of[m.start():m.end()] = [ci] * (m.end() - m.start())
        item_of, decoy_of = [-1] * n, [-1] * n
        for i, s in enumerate(self.spans):
            item_of[s["start"]:s["end"]] = [i] * (s["end"] - s["start"])
        for j, d in enumerate(self.negs):
            decoy_of[d["start"]:d["end"]] = [j] * (d["end"] - d["start"])
        self.tok_chunk = [chunk_of[a] for a, _ in self.toks]
        self.tok_item = [next((item_of[c] for c in range(a, b) if item_of[c] >= 0), -1) for a, b in self.toks]
        self.tok_decoy = [next((decoy_of[c] for c in range(a, b) if decoy_of[c] >= 0), -1) for a, b in self.toks]
        self.item_alnum = [[m.start() + s["start"] for m in ALNUM.finditer(s["text"])] for s in self.spans]
        self.item_value = [(s["type"], "".join(ALNUM.findall(s["text"])).casefold()) for s in self.spans]
        self.decoy_kind = [d.get("kind") or f"unplanned/{d['source']}" for d in self.negs]
        meta = r["meta"]
        self.stratum = None  # set by load_gold; the bootstrap resamples within strata
        self.lang, self.gen = lang(meta), "claude" if meta["model"].startswith("claude") else "gemini"

    def slices(self, s):
        out = [("hard", s.get("hard", "-")), ("origin", s["origin"]), ("language", self.lang),
               ("generator", self.gen)]
        if s.get("hard") == "url" and s["type"] != "INFRASTRUCTURE":
            out.append(("hard", "url, personal part only"))
        if "kind" in s:
            out.append(("kind", s["kind"]))
        return out

    def touches_pii(self, a, b):
        return any(s["start"] < b and a < s["end"] for s in self.spans)


def strata(rows):
    """{stratum: [ids]} over the given tickets: label x language x (has a hard placement). A hard stratum with fewer
    than MIN_STRATUM of the given tickets is merged into its label x language stratum. build.py passes the whole dataset
    and stores each ticket's stratum in its meta, for the bootstrap."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["label"], r["meta"]["language"], bool(r["meta"]["hard"]))].append(r["id"])
    for key in [k for k, ids in groups.items() if len(ids) < MIN_STRATUM and k[2]]:
        groups[key[:2] + (False,)] += groups.pop(key)
    return groups


def load_gold(split="dev"):
    """The gold tickets of one split, in dataset order (the bootstrap draws depend on it)."""
    if split not in SPLITS:
        raise SystemExit(f"unknown split {split!r}: use one of {SPLITS}")
    path = DATA / f"{split}.gold.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run benchmark/build.py first")
    golds = []
    for line in open(path, encoding="utf-8"):
        if line.strip():
            g = Gold(json.loads(line))
            g.stratum = tuple(g.r["meta"]["stratum"])
            golds.append(g)
    return golds


# ---- system side ----------------------------------------------------------------------------------------------------

def load_snapshot(path, golds):
    """Read a snapshot JSONL for the given tickets. A ticket without a line is 'missing' (scored as nothing redacted);
    spans of a failed ticket are dropped; spans outside the text are counted as invalid and dropped."""
    raw = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            p = json.loads(line)
            raw[p["id"]] = p
    out = {}
    for g in golds:
        p = raw.get(g.id)
        if p is None:
            out[g.id] = {"status": "missing", "spans": [], "bad": 0, "cost": None, "latency": None}
            continue
        spans, bad = [], 0
        for s in p.get("spans") or []:
            a, b = s.get("start"), s.get("end")
            sc = s.get("score")
            sc = 1.0 if sc is None else sc
            if not (type(a) is int and type(b) is int and 0 <= a < b <= len(g.text)
                    and isinstance(sc, (int, float)) and not isinstance(sc, bool) and 0 <= sc <= 1):  # NaN fails too
                bad += 1
                continue
            src = s.get("source")
            spans.append((a, b, str(s.get("type") or "?"), float(sc), None if src is None else str(src)))
        status = p.get("status", "ok")
        out[g.id] = {"status": status, "spans": spans if status == "ok" else [], "bad": bad,
                     "cost": p.get("cost_usd"), "latency": p.get("latency_s")}
    return out


def distinct_scores(golds, preds):
    return sorted({sp[3] for g in golds for sp in preds[g.id]["spans"]})


def pick_thresholds(golds, preds, cap=MAX_THRESHOLDS):
    scores = distinct_scores(golds, preds)
    if len(scores) > cap:
        scores = sorted({scores[int(i * (len(scores) - 1) / (cap - 1))] for i in range(cap)})
    return scores


# ---- one ticket at one threshold ------------------------------------------------------------------------------------

def score_ticket(g, pred, t, examples=None):
    """Additive counts for one ticket (summed over tickets and resampled by the bootstrap), and the list of
    per-item protected flags (for comparing two snapshots item by item)."""
    c = Counter()
    if pred["status"] != "ok":
        c["missing" if pred["status"] == "missing" else "failed"] += 1
    c["bad_spans"] += pred.get("bad", 0)
    spans = pred["spans"] if pred["status"] == "ok" else []  # a failure is never "nothing found"
    # sort by offsets only: comparing whole tuples fails when one source is None and another a string
    kept = sorted(((a, b, ty, src) for a, b, ty, sc, src in spans if sc >= t), key=lambda x: (x[0], x[1]))
    text = g.text
    mask = bytearray(len(text))
    for a, b, _, _ in kept:
        mask[a:b] = b"\x01" * (b - a)

    # connected redacted regions: kept spans merge when only whitespace separates them
    regions = []
    for a, b, _, _ in kept:
        if regions and (a <= regions[-1][1] or not text[regions[-1][1]:a].strip()):
            regions[-1][1] = max(regions[-1][1], b)
        else:
            regions.append([a, b])
    reg_starts = [a for a, _ in regions]

    def region_of(pos):
        return bisect.bisect_right(reg_starts, pos) - 1

    # ---- leak side: items
    protected = []
    for i, s in enumerate(g.spans):
        ty, pos = s["type"], g.item_alnum[i]
        n = len(pos)
        red = sum(mask[p] for p in pos)
        missed = n - red
        ok = missed <= tolerance(n)
        protected.append(ok)
        c["n", ty] += 1
        c["prot", ty] += ok
        c["strict", ty] += missed == 0
        c["half", ty] += red * 2 >= n
        c["ch", ty] += n
        c["chred", ty] += red
        for sl in g.slices(s):
            c[("sn",) + sl] += 1
            c[("sp",) + sl] += ok
        if not ok and examples is not None:
            shown = "".join("█" if mask[s["start"] + k] else ch for k, ch in enumerate(s["text"]))
            examples["miss"].append((g.id, ty, s.get("hard") or s["origin"], shown,
                                     text[max(0, s["start"] - 60):s["end"] + 30]))
    values = defaultdict(list)
    for i, ok in enumerate(protected):
        values[g.item_value[i]].append(ok)
    for (ty, _), oks in values.items():
        c["vn", ty] += 1
        c["vp", ty] += all(oks)
    if g.label:
        c["tix_pii"] += 1
        c["tix_safe"] += all(protected)
        for ty in {s["type"] for s in g.spans}:
            c["tn", ty] += 1
            c["tp", ty] += all(ok for s, ok in zip(g.spans, protected) if s["type"] == ty)
    else:
        c["tix_clean"] += 1
        c["tix_clean_flagged"] += bool(kept)

    # ---- loss side: tokens, each redacted one classed as pii / spill / sa (standalone)
    red_tok = [1 in mask[a:b] for a, b in g.toks]
    pii_in_region = defaultdict(list)
    for i, (a, b) in enumerate(g.toks):
        if red_tok[i] and g.tok_item[i] >= 0:
            pii_in_region[region_of(a + mask[a:b].index(1))].append(i)
    cls = {}
    for i, (a, b) in enumerate(g.toks):
        if g.tok_item[i] >= 0:
            c["tok_pii"] += 1
            c["tok_pii_red"] += red_tok[i]
            if red_tok[i]:
                cls[i] = "pii"
            continue
        c["tok_nonpii"] += 1
        if not red_tok[i]:
            continue
        c["tok_red_nonpii"] += 1
        reg = region_of(a + mask[a:b].index(1))
        if any(g.tok_chunk[j] == g.tok_chunk[i] or abs(j - i) <= K_SPILL for j in pii_in_region.get(reg, ())):
            c["spill"] += 1
            cls[i] = "spill"
            continue
        cls[i] = "sa"
        if g.tok_decoy[i] >= 0:
            c["sa_decoy"] += 1
            c["sa_decoy_k", g.decoy_kind[g.tok_decoy[i]]] += 1
        else:
            c["sa_other"] += 1
            if examples is not None:
                examples["loss"].append((g.id, text[a:b], text[max(0, a - 50):b + 30]))

    # ---- attribution: which predicted type / source redacted which tokens, and which spans touch real PII
    cover_type, cover_src = defaultdict(set), defaultdict(set)
    for a, b, ty, src in kept:
        c["pt", ty] += 1
        hit = g.touches_pii(a, b)
        c["pt_hit", ty] += hit
        if src:
            c["ps", src] += 1
            c["ps_hit", src] += hit
        i = bisect.bisect_right(g.tok_ends, a)
        while i < len(g.toks) and g.toks[i][0] < b:
            cover_type[i].add(ty)
            if src:
                cover_src[i].add(src)
            i += 1
    for i, tys in cover_type.items():
        for ty in tys:
            c["ptok", ty] += 1
            c["ptok_sa", ty] += cls.get(i) == "sa"
    for i, srcs in cover_src.items():
        for src in srcs:
            c["stok", src] += 1
            c["stok_sa", src] += cls.get(i) == "sa"

    # ---- decoys destroyed (a standalone token redacted: spill is free, as in the FPR), type confusion, operations
    hit = {g.tok_decoy[i] for i, k in cls.items() if k == "sa" and g.tok_decoy[i] >= 0}
    spilled = {g.tok_decoy[i] for i, k in cls.items() if k == "spill" and g.tok_decoy[i] >= 0} - hit
    for j, kind in enumerate(g.decoy_kind):
        c["dn", kind] += 1
        c["dd", kind] += j in hit
        c["dd_spill", kind] += j in spilled
    for s in g.spans:
        best = max(((min(b, s["end"]) - max(a, s["start"]), ty) for a, b, ty, _ in kept
                    if a < s["end"] and s["start"] < b), default=(0, "MISS"))
        c["conf", s["type"], best[1]] += 1
    if pred.get("cost") is not None:
        c["cost_n"] += 1
        c["cost_sum"] += pred["cost"]
    if pred.get("latency") is not None:
        c["lat_n"] += 1
        c["lat_sum"] += pred["latency"]
    return c, protected


# ---- headline metrics, vectorised so the bootstrap can compute them for 1000 resamples at once ----------------------

HKEYS = [("n", ty) for ty in TYPES] + [("prot", ty) for ty in TYPES] + [("half", ty) for ty in TYPES] + [
    "sa_decoy", "sa_other", "tok_red_nonpii", "tok_pii_red", "tok_nonpii", "spill", "tix_safe", "tix_pii"]
KI = {k: i for i, k in enumerate(HKEYS)}


def to_matrix(per_ticket):
    return np.array([[c[k] for k in HKEYS] for c in per_ticket], dtype=float)


def headline_arr(S):
    """S: summed counts, shape (..., len(HKEYS)). Returns {metric: array of shape (...)}."""
    col = lambda k: S[..., KI[k]]  # noqa: E731
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        rec = {ty: col(("prot", ty)) / col(("n", ty)) for ty in TYPES}
        macro = np.nanmean(np.stack(list(rec.values())), axis=0)
        # relaxed: an item counts once at least half of its letters/digits are redacted (the "≥50%" column)
        half = np.nanmean(np.stack([col(("half", ty)) / col(("n", ty)) for ty in TYPES]), axis=0)
        micro = sum(col(("prot", ty)) for ty in TYPES) / sum(col(("n", ty)) for ty in TYPES)
        sa = col("sa_decoy") + col("sa_other")
        red = col("tok_red_nonpii") + col("tok_pii_red")
        out = {"recall_macro": macro, "recall_micro": micro, "recall_macro_half": half,
               "precision": np.where(red > 0, 1 - sa / np.where(red > 0, red, 1), 1.0),
               "standalone_fpr": sa / col("tok_nonpii"), "spill_fpr": col("spill") / col("tok_nonpii"),
               "decoy_fpr": col("sa_decoy") / col("tok_nonpii"), "safe_tickets": col("tix_safe") / col("tix_pii")}
    out.update({f"recall/{ty}": v for ty, v in rec.items()})
    return out


def headline(c):
    return {k: float(v) for k, v in headline_arr(np.array([c[k] for k in HKEYS], dtype=float)).items()}


def ratio(a, b):
    return a / b if b else float("nan")


# ---- operating point and partial AUC --------------------------------------------------------------------------------

def operating_point(points, budget=BUDGET):
    """points: [(t, {"recall_macro", "standalone_fpr", ...})]. Highest macro recall with standalone FPR <= budget
    (ties: lower FPR). If no threshold fits the budget: the one with the lowest FPR."""
    fits = [x for x in points if x[1]["standalone_fpr"] <= budget]
    if fits:
        return max(fits, key=lambda x: (x[1]["recall_macro"], -x[1]["standalone_fpr"]))[0]
    return min(points, key=lambda x: x[1]["standalone_fpr"])[0]


def partial_auc(fpr, rec, limit):
    """Mean over budgets x in [0, limit] of the best recall achievable with standalone FPR <= x (a step function;
    nothing redacted gives recall 0 at FPR 0). = the average of 'recall within budget' over that range of budgets."""
    order = np.argsort(fpr, kind="stable")
    xs = np.concatenate([[0.0], np.asarray(fpr, dtype=float)[order]])
    ys = np.maximum.accumulate(np.concatenate([[0.0], np.nan_to_num(np.asarray(rec, dtype=float)[order])]))
    edges = np.clip(np.concatenate([xs, [limit]]), 0, limit)
    return float(np.sum(ys * np.diff(edges)) / limit)


# ---- sweep: per-ticket counts at every threshold --------------------------------------------------------------------

class Sweep:
    """Scores one snapshot at every threshold once; everything else (curves, bootstrap, stability) reuses it.

    Thresholds: a coarse grid of MAX_THRESHOLDS score quantiles, then refined where it matters (refine), so the
    operating point and the partial AUC are not limited by the grid."""

    def __init__(self, golds, preds, budget=BUDGET):
        self.golds, self.preds = golds, preds
        self.scores = distinct_scores(golds, preds)
        self.scored = len(self.scores) > 1
        self.per, self.prot, self.M = {}, {}, {}
        pts = {t: self.point(t) for t in (pick_thresholds(golds, preds) or [0.5])}
        if self.scored:
            self.refine(pts, budget)
        self.ts = sorted(pts)
        self.points = [(t, pts[t]) for t in self.ts]

    def point(self, t):
        return headline(self.counts(t))

    def refine(self, pts, budget):
        """Add thresholds (distinct scores) between neighbouring sweep points, one at a time, where they matter most.
        First the gap where standalone FPR crosses the budget, bisected until its ends are adjacent scores, so the
        operating point is the exact best one. Then the partial AUC: unseen thresholds inside a gap lie between its two
        ends, so the gap's possible error is the rectangle (FPR width within the range x recall jump). The largest
        rectangle is split until they sum to less than PAUC_TOL of the range. At most MAX_EVALS thresholds are added."""
        for _ in range(MAX_EVALS):
            gaps = self.gaps(pts, budget)
            if not gaps:
                return
            crossing, rect, inside = max(gaps, key=lambda x: (x[0], x[1]))
            if not crossing and sum(x[1] for x in gaps) < PAUC_TOL:
                return
            pts[inside[len(inside) // 2]] = self.point(inside[len(inside) // 2])

    def gaps(self, pts, budget):
        """Neighbouring sweep points with unseen distinct scores between them: (crosses the budget, error rectangle as
        a share of the partial-AUC range, the unseen scores)."""
        limit, ts, out = PAUC_SPAN * budget, sorted(pts), []
        for lo, hi in zip(ts, ts[1:]):   # lo is the lower threshold: it redacts more
            inside = self.scores[bisect.bisect_right(self.scores, lo):bisect.bisect_left(self.scores, hi)]
            if not inside:
                continue
            f_lo, f_hi = pts[lo]["standalone_fpr"], pts[hi]["standalone_fpr"]
            rect = max(0.0, min(f_lo, limit) - min(f_hi, limit)) * abs(
                pts[lo]["recall_macro"] - pts[hi]["recall_macro"]) / limit
            if f_hi <= budget < f_lo or rect > 0:
                out.append((f_hi <= budget < f_lo, rect, inside))
        return out

    def pauc_gap(self, budget=BUDGET):
        """Upper bound on how much higher the exact partial AUC (every distinct score as a threshold) can be than
        pauc(): thresholds not evaluated lie between their neighbours, within the error rectangles."""
        return sum(rect for _, rect, _ in self.gaps(dict(self.points), budget))

    def add(self, t):
        if t not in self.per:
            res = [score_ticket(g, self.preds[g.id], t) for g in self.golds]
            self.per[t] = [c for c, _ in res]
            self.prot[t] = [p for _, p in res]
            self.M[t] = to_matrix(self.per[t])
        return self.per[t]

    def counts(self, t):
        return sum(self.add(t), Counter())

    def pauc(self, budget=BUDGET, key="recall_macro", span=PAUC_SPAN):
        return partial_auc([h["standalone_fpr"] for _, h in self.points],
                           [h[key] for _, h in self.points], span * budget)

    def pauc_half(self, budget=BUDGET):
        """Relaxed partial AUC: mean relaxed macro recall (≥50% hidden) within budget, over budgets 0 to the budget."""
        return self.pauc(budget, "recall_macro_half", RELAXED_PAUC_SPAN)


# ---- bootstrap over tickets ----------------------------------------------------------------------------------------

def weights(golds, reps=BOOT_REPS, seed=SEED):
    """reps x n multiplicities, one row per resample. Stratified like the split: within every stratum, each resample
    draws as many tickets as the stratum has here, with replacement, so every resample keeps the split's mix of
    labels, languages and hard placements and only the variation inside strata is counted."""
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, g in enumerate(golds):
        groups[getattr(g, "stratum", None)].append(i)
    W = np.zeros((reps, len(golds)))
    for key in sorted(groups, key=str):
        idx = groups[key]
        W[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=reps)
    return W


def interval(draws):
    d = np.asarray(draws, dtype=float)
    d = d[~np.isnan(d)]
    return (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))) if d.size else (float("nan"),) * 2


def boot_headline(M, W, M_other=None):
    """95% CI of each headline metric, or of (this - other) on the same resampled tickets when M_other is given."""
    h = headline_arr(W @ M)
    if M_other is not None:
        ho = headline_arr(W @ M_other)
        h = {k: h[k] - ho[k] for k in h}
    return {k: interval(v) for k, v in h.items()}


def boot_pauc(sweep, W, budget=BUDGET, other=None, key="recall_macro", span=PAUC_SPAN):
    def draws(sw):
        hs = [headline_arr(W @ sw.M[t]) for t in sw.ts]
        fpr = np.stack([h["standalone_fpr"] for h in hs])   # thresholds x reps
        rec = np.stack([h[key] for h in hs])
        return np.array([partial_auc(fpr[:, r], rec[:, r], span * budget) for r in range(W.shape[0])])
    d = draws(sweep)
    return interval(d - draws(other) if other is not None else d)


def stability(sweep, W, budget=BUDGET):
    """Re-pick the operating point inside every resample. Returns the chosen thresholds and, at each, macro recall
    and standalone FPR: the spread shows how much the threshold choice depends on which tickets we happened to have."""
    hs = {t: headline_arr(W @ sweep.M[t]) for t in sweep.ts}
    chosen, rec, fpr = [], [], []
    for r in range(W.shape[0]):
        pts = [(t, {"recall_macro": hs[t]["recall_macro"][r], "standalone_fpr": hs[t]["standalone_fpr"][r]})
               for t in sweep.ts]
        t = operating_point(pts, budget)
        chosen.append(t)
        rec.append(hs[t]["recall_macro"][r])
        fpr.append(hs[t]["standalone_fpr"][r])
    return np.array(chosen), np.array(rec), np.array(fpr)


# ---- candidate-level ranking: is the score a good judge of "real PII vs not"? ---------------------------------------

def candidate_matrices(golds, preds, decimals=3):
    """Every predicted span is a candidate, labelled positive when it touches a gold item. Returns the distinct
    (rounded) scores and two tickets x scores count matrices, P (positives) and N (negatives)."""
    rows = [[(round(sp[3], decimals), g.touches_pii(sp[0], sp[1])) for sp in preds[g.id]["spans"]] for g in golds]
    us = sorted({s for row in rows for s, _ in row})
    ui = {u: i for i, u in enumerate(us)}
    P, N = np.zeros((len(golds), len(us))), np.zeros((len(golds), len(us)))
    for k, row in enumerate(rows):
        for s, pos in row:
            (P if pos else N)[k, ui[s]] += 1
    return np.array(us), P, N


def rank_metrics(p, n):
    """p, n: (..., U) positive / negative counts per distinct score, ascending. ROC AUC (ties count 1/2) and average
    precision (positives at a tied score level all get that level's precision)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        below = np.cumsum(n, axis=-1) - n
        auc = (p * (below + n / 2)).sum(-1) / (p.sum(-1) * n.sum(-1))
        pd, nd = p[..., ::-1], n[..., ::-1]
        tp, fp = np.cumsum(pd, axis=-1), np.cumsum(nd, axis=-1)
        ap = (pd * np.where(tp + fp > 0, tp / np.where(tp + fp > 0, tp + fp, 1), 0)).sum(-1) / p.sum(-1)
    return auc, ap


# ---- comparing two snapshots item by item ---------------------------------------------------------------------------

def item_diff(golds, prot_a, prot_b):
    """Per gold type: items protected by both, only by A, only by B, by neither."""
    out = defaultdict(Counter)
    for g, pa, pb in zip(golds, prot_a, prot_b):
        for s, a, b in zip(g.spans, pa, pb):
            key = "both" if a and b else "only_a" if a else "only_b" if b else "neither"
            out[s["type"]][key] += 1
            out["ALL"][key] += 1
    return out
