# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.5.5", "numba==0.68.1"]
# ///
"""Decode PII-Tracer's cached logits at any bias, without running the model.

    uv run src/pipelines/pii_tracer/tracer_decode.py scored        # -> data/pii-tracer-scored/{raw,split}.jsonl
    uv run src/pipelines/pii_tracer/tracer_decode.py posteriors    # -> data/pii-tracer-scored/posteriors/{raw,split}/<id>.npz
    uv run src/pipelines/pii_tracer/tracer_decode.py posterior-scored      # -> data/pii-tracer-scored/raw.posterior.jsonl
    uv run src/pipelines/pii_tracer/tracer_decode.py fused         # -> data/pii-tracer-scored/fused.jsonl (needs `scored` first)

    from tracer_decode import load_logits, decode, path_spans, scored
    logits, offsets = load_logits(ticket_id, "raw")
    path_spans(decode(logits, bias), offsets, text)     # bias: one number, or one per label (order of LABELS)

Input: data/pii-tracer/logits/<variant>/<id>.npz, 37 BIOES tag scores per token: tag 0 = O, tag 1+4j+k = B,I,E,S (k) of
label j. Bias δ = add δ to every non-O score. δ=0 is the model as shipped, higher δ redacts more.

decode() repeats the model's own decoder (ViterbiDecoder in modeling_pii_masking.py, whose transition biases are 0 in this
checkpoint) down to the order of its float32 additions and to which tag wins a tie. That matters: the logits were computed
in bfloat16, so they are coarse and exact ties happen.

Everything here only transforms model output; no gold label is read.
"""

import argparse
import math
import multiprocessing as mp
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ner_common import RUNS, VARIANTS, load_tickets, logits_match, to_original, variant  # noqa: E402
from snapshots import read, write  # noqa: E402,F401  (read is used by the tests)

LABELS = ["private_person", "private_email", "private_phone", "private_address", "private_url", "private_date",
          "account_number", "secret", "other_pii"]          # order of the tags in the logits
# run_tracer.TYPES, repeated here to avoid importing torch during CPU decoding
TYPES = {"private_person": "PERSON_NAME", "private_email": "EMAIL", "private_phone": "PHONE",
         "private_address": "ADDRESS", "private_date": "DATE_OF_BIRTH", "account_number": "FINANCIAL",
         "secret": "CREDENTIAL", "private_url": "INFRASTRUCTURE", "other_pii": "PERSON_NAME"}
DELTAS = [k / 4 for k in range(-40, 33)]                    # -10 .. +8 in steps of 0.25
LOGITS, OUT = RUNS / "pii-tracer/logits", RUNS / "pii-tracer-scored"
POSTERIORS = OUT / "posteriors"
WORKERS = 2                 # worker processes


def score_of(delta):
    return 1 / (1 + math.exp(delta))


def load_logits(ticket_id, v, text=None):
    """(logits [T, 37] float32, offsets [T, 2] in the variant text). With the ticket's (original) text: refuses logits
    that were made from another text (the cache is keyed by ticket id)."""
    z = np.load(LOGITS / v / f"{ticket_id}.npz")
    if text is not None and not logits_match(z, LOGITS / v, ticket_id, text):
        raise RuntimeError(f"{LOGITS / v / ticket_id}.npz was made from another text: run run_tracer.py again")
    return z["logits"].astype(np.float32), z["offsets"]


# ---- Viterbi --------------------------------------------------------------------------------------------------------
# The tag graph is small: after a closed tag (O, E, S) come O, any B, any S; after an open tag (B, I) come I or E of the
# same label. So each token needs only "best closed tag before me" and, per label, "B or I before me" instead of 37 x 37.

@njit(cache=True)
def _viterbi(lg, bias):
    T, n = len(lg), len(bias)
    closed = np.zeros(T, np.int8)           # the best closed tag just before token t
    from_i = np.zeros((T, n), np.bool_)     # the best open tag of label j before token t is I (else B)
    best_of = np.full((4, n), np.float32(-np.inf))
    B, I, E, S = best_of[0], best_of[1], best_of[2], best_of[3]      # score of the best path that ends in each tag
    O = lg[0, 0]
    for j in range(n):
        B[j], S[j] = lg[0, 1 + 4 * j] + bias[j], lg[0, 4 + 4 * j] + bias[j]
    for t in range(1, T + 1):
        best, arg = O, 0                    # strict ">" in tag order: the lowest tag wins a tie, as in the model
        for j in range(n):
            if E[j] > best:
                best, arg = E[j], 3 + 4 * j
            if S[j] > best:
                best, arg = S[j], 4 + 4 * j
        if t == T:                          # the path must end closed
            break
        closed[t] = arg
        O = lg[t, 0] + best
        for j in range(n):
            from_i[t, j] = I[j] > B[j]
            open_ = I[j] if from_i[t, j] else B[j]
            x = 1 + 4 * j
            B[j], I[j] = (lg[t, x] + bias[j]) + best, (lg[t, x + 1] + bias[j]) + open_
            E[j], S[j] = (lg[t, x + 2] + bias[j]) + open_, (lg[t, x + 3] + bias[j]) + best
    path = np.zeros(T, np.int8)
    path[T - 1] = arg
    for t in range(T - 1, 0, -1):
        cur = path[t]
        j, k = (cur - 1) // 4, (cur - 1) % 4
        if cur == 0 or k == 0 or k == 3:
            path[t - 1] = closed[t]
        else:
            path[t - 1] = 1 + 4 * j + from_i[t, j]
    return path


def as_bias(logits, bias):
    """One float32 per label. -inf switches a label off."""
    return np.array(np.broadcast_to(np.asarray(bias, np.float32), ((logits.shape[1] - 1) // 4,)))


def decode(logits, bias=0.0):
    """Best legal tag path [T] (int8) with `bias` added to the non-O scores: a number, or one number per label."""
    return _viterbi(logits, as_bias(logits, bias))


# ---- tag path -> spans ----------------------------------------------------------------------------------------------

def token_spans(path):
    """(first token, last token, label index) of every span. The path is legal, so starts and ends come in pairs."""
    k = np.where(path > 0, (path - 1) % 4, -1)
    first, last = np.flatnonzero((k == 0) | (k == 3)), np.flatnonzero(k >= 2)
    return list(zip(first.tolist(), last.tolist(), ((path[first] - 1) // 4).tolist()))


def to_chars(first, last, offsets, text, index=None):
    """(start, end) in the original text of a token range, or None. Same steps as the model and run_tracer.py: strip
    whitespace in the text the model saw, then map the split variant back."""
    a, b = int(offsets[first][0]), int(offsets[last][1])
    while a < b and text[a] in " \t\n":
        a += 1
    while b > a and text[b - 1] in " \t\n":
        b -= 1
    return to_original(a, b, index) if a < b else None


def path_spans(path, offsets, text, index=None):
    """Sorted distinct (start, end, label) in the original text. text, index = variant(original, name)."""
    return sorted({(*o, LABELS[j]) for a, b, j in token_spans(path) if (o := to_chars(a, b, offsets, text, index))})


# ---- scored snapshot: every span found at any δ, with the lowest δ that finds it ------------------------------------

def span_dict(start, end, label, score, **extra):
    return {"start": start, "end": end, "type": TYPES[label], "score": score, "source": f"tracer:{label}", **extra}


def lowest_delta(logits, deltas=DELTAS):
    """{(first token, last token, label index): lowest δ whose decoding contains that span}"""
    found = {}
    for d in sorted(deltas):
        for s in token_spans(decode(logits, d)):
            found.setdefault(s, d)
    return found


def scored(logits, offsets, text, index=None, deltas=DELTAS):
    """Each distinct (start, end, label) over all δ once, as a snapshot span dict with score = 1 / (1 + e^δ) and the
    lowest `delta` that finds it. Keeping spans with score >= score_of(d) redacts at least what the model redacts at bias d: a span
    found at a lower δ stays, even where the decoding at d has moved on to another path."""
    best = {}
    for (a, b, j), d in lowest_delta(logits, deltas).items():
        o = to_chars(a, b, offsets, text, index)
        if o:
            key = (*o, LABELS[j])
            best[key] = min(d, best.get(key, d))    # two token ranges can give the same characters after stripping
    return [span_dict(*key, score_of(d), delta=d) for key, d in sorted(best.items())]


def _scored_job(v, r):
    return r["id"], {"id": r["id"], "status": "ok", "spans": scored(*load_logits(r["id"], v, r["text"]), *variant(r["text"], v))}


# ---- token posteriors: how likely is each token PII, summed over all legal tag paths --------------------------------

@njit(cache=True)
def _posteriors(w):
    """Forward-backward on the same tag graph as _viterbi; w [T, 1+4n] = exp(tag scores). Both passes are rescaled at
    every token, so nothing underflows."""
    T, n = len(w), w.shape[1] // 4
    F, out = np.zeros(w.shape), np.zeros((T, n + 1))
    closed, open_ = 1.0, np.zeros(n)                    # weight of everything before token t, if the tag before t is
    for t in range(T):                                  # closed (O, E, S, or the start of the text) / open in label j
        F[t, 0] = w[t, 0] * closed                      # F[t, s]: weight of all paths up to t that end in tag s
        for j in range(n):
            x = 1 + 4 * j
            F[t, x], F[t, x + 1] = w[t, x] * closed, w[t, x + 1] * open_[j]
            F[t, x + 2], F[t, x + 3] = w[t, x + 2] * open_[j], w[t, x + 3] * closed
        F[t] /= F[t].sum()
        closed = F[t, 0]
        for j in range(n):
            open_[j] = F[t, 1 + 4 * j] + F[t, 2 + 4 * j]
            closed += F[t, 3 + 4 * j] + F[t, 4 + 4 * j]
    closed, open_ = 1.0, np.zeros(n)                    # now the weight of everything after token t; must end closed
    for t in range(T - 1, -1, -1):
        out[t, 0] = F[t, 0] * closed
        before = w[t, 0] * closed
        for j in range(n):
            x = 1 + 4 * j
            out[t, 1 + j] = (F[t, x] + F[t, x + 1]) * open_[j] + (F[t, x + 2] + F[t, x + 3]) * closed
            before += w[t, x] * open_[j] + w[t, x + 3] * closed
            open_[j] = w[t, x + 1] * open_[j] + w[t, x + 2] * closed
        out[t] /= out[t].sum()
        scale = before + open_.sum()
        closed = before / scale
        open_ /= scale
    return out


def posteriors(logits, bias=0.0):
    """[T, 10] float64, rows sum to 1: P(token is O), then P(token is inside a span of label j) in the order of LABELS.
    The probability of a tag path is proportional to exp(its total score), over the legal paths only."""
    x = logits.astype(np.float64)
    x[:, 1:] += np.repeat(as_bias(logits, bias), 4)
    return _posteriors(np.exp(x - x.max(1, keepdims=True)))


def _posteriors_job(v, r):
    """Cache the posteriors at δ=0. Stored as log-probabilities, because float16 keeps ~0.4% relative precision for those
    from 1e-20 up to 1 - 1e-7, while float16 probabilities would round everything under 1e-7 to 0."""
    logits, offsets = load_logits(r["id"], v, r["text"])
    f = POSTERIORS / v / f"{r['id']}.npz"
    np.savez_compressed(f, logp=np.log(posteriors(logits)).astype(np.float16), offsets=offsets)
    return r["id"], len(offsets)


def load_posteriors(ticket_id, v):
    """(posteriors at δ=0 [T, 10] float64, offsets [T, 2] in the variant text), from the cache written by the
    `posteriors` command. Rows sum to 1 again (float16 rounding is divided out)."""
    z = np.load(POSTERIORS / v / f"{ticket_id}.npz")
    p = np.exp(z["logp"].astype(np.float64))
    return p / p.sum(1, keepdims=True), z["offsets"]


def span_posterior(p, first, last, j, blank, how="min"):
    """P(inside label j) of a token range. `blank` marks whitespace-only tokens, which redact nothing.

    Why min: the snapshot holds nested candidates (a name, and at a higher δ the name plus its surroundings), and all
    spans above the threshold are redacted together. With min every redacted token is itself above the threshold. With
    mean, the sure tokens of a name would carry the unsure text around it over the threshold."""
    x = p[first:last + 1, 1 + j][~blank[first:last + 1]]
    return float(x.min() if how == "min" else x.mean())


def posterior_scored(ticket_id, v, text, how="min"):
    """The same spans as scored(), with score = span_posterior at δ=0 instead of the lowest δ (kept as `delta`)."""
    (logits, offsets), (vtext, index) = load_logits(ticket_id, v, text), variant(text, v)
    p, blank = posteriors(logits), np.array([not vtext[a:b].strip() for a, b in offsets.tolist()])
    best = {}
    for (a, b, j), d in lowest_delta(logits).items():
        o = to_chars(a, b, offsets, vtext, index)
        if o and not blank[a:b + 1].all():
            s, d0 = best.get((*o, LABELS[j]), (0, d))
            best[(*o, LABELS[j])] = max(s, span_posterior(p, a, b, j, blank, how)), min(d0, d)
    return [span_dict(*key, s, delta=d) for key, (s, d) in sorted(best.items())]


# ---- raw + split: combine both variants character by character ------------------------------------------------------
# The variants have different tokens, so they can only be compared on the characters of the original text. A combined
# character score is turned into nested spans, so it is an ordinary scored snapshot.

def char_posteriors(p, offsets, n, index=None):
    """Token posteriors [T, 10] -> [n, 10] per character of the original text. Characters in no token are O. Tokens can
    share a character (pieces of one emoji, " й" + "й"): the one most likely to be PII wins."""
    out = np.zeros((len(index) if index else n, p.shape[1]))
    out[:, 0] = 1
    for t in np.argsort(-p[:, 0], kind="stable"):
        out[offsets[t, 0]:offsets[t, 1]] = p[t]
    if index is None:
        return out
    index = np.array(index)
    back = np.zeros((n, p.shape[1]))
    back[index[index >= 0]] = out[index >= 0]
    return back


def nested_spans(text, level, label, floor):
    """{(start, end, label): level}: for every level v >= floor, the maximal runs of characters with level >= v and the
    same label, whitespace stripped; each run once, with the highest v that gives it. So the spans with score >= v cover
    exactly the characters with level >= v (apart from whitespace at their edges)."""
    found = {}
    for v in np.unique(level[level >= floor])[::-1]:
        on = np.concatenate([[0], np.where(level >= v, label + 1, 0), [0]])
        cut = np.flatnonzero(on[1:] != on[:-1])
        for a, b in zip(cut[:-1].tolist(), cut[1:].tolist()):
            if on[a + 1]:
                while a < b and text[a].isspace():
                    a += 1
                while b > a and text[b - 1].isspace():
                    b -= 1
                if a < b:
                    found.setdefault((a, b, LABELS[on[a + 1] - 1]), float(v))
    return found


def quantise(x):
    return np.clip(np.floor(x * 4) / 4, -99, 30)            # steps of 0.25, like δ


def fuse_posteriors(text, R, S, combine="mean", by="any", floor=-12):
    """R, S: char_posteriors of raw and split. Score = log-odds of the combined probability (mean or max), either of "any
    PII" (by="any"; the label is the likeliest one) or of each label on its own (by="label")."""
    rest = 1 - np.eye(9)                                    # 1 - P as a sum of the others: exact when P is nearly 1
    if by == "any":
        yes, no = [X[:, 1:].sum(1, keepdims=True) for X in (R, S)], [X[:, :1] for X in (R, S)]
    else:
        yes, no = [X[:, 1:] for X in (R, S)], [X[:, :1] + X[:, 1:] @ rest for X in (R, S)]
    with np.errstate(divide="ignore"):
        odds = (np.log(yes[0] + yes[1]) - np.log(no[0] + no[1]) if combine == "mean" else
                np.maximum(*(np.log(y) - np.log(n) for y, n in zip(yes, no))))
    odds = quantise(odds)
    if by == "any":
        label = (R + S if combine == "mean" else np.maximum(R, S))[:, 1:].argmax(1)
        return nested_spans(text, odds[:, 0], label, floor)
    out = {}
    for j in range(9):
        out.update(nested_spans(text, odds[:, j], np.full(len(text), j), floor))
    return out


def fuse_union(raw, split):
    """Every span of either variant's scored snapshot once, with the lower δ. Of the six combinations tried on
    dev it is the only one better than raw alone, so fused.jsonl holds this one."""
    best = {}
    for s in raw + split:
        key = (s["start"], s["end"], s["source"][7:])
        best[key] = min(s["delta"], best.get(key, np.inf))
    return [span_dict(*key, score_of(d), delta=d) for key, d in sorted(best.items())]


NOT_FOUND = DELTAS[-1] + 1      # δ of a character that no span covers, so one variant alone can still redact it


def char_delta(spans, n):
    """(lowest δ per character, label index of the span that has it) from the spans of a scored snapshot"""
    delta, label = np.full(n, NOT_FOUND), np.zeros(n, int)
    for s in sorted(spans, key=lambda s: -s["delta"]):
        delta[s["start"]:s["end"]], label[s["start"]:s["end"]] = s["delta"], LABELS.index(s["source"][7:])
    return delta, label


def fuse_deltas(text, raw, split):
    """Score = minus the mean of the two variants' lowest δ. (The max of the two is simply the union of both snapshots.)"""
    (dr, lr), (ds, ls) = char_delta(raw, len(text)), char_delta(split, len(text))
    return nested_spans(text, -(dr + ds) / 2, np.where(dr <= ds, lr, ls), -DELTAS[-1])


# ---- command line ---------------------------------------------------------------------------------------------------

def run(job, tickets):
    """{ticket id: result} over all tickets with WORKERS processes."""
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        return dict(pool.imap_unordered(job, tickets, chunksize=16))


def _posterior_scored_job(r):
    return r["id"], {"id": r["id"], "status": "ok", "spans": posterior_scored(r["id"], "raw", r["text"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["scored", "posteriors", "posterior-scored", "fused"])
    what = ap.parse_args().what
    tickets, t0 = load_tickets(), time.time()
    grid = f"delta {DELTAS[0]:g}..{DELTAS[-1]:g} step 0.25"
    if what == "scored":
        for v in [v for v in VARIANTS if (LOGITS / v).exists()]:      # train.py uses raw
            write(OUT / f"{v}.jsonl", run(partial(_scored_job, v), tickets), f"tracer_decode.py scored: pii-tracer/logits/{v} "
                  f"decoded at {grid}; score = 1/(1+e^delta) of the lowest delta that finds the span")
    elif what == "posteriors":
        for v in VARIANTS:
            (POSTERIORS / v).mkdir(parents=True, exist_ok=True)
            n = run(partial(_posteriors_job, v), tickets)
            print(f"{len(n)} tickets, {sum(n.values())} tokens -> {POSTERIORS / v}")
    elif what == "posterior-scored":
        write(OUT / "raw.posterior.jsonl", run(_posterior_scored_job, tickets), f"tracer_decode.py posterior-scored: the "
              f"spans of raw ({grid}); score = lowest P(inside label) over the span's tokens at delta 0")
    else:
        raw, split = (read(OUT / f"{v}.jsonl") for v in VARIANTS)
        write(OUT / "fused.jsonl", {i: {"id": i, "status": "ok", "spans": fuse_union(raw[i]["spans"], split[i]["spans"])}
                                    for i in raw}, "tracer_decode.py fused: union of raw and split, each span with the lower "
              "delta; score = 1/(1+e^delta)")
    print(f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
