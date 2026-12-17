# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.5.5", "numba==0.68.1", "scikit-learn==1.9.1"]
# ///
"""The learned scorer: one probability "this text is PII" per token from all the cheap evidence (PII-Tracer, the regex
and the layout of the ticket), trained on dev labels and cross-fitted by ticket. Run by train.py.

    X = features(D)                              # one row per text token (Gold.toks), columns grouped by evidence
    P = crossfit(D, X.pick("tracer", "layout"))  # P.p: each ticket scored by a model that never saw it
    preds = snapshot(D, P.p, P.types)            # nested scored spans, source stack:<TYPE>

- Unit: the evaluator's token. Label: the token is part of a gold item.
- No feature is the identity of a word of a value, so a name seen in training tells nothing about the same name later.
  The hand-written cue words (CUES) are generic words around values ("народження", "тел"). They were written knowing the
  list of PII and decoy kinds in the dataset and after seeing a few dev tickets, so they are slightly favourable to dev.
- Two steps: P(PII) (binary) and P(type | PII) (trained on PII tokens only, so it cannot influence the first).
- Nesting: to choose a threshold for test fold k, use P.nested[k]. Its scores for the tickets outside fold k come from
  models that saw neither that ticket's fold nor fold k; its scores for fold k are the ones in P.p.
"""

import json
import os
import pickle
import re
from bisect import bisect_right
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "2")       # before numpy / sklearn load
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("KMP_BLOCKTIME", "0")         # threads that wait sleep: on a shared machine spinning is very slow

import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from core import RESULTS, RUNS, TYPES, folds, load_snapshot  # noqa: E402
from scoring import CHUNK, TOKEN  # noqa: E402

TRACER = ["private_person", "private_email", "private_phone", "private_address", "private_url", "private_date",
          "account_number", "secret", "other_pii"]      # order of the tags in the logits
NONE = -9.0         # tracer strength (-δ) of a token that no δ up to +8 redacts
FAR = 25            # distance given to a cue word that is not on the line

# ---- evidence: scored spans -> the best score per token and label ---------------------------------------------------


def token_range(g, a, b):
    """Tokens i0..i1-1 of a ticket that a span [a, b) touches."""
    return np.searchsorted(g.ends, a, "right"), np.searchsorted(g.starts, b, "left")


def best_per_token(T, preds, labels, value, empty):
    """[tokens x labels]: max of value(span) over the spans of that label that touch the token."""
    out = np.full((T.n, len(labels)), empty, np.float32)
    idx = {x: j for j, x in enumerate(labels)}
    for g in T.tickets:
        for s in preds[g.id]["spans"]:
            i0, i1 = token_range(g, s[0], s[1])
            col = out[g.lo + i0:g.lo + i1, idx[s[4]]]
            np.maximum(col, value(s), out=col)
    return out


def strength(s):
    """-δ of a PII-Tracer span: its score is 1 / (1 + e^δ)."""
    return np.log(s[3] / (1 - s[3]))


def sources(preds):
    return sorted({s[4] for p in preds.values() for s in p["spans"]})


def context(T, v, name, empty):
    """What the neighbours say: the value 1 and 2 tokens to the left and right, and the best of the chunk and the line."""
    cols, names = [], []
    for k in (-2, -1, 1, 2):
        w = np.full_like(v, empty)
        for g in T.tickets:
            x = v[g.lo:g.hi]
            w[g.lo:g.hi][max(0, -k):len(x) - max(0, k)] = x[max(0, k):len(x) + min(0, k)]
        cols.append(w)
        names.append(f"{name}@{k:+d}")
    for unit, ids in (("chunk", T.chunk), ("line", T.line)):
        m = np.full(ids.max() + 1, empty, np.float32)
        np.maximum.at(m, ids, v)
        cols.append(m[ids])
        names.append(f"{name}@{unit}")
    return cols, names


def tracer_group(T, variant):
    """Strength per label: -δ for the lowest bias δ that redacts the token. The per-label threshold of the baseline is a cut on
    exactly this number."""
    preds = T.snap(f"pii-tracer-scored/{variant}.jsonl")
    S = best_per_token(T, preds, [f"tracer:{x}" for x in TRACER], strength, NONE)
    names = [f"{variant}:δ:{x}" for x in TRACER]
    top = S.max(1)
    cols = [*S.T, top, (S > NONE).sum(1)]
    names += [f"{variant}:δ:any", f"{variant}:labels"]
    c, n = context(T, top, f"{variant}:δ:any", NONE)
    cols, names = cols + c, names + n
    return np.stack(cols, 1), names


def logits_group(T):
    """The network's own odds per label from its logits: smoother than δ in steps of 0.25, but needs the logits."""
    L = logit_odds(T)
    cols, names = [*L.T], [f"raw:odds:{x}" for x in ["any", *TRACER]]
    for j in (0, 1):                    # all labels together, and names
        c, n = context(T, L[:, j], f"raw:odds:{['any', *TRACER][j]}", -20)
        cols, names = cols + c, names + n
    return np.stack(cols, 1), names


def logit_odds(T):
    """log odds of "some label" and of each label against everything else, from the 37 tag logits of the model tokens the
    text token touches (the best one counts)."""
    out = np.full((T.n, 1 + len(TRACER)), -20, np.float32)
    for g in T.tickets:
        z = np.load(RUNS / f"pii-tracer/logits/raw/{g.id}.npz")
        lg, off = z["logits"].astype(np.float32), z["offsets"]
        e = np.exp(lg - lg.max(1, keepdims=True))
        p = np.concatenate([e[:, 1:].sum(1, keepdims=True), e[:, 1:].reshape(len(e), len(TRACER), 4).sum(2)], 1)
        rest = e.sum(1, keepdims=True) - p
        odds = np.clip(np.log(p + 1e-9) - np.log(np.maximum(rest, 0) + 1e-9), -20, 20)
        i0 = np.searchsorted(g.ends, off[:, 0], "right")
        i1 = np.searchsorted(g.starts, off[:, 1], "left")
        for k in range(len(off)):
            for i in range(i0[k], i1[k]):       # usually one token
                np.maximum(out[g.lo + i], odds[k], out=out[g.lo + i])
    return out


def spans_group(T, path, short):
    """A scored or unscored snapshot: best score per label, and for "any label" also the neighbours."""
    preds = T.snap(path)
    labels = sources(preds)
    S = best_per_token(T, preds, labels, lambda s: s[3], 0)
    c, n = context(T, S.max(1), f"{short}:any", 0)
    return np.stack([*S.T, S.max(1), *c], 1), [f"{short}:{x}" for x in labels] + [f"{short}:any"] + n


# ---- evidence: the text itself --------------------------------------------------------------------------------------

CUES = {        # word stems around values, Ukrainian / Russian / English
    "birth": r"народж|рожд|\bд\.? ?[нр]\.|\bдн\b|\bdob\b|birth|\bborn\b|\bвік\b",
    "phone": r"\bтел|phone|\bмоб|mobile|\bдзвон|\bзвон|viber|whatsapp|\bsms\b|\bсмс\b|msisdn|\bномер",
    "address": r"адрес|address|\bвул|\bпросп|бульв|\bбуд\b|\bкв\b|street|\bул\b|\bм\.|\bмісто|індекс|\bzip\b|прожива|мешка",
    "gov_id": r"рнокпп|\bіпн\b|\bинн\b|rnokpp|\bipn\b|\btax|паспорт|passport|унзр|unzr|посвідч|licen[cs]e|id[- _]?карт|id[- ]card",
    "org": r"єдрпоу|едрпоу|edrpou|компан|company|\bтов\b|\bфоп\b|догов|contract|клієнт|client|customer|контрагент|\bllc\b",
    "money": r"\biban|рахун|\bсч[её]т|карт[аиоук]|\bcard|\bpan\b|account|оплат|payment|\bбанк|\bbank",
    "secret": r"парол|passw|\bpwd|token|токен|secret|\bключ|api[_-]?key|bearer|credential|webhook",
    "login": r"логін|логин|login|\buser|користувач|\buid\b|owner|author|автор|assignee|reporter|виконавець|профіл",
    "person": r"\bпан|\bдобр|\bдякую|\bпривіт|\bhi\b|\bhello|\bthanks|regards|повагою|\bm[rs]s?\b|менеджер|інженер|директор",
    "network": r"\bip\b|host|сервер|server|instance|endpoint|\bремот|remote|\bdns\b|\bnode|\bдб\b|\bdb\b|\burl\b",
    "fake": r"\btest|тест|example|приклад|sample|demo|dummy|fake|placeholder|mock|фейк|default|шаблон|template|xxx|зразок",
    "object": r"order|замовл|заказ|invoice|інвойс|накладн|\bttn\b|\bттн\b|build|version|версі|\btxn|transaction|commit|trace"
              r"|request|\bбілд|відділен",
    "date": r"created|updated|\bdue\b|створ|оновл|deadline|термін|реліз|release|заснов|founded|since|зареєстр|\bвід\b|\bдо\b",
}
CUES = {k: re.compile(v, re.I) for k, v in CUES.items()}
SIDES = {"/": "/\\", "_": "_", ".": ".", "@": "@", "=": ":=", "-": "-", "(": "()[]{}<>", "~": "~", '"': "\"'`«»", "+": "+#*",
         "%": "%&?", ",": ",;|"}
DATE = re.compile(r"\b(\d{4})[-./](\d{1,2})[-./](\d{1,2})|\b(\d{1,2})[-./](\d{1,2})[-./](\d{4}|\d{2})\b"
                  r"|\b(\d{1,2})\s+(?:січ|лют|бер|кві|тра|чер|лип|сер|вер|жов|лис|гру|янв|фев|мар|апр|мая|июн|июл|авг|сен|окт"
                  r"|ноя|дек|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\s+(\d{4})", re.I)
CLOCK = re.compile(r"(?<![\d:.])(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?:[.,]\d{1,6})?(?![\d:])")     # 10:15, 10:15:02.123
NUMBER = re.compile(r"\+?\(?\d[\d \-().]*\d")
FENCE = re.compile(r"\{(code|noformat|quote)[^}\n]*\}|```")
HEADER = re.compile(r"^[ >]*(?:h\d\.\s*)?[*\[#_-]{0,4}[^\n]{2,70}?(?:—|–|-|\||,|\(|\[).{0,12}\d{1,4}[-./]\d{1,2}[-./]\d{1,4}"
                    r"[ T,о-]{1,4}\d{1,2}:\d{2}")        # "*Name (login)* — 2026-01-11 10:15"
FIELD = re.compile(r"^[ >*|_-]*[^\W\d][^\n:=|]{1,30}[*_]*\s*[:=|]")      # "*Reporter:* ..."


def is_timestamp(text, a, b):
    """A date with a clock time in it or right after it: never a birth date."""
    return bool(CLOCK.search(text[a:b]) or CLOCK.match(text[b:b + 14].lstrip(" ,Tоbatв|")))


def lines_of(text):
    at, out = 0, []
    for ln in text.split("\n"):
        out.append((at, at + len(ln), ln))
        at += len(ln) + 1
    return out


def layout_ticket(text, toks):
    """Columns that describe one ticket's tokens from the text alone. {name: array}; group_of() sorts them into groups."""
    n = len(toks)
    a, b = np.array([t[0] for t in toks]), np.array([t[1] for t in toks])
    words = [text[x:y] for x, y in toks]
    col = {}

    # the shape of the token
    col["len"] = b - a
    digits = np.array([sum(c.isdigit() for c in w) for w in words])
    upper = np.array([sum(c.isupper() for c in w) for w in words])
    cyr = np.array([sum("Ѐ" <= c <= "ӿ" for c in w) for w in words])
    letters = col["len"] - digits
    col["digits"], col["upper"] = digits, upper
    col["cyrillic"], col["latin"] = cyr > 0, (letters - cyr) > 0
    col["title"] = np.array([w[0].isupper() and w[1:].islower() for w in words])
    col["lower"] = (letters > 0) & (upper == 0)
    col["hex"] = np.array([len(w) >= 6 and re.fullmatch(r"[0-9a-fA-F]+", w) is not None for w in words])
    col["switches"] = np.array([sum((x.isdigit() != y.isdigit()) or (x.islower() and y.isupper()) for x, y in zip(w, w[1:]))
                                for w in words])         # many changes between digits, lower and upper case = random string

    # the characters next to it
    for side, at in (("left", a - 1), ("right", b)):
        ch = [text[i] if 0 <= i < len(text) else "\n" for i in at]
        for k, chars in SIDES.items():
            col[f"{side}{k}"] = np.array([c in chars for c in ch])
        col[f"{side}space"] = np.array([c.isspace() for c in ch])

    # the chunk (no whitespace inside): URL, path, e-mail, identifier
    spans = [m.span() for m in re.finditer(r"\S+", text)]
    ci = np.searchsorted([y for _, y in spans], a, "right")
    chunks = [text[x:y] for x, y in spans]
    first = np.searchsorted(ci, ci, "left")
    size = np.bincount(ci, minlength=len(spans))[ci]
    col["chunk_tokens"], col["chunk_pos"] = size, np.arange(n) - first
    col["chunk_from_end"] = size - 1 - col["chunk_pos"]
    by_chunk = {"chunk_len": len, "chunk_digits": lambda c: sum(x.isdigit() for x in c), "chunk_url": lambda c: "://" in c,
                "chunk_at": lambda c: "@" in c, "chunk_slash": lambda c: c.count("/") + c.count("\\"),
                "chunk_eq": lambda c: "=" in c, "chunk_under": lambda c: c.count("_"), "chunk_dots": lambda c: c.count("."),
                "chunk_stars": lambda c: "**" in c or "xx" in c.lower()}
    for k, f in by_chunk.items():
        col[k] = np.array([f(c) for c in chunks], np.float32)[ci]

    # the line and the block
    lines = lines_of(text)
    li = np.searchsorted([y for _, y, _ in lines], a, "right")
    first = np.searchsorted(li, li, "left")
    col["line_pos"], col["line_tokens"] = np.arange(n) - first, np.bincount(li, minlength=len(lines))[li]
    col["line_no"], col["line_share"] = li, li / max(1, len(lines) - 1)
    inside, fenced, quoted, header, field = False, [], [], [], []
    for _, _, ln in lines:
        marks = len(FENCE.findall(ln))
        fenced.append(inside or marks > 0)
        inside ^= marks % 2 == 1
        quoted.append(ln.lstrip().startswith(">"))
        header.append(HEADER.match(ln) is not None)
        field.append(FIELD.match(ln) is not None)
    for k, v in (("fenced", fenced), ("quoted", quoted), ("comment_header", header), ("field_line", field)):
        col[k] = np.array(v)[li]
    col["after_header"] = np.array([False, *header[:-1]])[li]

    # numbers: how many digits belong together; dates: which year, and is it a timestamp
    run = np.zeros(n)
    for m in NUMBER.finditer(text):
        i0, i1 = np.searchsorted(b, m.start(), "right"), np.searchsorted(a, m.end(), "left")
        run[i0:i1] = np.maximum(run[i0:i1], sum(c.isdigit() for c in m.group()))
    col["number_digits"] = run
    year, clock = np.zeros(n), np.zeros(n)
    for m in DATE.finditer(text):
        i0, i1 = np.searchsorted(b, m.start(), "right"), np.searchsorted(a, m.end(), "left")
        y = int(m[1] or m[6] or m[8])
        year[i0:i1] = y if y > 99 else 1900 + y if y > 30 else 2000 + y
        clock[i0:i1] = is_timestamp(text, *m.span())
    col["date_clock"], col["YEAR"] = clock, np.clip(year, 0, 2100)      # YEAR is a feature group of its own, see YEAR_NOTE

    # cue words: tokens to the nearest one on the same line, and whether the line above has one
    for k, rx in CUES.items():
        at = np.unique(np.searchsorted(b, [m.end() - 1 for m in rx.finditer(text)], "right"))
        at = at[at < n]
        left, right = np.full(n, FAR), np.full(n, FAR)
        above = np.zeros(len(lines) + 1, bool)
        if len(at):
            j = np.searchsorted(at, np.arange(n), "right") - 1
            ok = (j >= 0) & (li[at[j]] == li)
            left[ok] = (np.arange(n) - at[j])[ok]
            j = np.minimum(np.searchsorted(at, np.arange(n), "left"), len(at) - 1)
            ok = (at[j] >= np.arange(n)) & (li[at[j]] == li)
            right[ok] = (at[j] - np.arange(n))[ok]
            above[li[at] + 1] = True
        col[f"cue<{k}"], col[f"cue>{k}"], col[f"cue^{k}"] = np.minimum(left, FAR), np.minimum(right, FAR), above[li]
    return {k: np.asarray(v, np.float32) for k, v in col.items()}


def same_group(T, tracer):
    """The same word elsewhere in the same ticket: how often, and how sure PII-Tracer is about the other mentions."""
    out = np.zeros((T.n, 3), np.float32)
    out[:, 1:] = NONE
    for g in T.tickets:
        where = {}
        for i, (a, b) in enumerate(g.toks):
            if b - a >= 3:
                where.setdefault(g.text[a:b].casefold(), []).append(g.lo + i)
        for at in where.values():
            if len(at) > 1:
                at = np.array(at)
                v = tracer[at]
                top, second = np.sort(v)[-1], np.sort(v)[-2]
                out[at, 0] = len(at)
                out[at, 1] = np.where(v == top, second, top)                # the best OTHER mention
                out[at, 2] = (v.sum() - v) / (len(at) - 1)
    return out, ["same:n", "same:best", "same:mean"]


# ---- the feature table ----------------------------------------------------------------------------------------------

class Table:
    """X.x [tokens x columns] float32, X.names, X.group (one name per column), X.easy: PII-Tracer finds no label at any δ <= +8."""

    def __init__(self, x, names, group, easy=None):
        self.x, self.names, self.group = x, list(names), np.array(group)
        if easy is None:
            easy = x[:, self.names.index("raw:δ:any")] == NONE if "raw:δ:any" in self.names else np.zeros(len(x), bool)
        self.easy = easy

    def pick(self, *groups):
        missing = set(groups) - set(self.group)
        if missing:
            raise KeyError(f"no such feature group: {missing}; have {sorted(set(self.group))}")
        m = np.isin(self.group, groups)
        return Table(self.x[:, m], [n for n, k in zip(self.names, m) if k], self.group[m], self.easy)


class Text:
    """A ticket without labels: what features() needs of a scoring.Gold."""

    def __init__(self, id, text):
        self.id, self.text, self.toks = id, text, [m.span() for m in TOKEN.finditer(text)]
        ends = [m.end() for m in CHUNK.finditer(text)]
        self.tok_chunk = [bisect_right(ends, a) for a, _ in self.toks]


def tokens(golds, snaps=None):
    """Flat view of all tickets' tokens. Only id, text and token offsets are used: no gold label.
    snaps: {path below data/: {id: {"spans": [...]}}}, system outputs given directly instead of read from the files."""
    T, at, line0, chunk0 = SimpleNamespace(golds=golds, tickets=[]), 0, 0, 0
    T.snap = lambda path: snaps[path] if snaps else load_snapshot(RUNS / path, golds)
    chunk, line = [], []
    for g in golds:
        s, e = np.array([t[0] for t in g.toks]), np.array([t[1] for t in g.toks])
        T.tickets.append(SimpleNamespace(id=g.id, text=g.text, toks=g.toks, starts=s, ends=e, lo=at, hi=at + len(s)))
        at += len(s)
        breaks = np.array([i for i, c in enumerate(g.text) if c == "\n"], int)
        ln = np.searchsorted(breaks, s)
        ch = np.array(g.tok_chunk, int)
        line.append(ln + line0)
        chunk.append(ch + chunk0)
        line0 += ln.max(initial=0) + 1
        chunk0 += ch.max(initial=0) + 1
    T.n, T.chunk, T.line = at, np.concatenate(chunk), np.concatenate(line)
    return T


LAYOUT = ("shape", "place", "header", "clock", "cues", "fake", "year")


def group_of(col):
    """The text features by how much they could live off this dataset's generator. shape, cues: the token and the words around
    it. place: where on the line and in the ticket. header: the generator's comment headers. clock: the date filter.
    fake: "test", "example", masked values (planted decoys). year: see YEAR_NOTE."""
    if col in ("YEAR", "date_clock"):
        return {"YEAR": "year", "date_clock": "clock"}[col]
    if col in ("comment_header", "after_header"):
        return "header"
    if col == "chunk_stars" or col.startswith("cue") and col.endswith("fake"):
        return "fake"
    if col.startswith("cue"):
        return "cues"
    return "place" if col.startswith("line_") or col in ("fenced", "quoted", "field_line") else "shape"


GROUPS = {"tracer": lambda T: tracer_group(T, "raw"), "logits": logits_group, "split": lambda T: tracer_group(T, "split"),
          **dict.fromkeys(LAYOUT), "same": None,            # built in features()
          "regex": lambda T: spans_group(T, "rules/hard+soft.jsonl", "rule"),
          "gliner-x": lambda T: spans_group(T, "gliner-x/raw.jsonl", "gx"),
          "gliner-multi": lambda T: spans_group(T, "gliner-multi/raw.jsonl", "gm"),
          "ner-uk": lambda T: spans_group(T, "ner-uk/raw.jsonl", "uk")}


# YEAR_NOTE: in this dataset every birth date is 1958-2005 and every other date 2023-2026, so the year of a date separates
# them perfectly. Real tickets have contracts from 2008 and children's birth dates. Hence a group of its own, off by default.
DEFAULT = ("tracer", "regex", "same", "clock", "shape", "cues", "fake", "place", "header")


def features(D, groups=tuple(GROUPS), snaps=None):
    T, xs, names, group = tokens(D.golds, snaps), [], [], []
    if set(LAYOUT) & set(groups):
        cols = [layout_ticket(g.text, g.toks) for g in T.tickets]
    for k in groups:
        if k in LAYOUT:
            nm = [c for c in cols[0] if group_of(c) == k]
            x = np.concatenate([np.stack([c[i] for i in nm], 1) for c in cols])
        elif k == "same":
            S = best_per_token(T, T.snap("pii-tracer-scored/raw.jsonl"), [f"tracer:{x}" for x in TRACER], strength, NONE)
            x, nm = same_group(T, S.max(1))
        else:
            x, nm = GROUPS[k](T)
        xs.append(x.astype(np.float32))
        names += nm
        group += [k] * len(nm)
    return Table(np.concatenate(xs, 1), names, group)


# ---- labels, models, cross-fitting ----------------------------------------------------------------------------------

def labels(D):
    """(token is PII [0/1], type index of its item or -1, ticket index) for every token."""
    ticket = np.repeat(np.arange(len(D.golds)), np.diff(D.g.tok_ptr))
    ty = np.concatenate([[-1 if i < 0 else TYPES.index(g.spans[i]["type"]) for i in g.tok_item] for g in D.golds])
    return D.g.tok_pii.astype(np.int8), ty.astype(np.int8), ticket


def hgb(**kw):
    args = dict(max_iter=150, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0,
                early_stopping=False, random_state=0)
    return HistGradientBoostingClassifier(**{**args, **kw})


def logreg(**kw):
    return make_pipeline(StandardScaler(), LogisticRegression(**{**dict(C=0.1, max_iter=300, tol=1e-3), **kw}))


MODELS = {"hgb": hgb, "logreg": logreg}


def fit_binary(x, y, w, model):
    return MODELS[model]().fit(x, y, **{"logisticregression__sample_weight" if model == "logreg" else "sample_weight": w})


def crossfit(D, X, model="hgb", nested=False, types=True, keep=None, F=None, y=None, thin=5, final=False):
    """Score every ticket with models trained on the other folds.

    keep: {fold: ticket mask} restricts the training tickets of a fold (learning curve, tickets that share values).
    y: other labels (the leakage tests shuffle them). thin: train on 1 in `thin` of the easy tokens (X.easy), each
    counting `thin` times: nearly the same model in less time. nested: True, or the number of the last
    fold: only its model and its nested scores are made. final: one more model, trained on all tickets.
    P.models: (P(PII) model, type model) per fold, then the final one."""
    F = F or folds(D)
    y0, ty, ticket = labels(D)
    y = y0 if y is None else y
    fold = np.empty(len(D.golds), int)
    for k, f in enumerate(F):
        fold[f] = k
    tf, n = fold[ticket], len(F)
    use = ~X.easy | (np.random.default_rng(0).random(len(y)) < 1 / thin)
    w = np.where(X.easy, float(thin), 1.0)
    out = SimpleNamespace(p=np.zeros(len(y)), types=np.zeros((len(y), len(TYPES)), np.float16), fold=fold, token_fold=tf,
                          nested=None, nested_types=None, models=[])

    def score(out_folds, into):
        """Train without the folds in out_folds; into: [(fold to score, where P(PII) goes, where the types go)]"""
        train = ~np.isin(tf, out_folds)
        if keep is not None and out_folds:
            train &= keep[out_folds[0]][ticket]
        tr = train & use
        m = fit_binary(X.x[tr], y[tr], w[tr], model)
        t = train & (ty >= 0)
        mt = hgb(max_iter=40, max_leaf_nodes=15).fit(X.x[t], ty[t]) if types else None
        for f, p, q in into:
            rows = np.flatnonzero(tf == f)
            p[rows] = m.predict_proba(X.x[rows])[:, 1]
            if types:
                q[np.ix_(rows, mt.classes_)] = mt.predict_proba(X.x[rows])
        return m, mt

    for k in range(n) if nested in (False, True) else [nested]:
        out.models.append(score([k], [(k, out.p, out.types)]))
    if final:
        out.models.append(score([], []))
    if nested:
        out.nested, out.nested_types = np.tile(out.p, (n, 1)), np.tile(out.types, (n, 1, 1))
        pairs = [(j, k) for j in range(n) for k in range(j + 1, n) if nested is True or k == nested]
        for j, k in pairs:
            # one model without folds j and k serves both directions
            score([j, k], [(j, out.nested[k], out.nested_types[k]), (k, out.nested[j], out.nested_types[j])])
    return out


def balanced(D, P, k=None, macro=1.0):
    """P(PII) turned into a score for one threshold that serves macro recall: the odds of PII times how much a token of its
    likely types is worth. A token of a rare type is worth more, because each type counts 1/11. macro=0: micro recall only.
    For a fixed loss this is the optimal order if the probabilities are right. Type counts come from the training folds.
    k=None: the cross-fitted scores; k: those for choosing a threshold for fold k (P.nested[k])."""
    _, ty, _ = labels(D)
    p, q = (P.p, P.types) if k is None else (P.nested[k], P.nested_types[k])
    out = np.zeros(len(p))
    for f in (range(P.token_fold.max() + 1) if k is None else [k]):
        n = np.maximum(1, np.bincount(ty[(ty >= 0) & (P.token_fold != f)], minlength=len(TYPES)))
        worth = macro * n.sum() / (len(TYPES) * n) + (1 - macro)
        rows = P.token_fold == f if k is None else slice(None)
        odds = p[rows] / np.maximum(1 - p[rows], 1e-6) * (q[rows].astype(float) @ worth)
        out[rows] = odds / (1 + odds)
    return out


# ---- tokens -> spans ------------------------------------------------------------------------------------------------

def linked(text, toks, chunk):
    """linked[i]: tokens i and i+1 belong to the same text run: same chunk, or only spaces (no line break) between."""
    return [chunk[i] == chunk[i + 1] or text[toks[i][1]:toks[i + 1][0]].strip(" \t") == "" for i in range(len(toks) - 1)]


def runs(p, link, floor):
    """Every maximal run of linked tokens with p >= t, for every t >= floor: [(first, last, t = lowest p inside)].
    The runs are nested, and keeping those with score >= t redacts exactly the tokens with p >= t (plus the punctuation
    between linked ones)."""
    out, open_ = [], []             # open runs as (first token, its lowest p), p increasing from bottom to top
    for i in range(len(p) + 1):
        v = p[i] if i < len(p) and p[i] >= floor else -1.0
        if i == len(p) or (i and not link[i - 1]):
            out += [(f, i - 1, q) for f, q in open_]
            open_ = []
        first = i
        while open_ and open_[-1][1] > v:
            first, q = open_.pop()
            out.append((first, i - 1, q))
        if v >= 0 and not (open_ and open_[-1][1] == v):
            open_.append((first, v))
    return out


def snapshot(D, p, types=None, floor=0.002, digits=4, name=None):
    """{ticket id: snapshot record}. Scores are rounded down to `digits` decimals so that equal
    evidence gives equal scores. types: P(type | PII) per token; the source is stack:<type> (or stack:<name>)."""
    q = np.floor(np.asarray(p, float) * 10 ** digits) / 10 ** digits
    out, hi = {}, 0
    for g in D.golds:
        lo, hi = hi, hi + len(g.toks)
        spans = []
        for i, j, sc in runs(q[lo:hi].tolist(), linked(g.text, g.toks, g.tok_chunk), floor):
            ty = TYPES[int(types[lo + i:lo + j + 1].sum(0).argmax())] if types is not None else "PII"
            spans.append((g.toks[i][0], g.toks[j][1], ty, sc, f"stack:{name or ty}"))
        out[g.id] = {"status": "ok", "spans": sorted(spans)}
    return out


def write(path, preds, **meta):
    """A snapshot file with the tickets in `preds` only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for i, r in preds.items():
            sp = [{"start": a, "end": b, "type": ty, "score": sc, "source": src} for a, b, ty, sc, src in r["spans"]]
            f.write(json.dumps({"id": i, "status": "ok", "spans": sp, **meta}, ensure_ascii=False) + "\n")


# ---- applying the trained model to new tickets ----------------------------------------------------------------------

MODEL = RESULTS / "model.pkl"


def save_model(P, X, groups, thresholds, path=MODEL):
    """thresholds: {"redact 0.01": [lowest score kept, per fold ..., for the final model]}"""
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = {g.id: int(P.fold[t]) for t, g in enumerate(P.golds)}
    with open(path, "wb") as f:
        pickle.dump({"models": P.models, "names": X.names, "groups": tuple(groups), "fold_of": ids, "thresholds": thresholds}, f)


def load_model(path=MODEL):
    """The file is a pickle written by train.py; it needs scikit-learn 1.9.1."""
    with open(path, "rb") as f:
        return pickle.load(f)


def span_tuple(s):
    return (s["start"], s["end"], s["type"], s["score"], s.get("source")) if isinstance(s, dict) else tuple(s)


def apply(model, tickets, tracer, rules, goal=None, production=False):
    """Score new tickets. Returns {id: {"status": "ok", "spans": [(start, end, type, score, source)]}}.

    tickets: [{"id", "text"}] (other keys are ignored: no gold label is read)
    tracer, rules: {id: spans} as in data/pii-tracer-scored/raw.jsonl and data/rules/hard+soft.jsonl, dicts or tuples
    goal: None = every span with its probability; "redact 0.01", "propose 0.99", ... = only those kept at that setting

    A ticket whose id is a dev ticket (also a rewritten one) is scored by the model, and cut at the threshold, of its fold,
    which never saw that ticket. Other ids get the final model, trained on all dev tickets; with production=True every id does."""
    golds = [Text(r["id"], r["text"]) for r in tickets]
    full = [g for g in golds if g.toks]
    out = {g.id: {"status": "ok", "spans": []} for g in golds}
    if not full:
        return out
    given = {"pii-tracer-scored/raw.jsonl": tracer, "rules/hard+soft.jsonl": rules}
    snaps = {k: {g.id: {"spans": [span_tuple(s) for s in v[g.id]]} for g in full} for k, v in given.items()}
    # spans_group needs at least one label: without this, a single ticket in which no regex fires crashes. Score 0 changes nothing.
    for k in snaps.keys() - {"pii-tracer-scored/raw.jsonl"}:
        snaps[k][full[0].id]["spans"].append((0, 1, "", 0.0, "regex:none"))
    X = features(SimpleNamespace(golds=full), model["groups"], snaps)
    fold_of = {} if production else model["fold_of"]
    col = {n: i for i, n in enumerate(X.names)}
    x = np.zeros((len(X.x), len(model["names"])), np.float32)       # a regex that fired nowhere here has no column: 0
    for j, n in enumerate(model["names"]):
        if n in col:
            x[:, j] = X.x[:, col[n]]
    which = np.repeat([fold_of.get(g.id, len(model["models"]) - 1) for g in full], [len(g.toks) for g in full])
    p, q = np.zeros(len(x)), np.zeros((len(x), len(TYPES)), np.float16)
    for k in np.unique(which):
        rows = np.flatnonzero(which == k)
        m, mt = model["models"][k]
        p[rows] = m.predict_proba(x[rows])[:, 1]
        q[np.ix_(rows, mt.classes_)] = mt.predict_proba(x[rows])
    out.update(snapshot(SimpleNamespace(golds=full), p, q, floor=0.0005))      # the floor with which the thresholds were chosen
    if goal:
        th = model["thresholds"][goal]
        for i, r in out.items():
            t = th[fold_of.get(i, len(th) - 1)]
            r["spans"] = [] if t is None else [s for s in r["spans"] if s[3] >= t]     # None (off): nothing is kept
    return out


if __name__ == "__main__":
    raise SystemExit("import this, or run train.py")
