"""The chosen Jev system, run "jev" (design variant V0S, no regex): one Noul per distinct word value of the ticket, with no
context and a short wording, asked over the ticket and redaction policy v2 (design.py). Words on skip_words.txt (59k
forms written from general language knowledge, not from the data, then reviewed adversarially; exact match) are never
asked. Every chunk takes its value's P(yes) as its score. No regex: on dev, regex v1 hard hits on top of Jev changed
macro recall by -0.04 [-0.55, +0.33] points. Every span is typed PERSON_NAME: Jev was asked "PII or not", not which
kind, and the type doesn't enter recall or FPR. cost_usd is what the ticket's request costs: real tokens when asked;
for answers reused from the cache, the request's character estimate times V0S's measured real/estimated token ratio."""

import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
JEV = HERE.parent
sys.path.insert(0, str(JEV))        # jev/: common.py, design.py, cache.py (the driver puts it there too)
import common  # noqa: E402
import design as D  # noqa: E402
from cache import Cache  # noqa: E402

VARIANT = "V0S"
SKIP_FILE = JEV / "skip_words.txt"
MIN_SCORE = 0.01            # Jev spans below this are left out (they only matter far beyond any budget)
RATIO = 0.752               # V0S real / estimated input tokens over 732 dev tickets (0.743 on 300, 0.758 on 432)

RUN_NAME = "jev"
REGEX = None                # the driver then passes no regex spans
MODEL = D.MODEL
_CFG = {k: v for k, v in D.resolve(VARIANT).items() if k != "name"}
_SKIP = {w.strip() for w in open(SKIP_FILE, encoding="utf-8") if w.strip() and not w.startswith("#")}
# the driver hashes only this folder's .py files and common.py: hash the design and cache code too, so a change there
# can't be resumed under this name
_JEV_SHA = hashlib.sha256(b"".join(p.name.encode() + p.read_bytes() for p in (JEV / "design.py", JEV / "cache.py"))).hexdigest()[:12]
CONFIG = {
    "variant": VARIANT, "design_code_sha": _JEV_SHA, "design": _CFG, "config_sha": D.config_sha(D.resolve(VARIANT)),
    "skip_list": SKIP_FILE.name,
    "skip_sha": hashlib.sha256(SKIP_FILE.read_bytes()).hexdigest()[:12],
    "jev_min_score": MIN_SCORE, "jev_type": "PERSON_NAME",
    "cost": f"real tokens when asked; cached answers: character estimate x {RATIO}",
}

_cache = None


class MissingAnswers(common.TypeSafeAPIConnectionError):
    """Some answers didn't come back: the driver records the ticket as failed (it retries it on the next run)."""

    def __init__(self, msg):
        Exception.__init__(self, msg)
        self.msg = msg

    def __str__(self):
        return self.msg

    def __repr__(self):
        return f"MissingAnswers({self.msg!r})"


def find(text, regex_spans):
    global _cache
    if _cache is None:
        _cache = Cache()
    state, units, questions, assign = D.build(text, _CFG)
    asked = {q for u, q in zip(units, assign) if u["text"] not in _SKIP}
    sk = _cache.state_key(MODEL, _CFG["salt"], state)
    p = {q: _cache.get(sk, questions[q]) for q in asked}
    todo = [(q, questions[q]) for q in sorted(asked, key=lambda x: int(x[1:])) if p[q] is None]

    reqs = []
    if todo:
        def on_answers(got, answers):
            _cache.put_many(sk, [(question, answers[qid]) for qid, question in got])
        try:
            p.update(common.send(state, todo, on_answers, reqs, []))
        except common.MissingAnswers as e:
            raise MissingAnswers(str(e)) from None
    cached = [q for q in asked if q not in dict(todo)]
    if cached:      # the cost of the reused part, as if asked: estimated, at V0S's measured ratio
        est = (0 if todo else D.est_tokens(state)) + sum(D.est_tokens(questions[q]) for q in cached)
        reqs.append({"cached": True, "questions": {}, "input_tokens": 0,
                     "cost_usd": est * RATIO * common.PRICE_PER_INPUT_TOKEN})

    spans = []
    for u, q in zip(units, assign):
        if q in asked and p[q] >= MIN_SCORE:
            spans.append({"start": u["start"], "end": u["end"], "type": "PERSON_NAME",
                          "score": float(p[q]), "source": "jev"})
    return spans, reqs
