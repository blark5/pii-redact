"""The gold side of the dev tickets as flat arrays, and the cross-fitting folds. Used by stack.py.

    D = load()          # the 732 dev tickets (benchmark/data/dev.gold.jsonl), as Data
    F = folds(D)        # 5 ticket folds, stratified like the split

Paths: DATA is this folder's data/ (not in the repo), where run_tracer.py, tracer_decode.py and train.py write.
"""

import sys
from collections import defaultdict, namedtuple
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]
DATA = HERE / "data"
RUNS = RESULTS = DATA
sys.path[:0] = [p for p in (str(HERE), str(SRC / "benchmark")) if p not in sys.path]
from scoring import TYPES, load_gold, load_snapshot, tolerance, weights  # noqa: E402,F401  (the benchmark's scorer)

G = namedtuple("G", "tok_ptr tok_a tok_b tok_pii tok_decoy tok_chunk item_ptr item_a item_b item_type item_tol "
                    "pos_ptr pos ws_ptr ws label n_nonpii max_len")

class Data:
    """The gold side as flat arrays. Offsets are within each ticket's text."""

    def __init__(self, golds):
        self.golds = golds
        cat = lambda rows, dt: np.array([x for r in rows for x in r], dtype=dt)               # noqa: E731
        ptr = lambda rows: np.concatenate([[0], np.cumsum([len(r) for r in rows])]).astype(np.int64)  # noqa: E731
        items = [s for g in golds for s in g.spans]
        pos = [p for g in golds for p in g.item_alnum]
        ws = [[c.isspace() for c in g.text] for g in golds]
        self.item_ticket = np.repeat(np.arange(len(golds)), [len(g.spans) for g in golds])
        self.item_type = np.array([TYPES.index(s["type"]) for s in items])
        self.items = items
        self.g = G(ptr([g.toks for g in golds]), cat([[a for a, _ in g.toks] for g in golds], np.int32),
                   cat([[b for _, b in g.toks] for g in golds], np.int32),
                   cat([[i >= 0 for i in g.tok_item] for g in golds], np.bool_),
                   cat([[i >= 0 for i in g.tok_decoy] for g in golds], np.bool_),
                   cat([g.tok_chunk for g in golds], np.int32),
                   ptr([g.spans for g in golds]), np.array([s["start"] for s in items], np.int32),
                   np.array([s["end"] for s in items], np.int32), self.item_type.astype(np.int32),
                   np.array([tolerance(len(p)) for p in pos], np.int32), ptr(pos), cat(pos, np.int32),
                   ptr(ws), cat(ws, np.bool_), np.array([bool(g.label) for g in golds]),
                   np.array([sum(i < 0 for i in g.tok_item) for g in golds], np.int64),
                   max(len(g.text) for g in golds))
        self._W = None

    def slice(self, name, value):
        """Mask over items: hard=identifier, language=uk, kind=dob, ... (names as in Gold.slices)."""
        return np.array([(name, value) in g.slices(s) for g in self.golds for s in g.spans])

    @property
    def W(self):
        """Stratified bootstrap weights over tickets (resamples x tickets), the same for every system."""
        if self._W is None:
            self._W = weights(self.golds)
        return self._W


def load(split="dev"):
    if split != "dev":
        raise SystemExit("the scorer is trained on dev only")
    return Data(load_gold("dev"))


def folds(D, n=5, seed=0):
    """n ticket folds, stratified like the split (label x language x hard placement). seed=0 is the standard one."""
    rng, by = np.random.default_rng(seed), defaultdict(list)
    for i, g in enumerate(D.golds):
        by[str(g.stratum)].append(i)
    order = [i for key in sorted(by) for i in rng.permutation(by[key])]
    return [np.array(sorted(order[f::n])) for f in range(n)]
