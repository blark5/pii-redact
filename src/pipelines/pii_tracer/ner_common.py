"""Shared helpers for run_tracer.py and tracer_decode.py: tickets, the "split" input variant, windows, merging,
and the smoke-test printout. Standard library only, so every runner's isolated environment can import it.

The "split" variant inserts spaces around separators inside technical chunks, so a model sees the login in
`feature/dmytror/fix-auth` as a word: `feature / dmytror / fix - auth`. Characters are only inserted, never removed or
changed, so every character of the variant maps back to the original (or is an inserted space, index -1).
"""

import hashlib
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]
sys.path.insert(0, str(HERE))
from snapshots import RUNS, Recorder  # noqa: E402,F401  (re-exported for the runners)

DATASET = SRC.parent / "data" / "dataset.jsonl"
SPLIT = SRC / "benchmark" / "split.json"
SMOKE_ROOT = RUNS / "smoke"          # smoke runs live apart from the real ones
SMOKE_N, SMOKE_SEED = 20, 20261201
VARIANTS = ("raw", "split")


def load_tickets(subset="all", limit=None, smoke=False):
    """All tickets, or the dev / test split, in dataset order. smoke=True: a fixed random sample of SMOKE_N dev
    tickets (the same sample for every runner)."""
    rows = [json.loads(line) for line in open(DATASET, encoding="utf-8") if line.strip()]
    if smoke:
        subset = "dev"
    if subset in ("dev", "test"):
        ids = set(json.loads(SPLIT.read_text())[subset])
        rows = [r for r in rows if r["id"] in ids]
    if smoke:
        rows = sorted(random.Random(SMOKE_SEED).sample(rows, SMOKE_N), key=lambda r: r["id"])
    return rows[:limit] if limit else rows


# ---- the "split" input variant --------------------------------------------------------------------------------------

SEPARATORS = set("/_.-@=?&:%\\")
CHUNK = re.compile(r"\S+")


def split_separators(text):
    """(variant_text, index): index[k] is the original position of variant character k, or -1 for an inserted space.
    Only chunks with a letter and a separator are touched, so prose numbers like 3.11 or 08:00 stay as they are."""
    marked = set()
    for m in CHUNK.finditer(text):
        chunk = m.group()
        if any(ch.isalpha() for ch in chunk) and any(ch in SEPARATORS for ch in chunk):
            marked.update(m.start() + i for i, ch in enumerate(chunk) if ch in SEPARATORS)
    out, index = [], []
    for i, ch in enumerate(text):
        if i in marked:
            out += [" ", ch, " "]
            index += [-1, i, -1]
        else:
            out.append(ch)
            index.append(i)
    return "".join(out), index


def text_sha(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def logits_match(z, folder, ticket_id, text):
    """Were the cached logits z (an open .npz in `folder`) made from this ticket text? Files written since 2026-12-09
    carry the text's sha1; older ones are listed in folder/sha.json.
    A file in neither is treated as stale."""
    if "sha" in z.files:
        return str(z["sha"]) == text_sha(text)
    stamps = _stamps(str(folder))
    return stamps.get(ticket_id) == text_sha(text)


_STAMPS = {}


def _stamps(folder):
    if folder not in _STAMPS:
        f = Path(folder) / "sha.json"
        _STAMPS[folder] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    return _STAMPS[folder]


def variant(text, name):
    """(text the model sees, index back to the original; None for raw)."""
    return (text, None) if name == "raw" else split_separators(text)


def to_original(a, b, index):
    """A span [a, b) of the variant text -> the original span, or None if it covers only inserted spaces."""
    if index is None:
        return a, b
    orig = [index[k] for k in range(a, b) if index[k] >= 0]
    return (min(orig), max(orig) + 1) if orig else None


# ---- windows and merging --------------------------------------------------------------------------------------------

GLINER_WORD = re.compile(r"\w+(?:[-_]\w+)*|\S")   # GLiNER's own word splitter: its max_len counts these


def word_windows(text, max_words, overlap):
    """[(char_start, char_end)] windows of at most max_words GLiNER words, consecutive windows sharing `overlap`
    words, so an entity cut at one window's edge is whole in the next."""
    words = [m.span() for m in GLINER_WORD.finditer(text)]
    if len(words) <= max_words:
        return [(0, len(text))]
    out, step = [], max_words - overlap
    for i in range(0, len(words), step):
        j = min(i + max_words, len(words))
        out.append((words[i][0], words[j - 1][1]))
        if j == len(words):
            break
    return out


def dedupe(spans):
    """Spans as (start, end, type, score, source): one per (start, end, source), keeping the highest score.
    Overlapping spans with different boundaries are all kept (the evaluator takes their union)."""
    best = {}
    for s in spans:
        k = (s[0], s[1], s[4])
        if k not in best or s[3] > best[k][3]:
            best[k] = s
    return sorted(best.values())


def pick_device(wanted=None):
    """The requested device, else cuda, mps, or cpu. Passing "cuda" explicitly turns a broken driver into an
    immediate error rather than falling back silently to CPU."""
    import torch            # not at the top: the rest of this file is standard library only
    return wanted or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


# ---- smoke test printout --------------------------------------------------------------------------------------------

def show(text, spans, n=10, seed=0, width=30):
    """Print n random spans with context, to check that offsets point at the right text."""
    pick = random.Random(seed).sample(spans, min(n, len(spans)))
    for s in sorted(pick):
        a, b = s[0], s[1]
        left = text[max(0, a - width):a].replace("\n", "⏎")
        right = text[b:b + width].replace("\n", "⏎")
        score = f"{s[3]:.2f}" if len(s) > 3 and s[3] is not None else "-"
        src = s[4] if len(s) > 4 else ""
        print(f"    {score:>5} {src:<32} …{left}[{text[a:b]}]{right}…")


def recorder(run, config, smoke):
    """Real runs resume (a rebuilt dataset only adds tickets); smoke runs start over in data/smoke/.

    On resume, a ticket whose latest line is a failure counts as not done, so it is retried. The retry appends a new
    line; the evaluator and snapshots.py keep the last line per ticket."""
    if smoke:
        return Recorder(run, config=config, mode="overwrite", root=SMOKE_ROOT)
    rec = Recorder(run, config=config, mode="resume")
    for name in list(rec.done):
        p = rec.dir / f"{name}.jsonl"
        if p.exists():
            last = {}
            for line in open(p, encoding="utf-8"):
                if line.strip():
                    d = json.loads(line)
                    last[d["id"]] = d.get("status", "ok")
            rec.done[name] = {i for i, s in last.items() if s == "ok"}
    return rec
