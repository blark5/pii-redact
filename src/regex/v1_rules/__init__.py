"""v1_rules: the regex rules (rules.py), as spans of the original text.

    detect(text) -> [{"start", "end", "type", "score", "source", "strength"}, ...]

score 1.0 for a hard hit (sensitive on its own), 0.5 for a soft one (a hint); placeholder ("neg") hits are left out.
source is "regex:<rule>". These are also the regex inputs of PII-Tracer's learned scorer. lib/test_lib.py checks they equal runs/regex.jsonl.

Note: rules.scan() matches on normalised text and returns strings, so the strings are mapped back with
lib/align.py (every occurrence). See README.md (Caveats).
"""

import sys
from pathlib import Path

from .rules import HARD, SOFT, scan

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lib.align import occurrences  # noqa: E402

SCORE = {HARD: 1.0, SOFT: 0.5}


def detect(text):
    best = {}
    for rule, cat, strength, match in scan(text):
        if strength not in SCORE:
            continue
        for a, b in occurrences(match, text):
            if SCORE[strength] > best.get((a, b), (0,))[0]:
                best[a, b] = (SCORE[strength], cat, f"regex:{rule}", strength)
    return [{"start": a, "end": b, "type": cat, "score": sc, "source": src, "strength": st}
            for (a, b), (sc, cat, src, st) in sorted(best.items())]
