"""Jev + regex, run "jev+regex" (a control, not the chosen system): the Jev spans of final/ unchanged, plus the regex
hard hits (score 1.0); soft hits dropped. Jev spans take the type of a regex hit they overlap, else PERSON_NAME. Same
answers and cache as final/, so on tickets it has run this asks nothing. cost_usd as final/'s (regex costs ~4 ms of CPU)."""

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("jev_final_attempt", HERE.parent / "final" / "attempt.py")
J3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(J3)
sys.modules["jev_final_attempt"] = J3

RUN_NAME = "jev+regex"
REGEX = "v1_rules"
MODEL = J3.MODEL
CONFIG = {**J3.CONFIG, "base_attempt": "final", "regex_kept": "hard hits only (score 1.0)",
          "jev_type": "type of an overlapping regex hit, else PERSON_NAME",
          "final_sha": __import__("hashlib").sha256((HERE.parent / "final" / "attempt.py").read_bytes()).hexdigest()[:12]}


def find(text, regex_spans):
    hard = [dict(s) for s in regex_spans if s["score"] >= 1.0]
    spans, reqs = J3.find(text, [])
    for s in spans:
        s["type"] = next((h["type"] for h in hard if h["start"] < s["end"] and s["start"] < h["end"]), "PERSON_NAME")
    return hard + spans, reqs
