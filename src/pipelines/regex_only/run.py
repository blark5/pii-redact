# /// script
# requires-python = "==3.12.*"
# dependencies = []
# ///
"""Regex alone: the floor every pipeline is compared with, and the smallest example of a pipeline.

    uv run src/pipelines/regex_only/run.py                    # dev, regex v1_rules -> runs/regex.jsonl
    uv run src/pipelines/regex_only/run.py --regex NAME       # another variant in regex/ -> runs/regex-NAME.jsonl
    uv run src/pipelines/regex_only/run.py --split test       # only once the systems are frozen

Hard hits score 1.0 and soft hits 0.5, so evaluate.py sees two cutoffs: hard only, or hard + soft.
"""

import argparse
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))
from lib.regexes import load  # noqa: E402
from lib.runs import Run  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regex", default="v1_rules")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--name", help="run name (default: regex-<variant>, with v1_rules -> regex)")
    a = ap.parse_args()
    detect = load(a.regex)
    name = a.name or ("regex" if a.regex == "v1_rules" else f"regex-{a.regex}")
    with Run(name, pipeline="pipelines/regex_only", regex=a.regex,
             config={"scores": {"hard": 1.0, "soft": 0.5}},
             notes=["Regex alone, for reference: how much each model adds on top of it."]) as run:
        n = 0
        for t in run.tickets(a.split):
            t0 = time.perf_counter()
            spans = detect(t["text"])
            run.save(t["id"], [{k: s[k] for k in ("start", "end", "type", "score", "source")} for s in spans],
                     latency_s=round(time.perf_counter() - t0, 4))
            n += 1
    print(f"-> runs/{name}.jsonl ({n} tickets written)")


if __name__ == "__main__":
    main()
