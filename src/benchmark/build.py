# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.5.5"]
# ///
"""Write the benchmark data: for each split, the gold file and the input file that pipelines read.

    uv run src/benchmark/build.py        # data/dataset.jsonl + benchmark/split.json -> benchmark/data/

    data/dev.gold.jsonl    every field of the dataset row (id, text, label, spans, negatives, meta, warnings); meta also
                           gets "split" and "stratum" (label, language, has a hard placement), computed on the whole
                           dataset, so every run is resampled the same way
    data/dev.input.jsonl   {"id", "text"}: all a pipeline may read
    data/test.*.jsonl      the same for the test split
    data/build.json        sha256 of the inputs and outputs, and the counts

The split is fixed (split.json, seed recorded there). Rows keep the order of data/dataset.jsonl.
Pipelines read only data/dev.input.jsonl until the systems are frozen; test is run once, at the end.
"""

import hashlib
import json
from pathlib import Path

from scoring import SPLITS, strata

HERE = Path(__file__).resolve().parent
DATASET = HERE.parents[1] / "data" / "dataset.jsonl"
SPLIT = HERE / "split.json"
DATA = HERE / "data"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    rows = [json.loads(line) for line in open(DATASET, encoding="utf-8") if line.strip()]
    sp = json.loads(SPLIT.read_text(encoding="utf-8"))
    have = {r["id"] for r in rows}
    listed = {i for s in SPLITS for i in sp[s]}
    if have != listed or sum(len(sp[s]) for s in SPLITS) != len(listed):
        raise SystemExit(f"split.json does not match {DATASET.name}: {len(listed - have)} split ids missing from the "
                         f"dataset, {len(have - listed)} tickets in no split (or an id in both splits)")
    stratum = {i: key for key, ids in strata(rows).items() for i in ids}
    split_of = {i: s for s in SPLITS for i in sp[s]}

    DATA.mkdir(exist_ok=True)
    out = {"dataset": {"path": "data/dataset.jsonl", "sha256": sha(DATASET), "tickets": len(rows)},
           "split": {"path": "src/benchmark/split.json", "sha256": sha(SPLIT), "seed": sp.get("seed")}, "files": {}}
    for s in SPLITS:
        part = [r for r in rows if split_of[r["id"]] == s]
        gold, inp = DATA / f"{s}.gold.jsonl", DATA / f"{s}.input.jsonl"
        with open(gold, "w", encoding="utf-8") as fg, open(inp, "w", encoding="utf-8") as fi:
            for r in part:
                g = {**r, "meta": {**r["meta"], "split": s, "stratum": list(stratum[r["id"]])}}
                fg.write(json.dumps(g, ensure_ascii=False) + "\n")
                fi.write(json.dumps({"id": r["id"], "text": r["text"]}, ensure_ascii=False) + "\n")
        for f in (gold, inp):
            out["files"][f.name] = {"sha256": sha(f), "tickets": len(part)}
        print(f"{s}: {len(part)} tickets -> {gold.name}, {inp.name}")
    (DATA / "build.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
