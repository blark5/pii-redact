"""Pick the two fixed sets of 100 dev tickets and write sets.json. Standard library only.

    python3 src/pipelines/jev/experiments/make_sets.py            # refuses to overwrite sets.json
    python3 src/pipelines/jev/experiments/make_sets.py --add check   # one more disjoint set; the others stay as they are

tune:    the 100 tickets every variant runs on (stages 1-4 and 6).
confirm: 100 other dev tickets, used once, in stage 5.
check:   (added 2026-12-10) 100 more, disjoint from both: a held-out check of changes written from tune's errors (the
         policy v2), so that confirm stays unused until stage 5.

Each set is 90 tickets with PII and 10 without (dev has 80% / 20%; chosen as 90 / 10 because PII tickets are what
separates variants). Within each group, every stratum of the split (label x language x hard placement, as build.py
stored it in each ticket's meta) gets its share by largest remainder, and tickets are drawn at random within it.

The tune set is ordered so that its first 50 tickets are themselves a stratified half (45 + 5): running a variant with
--limit 50 gives a fair screening sample, and the rest of the set completes it later.
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
GOLD = HERE.parents[2] / "benchmark" / "data" / "dev.gold.jsonl"
OUT = HERE / "sets.json"
SIZE, SEED = 100, 20261210
SHARE = {1: 0.9, 0: 0.1}            # label -> share of the set


def allocate(groups, size):
    """Largest-remainder shares of `size` over the groups {key: [ids]}, proportional to their sizes."""
    total = sum(len(v) for v in groups.values())
    quota = {k: size * len(v) / total for k, v in groups.items()}
    n = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: (n[k] - quota[k], str(k)))[:size - sum(n.values())]:
        n[k] += 1
    return n


def add(name):
    """Append one more set of SIZE (same shares, strata by largest remainder over what is left), with its own seed."""
    sets = json.loads(OUT.read_text(encoding="utf-8"))
    if name in sets:
        raise SystemExit(f"set {name!r} exists")
    used = {i for k, v in sets.items() if isinstance(v, list) for i in v}
    rows = [json.loads(line) for line in open(GOLD, encoding="utf-8") if line.strip()]
    order = {r["id"]: i for i, r in enumerate(rows)}
    rng = random.Random(f"{SEED}-{name}")
    out = []
    for label, share in SHARE.items():
        groups = defaultdict(list)
        for r in rows:
            if r["label"] == label and r["id"] not in used:
                groups[tuple(r["meta"]["stratum"])].append(r["id"])
        for k in sorted(groups, key=str):
            rng.shuffle(groups[k])
        n = allocate(groups, round(SIZE * share))
        out += [i for k in groups for i in groups[k][:n[k]]]
    assert len(out) == SIZE and not set(out) & used
    sets[name] = sorted(out, key=order.get)
    OUT.write_text(json.dumps(sets, indent=1) + "\n", encoding="utf-8")
    label = {r["id"]: r["label"] for r in rows}
    print(f"{name}: {len(out)} tickets, {sum(label[i] for i in out)} with PII -> {OUT}")


def main():
    if sys.argv[1:2] == ["--add"]:
        return add(sys.argv[2])
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: the sets are fixed once made. Delete it to make new ones.")
    rows = [json.loads(line) for line in open(GOLD, encoding="utf-8") if line.strip()]
    order = {r["id"]: i for i, r in enumerate(rows)}
    rng = random.Random(SEED)
    sets = {"tune": [], "confirm": []}
    first_half = []
    for label, share in SHARE.items():
        groups = defaultdict(list)
        for r in rows:
            if r["label"] == label:
                groups[tuple(r["meta"]["stratum"])].append(r["id"])
        for k in sorted(groups, key=str):
            rng.shuffle(groups[k])
        n = allocate(groups, round(SIZE * share))
        if any(2 * n[k] > len(groups[k]) for k in groups):
            raise SystemExit("a stratum is too small for two disjoint sets")
        tune = {k: groups[k][:n[k]] for k in groups}
        sets["tune"] += [i for v in tune.values() for i in v]
        sets["confirm"] += [i for k in groups for i in groups[k][n[k]:2 * n[k]]]
        half = allocate({k: v for k, v in tune.items() if v}, round(SIZE * share / 2))
        first_half += [i for k, v in tune.items() if v for i in v[:half[k]]]
    first = set(first_half)
    sets["tune"] = sorted(first, key=order.get) + sorted(set(sets["tune"]) - first, key=order.get)
    sets["confirm"] = sorted(sets["confirm"], key=order.get)
    assert all(len(v) == SIZE for v in sets.values()) and not set(sets["tune"]) & set(sets["confirm"])
    label = {r["id"]: r["label"] for r in rows}
    OUT.write_text(json.dumps({"source": "src/benchmark/data/dev.gold.jsonl", "seed": SEED, "size": SIZE,
                               "share_with_pii": SHARE[1], "tune_first_half": 50, **sets}, indent=1) + "\n",
                   encoding="utf-8")
    for name, ids in sets.items():
        print(f"{name}: {len(ids)} tickets, {sum(label[i] for i in ids)} with PII")
    print(f"tune, first 50: {sum(label[i] for i in sets['tune'][:50])} with PII")
    print(f"-> {OUT}")


if __name__ == "__main__":
    sys.exit(main())
