# /// script
# requires-python = "==3.12.*"
# dependencies = ["typesafe-sdk==0.7.6"]
# ///
"""Run one question variant (design.VARIANTS) on a fixed ticket set and write its score file.

    uv run src/pipelines/jev/experiments/run_variant.py D2 --dry-run --show 3      # no API: questions, tokens, cost
    uv run src/pipelines/jev/experiments/run_variant.py D2 --limit 3               # smoke test (same score file, resumable)
    uv run src/pipelines/jev/experiments/run_variant.py D2                         # the tune set
    uv run src/pipelines/jev/experiments/run_variant.py D2 --set confirm           # stage 5 only

Writes (all under experiments/):
    scores/<variant>.<set>.jsonl       one line per ticket: the score of every chunk (word variants) or line (line
                                       variants), with tokens and cost. Failed tickets get a failure line and are retried
                                       on the next run; finished ones are skipped.
    scores/<variant>.<set>.meta.json   the resolved variant config and its hash: a changed variant can't resume.
    logs/<variant>.<set>.jsonl         every request's state, questions and answers, so any answer can be rerun.
    cache/answers.jsonl                answers by (model, salt, state, question): cache.py

Needs TYPESAFE_API_KEY (not for --dry-run). Tickets go to TypeSafe (US-hosted): synthetic dev tickets only.
"""

import argparse
import datetime
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))    # jev/: design.py, cache.py, common.py
import design as D  # noqa: E402
from cache import Cache  # noqa: E402

INPUT = SRC / "benchmark" / "data" / "dev.input.jsonl"
MAX_FAILS_IN_A_ROW = 5


def load_set(name):
    sets = json.loads((HERE / "sets.json").read_text(encoding="utf-8"))
    ids = sets[name]
    texts = {}
    for line in open(INPUT, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            texts[r["id"]] = r["text"]
    return [(i, texts[i]) for i in ids]


def dry_run(cfg, tickets, show):
    n_units = n_q = tok = over = 0
    examples = []
    for _, text in tickets:
        state, units, questions, assign = D.build(text, cfg)
        t = D.est_tokens(state) + sum(D.est_tokens(q) for q in questions.values())
        n_units += len(units)
        n_q += len(questions)
        tok += t
        over += t > D.REQUEST_LIMIT
        examples += list(questions.values())
    n = len(tickets)
    print(f"{cfg['name']}: {n} tickets | units/ticket {n_units / n:.0f} | distinct questions/ticket {n_q / n:.0f} | "
          f"est. tokens/ticket {tok / n / 1000:.1f}k in one request | est. ${tok * 0.042 / 1e6:.3f} for the set | "
          f"est. over the {D.REQUEST_LIMIT // 1000}k limit: {over} tickets (will be refused, then split) "
          f"(rough: {D.CHARS_PER_TOKEN} chars/token)")
    print("state keys:", list(D.state_of("", cfg)))
    for q in random.Random(0).sample(examples, min(show, len(examples))):
        print(json.dumps(q, ensure_ascii=False, indent=1))


def ok_ids(out):
    """Tickets whose last line in the score file is ok."""
    last = {}
    if out.exists():
        for line in open(out, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                last[r["id"]] = r["status"]
    return {i for i, st in last.items() if st == "ok"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("variant")
    ap.add_argument("--set", default="tune", choices=["tune", "confirm", "check"])
    ap.add_argument("--limit", type=int, help="only the first N tickets of the set")
    ap.add_argument("--dry-run", action="store_true", help="build the questions and estimate cost; no API calls")
    ap.add_argument("--show", type=int, default=0, help="with --dry-run: print N random questions")
    a = ap.parse_args()
    cfg = D.resolve(a.variant)
    tickets = load_set(a.set)[:a.limit]
    if a.dry_run:
        return dry_run(cfg, tickets, a.show)

    import common   # needs the SDK and the key

    stem = f"{a.variant}.{a.set}"
    out, meta_path, log_path = HERE / "scores" / f"{stem}.jsonl", HERE / "scores" / f"{stem}.meta.json", \
        HERE / "logs" / f"{stem}.jsonl"
    out.parent.mkdir(exist_ok=True)
    log_path.parent.mkdir(exist_ok=True)
    if out.exists() and not meta_path.exists():
        raise SystemExit(f"{out.name} exists without {meta_path.name}: can't tell what made it. Delete it to start over.")
    meta = {"variant": a.variant, "set": a.set, "model": D.MODEL, "config": cfg, "config_sha": D.config_sha(cfg),
            "design_sha": D.design_sha(),
            "chunker": "design.chunks (WORD, . : trimmed, a letter or digit)", "started": None}
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if (old["config_sha"], old["model"]) != (meta["config_sha"], meta["model"]):
            raise SystemExit(f"{meta_path.name} was made with another config or model. Make a new variant name, or "
                             f"delete {out.name} and {meta_path.name} to start over (the cache keeps paid answers).")
        if old.get("design_sha") != meta["design_sha"]:
            left = [tid for tid, _ in tickets if tid not in ok_ids(out)]
            if left:
                raise SystemExit(f"design.py changed since {out.name} was started, and {len(left)} of its tickets are "
                                 f"not done: they would get questions built by other code. Delete {out.name} and "
                                 f"{meta_path.name} to start over (the cache keeps paid answers).")
        meta = old
    else:
        meta["started"] = datetime.datetime.now().isoformat(timespec="seconds")
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    done = ok_ids(out)

    cache = Cache()
    in_a_row = n_ok = n_fail = 0
    est_sum = real_sum = 0
    shown_refusal = False
    cost = 0.0
    for tid, text in tickets:
        if tid in done:
            continue
        t0 = time.perf_counter()
        state, units, questions, assign = D.build(text, cfg)
        sk = cache.state_key(D.MODEL, cfg["salt"], state)
        p = {qid: cache.get(sk, q) for qid, q in questions.items()}
        todo = [(qid, q) for qid, q in questions.items() if p[qid] is None]
        reqs, refusals, err = [], [], None
        if todo:
            try:
                p.update(common.send(state, todo, lambda b, ans: cache.put_many(sk, [(q, ans[qid]) for qid, q in b]),
                              reqs, refusals))
            except common.SETUP_ERRORS:
                raise           # bad key, no access, unknown model: every ticket would fail the same way
            except (*common.TICKET_ERRORS, common.MissingAnswers) as e:
                err = e
        if refusals and not shown_refusal:
            print(f"  {tid}: request refused for its size, split in halves. The API said: {refusals[0]}")
            shown_refusal = True
        c = sum(r["cost_usd"] for r in reqs)
        cost += c
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": tid, "requests": reqs, "refused": refusals, "error": repr(err) if err else None},
                               ensure_ascii=False) + "\n")
        est = len(reqs) * D.est_tokens(state) + sum(D.est_tokens(q) for _, q in todo) if not err else 0
        real = sum(r["input_tokens"] for r in reqs) if not err else 0
        est_sum, real_sum = est_sum + est, real_sum + real
        full_est = D.est_tokens(state) + sum(D.est_tokens(q) for q in questions.values())
        row = {"id": tid, "requests": len(reqs), "refused": len(refusals), "full_est_tokens": round(full_est),
               "input_tokens": sum(r["input_tokens"] for r in reqs), "est_tokens": round(est),
               "cost_usd": c, "questions": len(questions), "sent": len(todo),
               "latency_s": round(time.perf_counter() - t0, 3)}
        if err:
            row = {"id": tid, "status": "api_error", "error": repr(err), **row}
            n_fail += 1
            in_a_row += 1
        else:
            key = "lines" if cfg["kind"] == "line" else "chunks"
            row = {"id": tid, "status": "ok", **row, key: [{**u, "p": p[q]} for u, q in zip(units, assign)]}
            n_ok += 1
            in_a_row = 0
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if in_a_row >= MAX_FAILS_IN_A_ROW:
            raise SystemExit(f"{in_a_row} API errors in a row, stopped (see {log_path.name}). Run again to resume.")
    print(f"-> {out}: {n_ok} tickets written, {n_fail} failed, {len(done)} already done, ${cost:.4f}")
    if real_sum:
        print(f"real / estimated input tokens: {real_sum / est_sum:.2f} (design.CHARS_PER_TOKEN = {D.CHARS_PER_TOKEN}; "
              f"divide it by this ratio to make --dry-run estimates real)")


if __name__ == "__main__":
    main()
