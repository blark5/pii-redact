# /// script
# requires-python = "==3.12.*"
# dependencies = ["torch==2.15.0", "transformers==5.24.1", "tokenizers==0.23.3", "huggingface_hub==2.5.0",
#                 "numpy==2.5.5"]
# ///
"""perplexity-ai/PII-Tracer on every ticket, recorded as one snapshot per decoder bias δ.

    uv run src/pipelines/pii_tracer/run_tracer.py --smoke      # 20 dev tickets -> data/smoke/pii-tracer/
    uv run src/pipelines/pii_tracer/run_tracer.py              # all tickets   -> data/pii-tracer/ (resumes)

How it works:
1. The network runs once per ticket and input variant. Its per-token logits (37 BIOES tags) are cached in
   data/pii-tracer/logits/<variant>/<id>.npz (fp16), so δ can be changed later without running the model again.
2. The model's own Viterbi decoder is run on the cached logits with δ added to every non-O tag, one snapshot per δ:
   `raw.delta+0` is the model as shipped, positive δ redacts more, negative less. Each is one point (score 1.0); δ is
   picked on dev like a threshold.

Why δ on the tag logits and not the model's own viterbi_b_bias: b_bias only makes it easier to *enter* a multi-token
span (B-*); single-token spans (S-*) would not move.

Custom code: the model ships modeling_pii_masking.py (trust_remote_code). It was read in full at the pinned commit
(imports only torch and transformers; no file or network access beyond loading its tokenizer).
"""

import argparse
import time
import traceback

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModel

from ner_common import VARIANTS, load_tickets, logits_match, pick_device, recorder, show, text_sha, to_original, variant

REPO, COMMIT = "perplexity-ai/PII-Tracer", "d25c16f2e57e321f6d2527715c01df9112f956f5"
DELTAS = [-2, -1, 0, 1, 2, 3, 4, 6]
MAX_TOKENS, OVERLAP = 4096, 512       # the model's max_seq_len; longer texts run in overlapping token windows
TYPES = {"private_person": "PERSON_NAME", "private_email": "EMAIL", "private_phone": "PHONE",
         "private_address": "ADDRESS", "private_date": "DATE_OF_BIRTH", "account_number": "FINANCIAL",
         "secret": "CREDENTIAL", "private_url": "INFRASTRUCTURE", "other_pii": "PERSON_NAME"}   # mostly logins, which our gold tags as PERSON_NAME


def snap(v, d):
    return f"{v}.delta{d:+d}"


@torch.no_grad()
def encode(model, tok, text, dev):
    """(logits [T, 37] float32 numpy, offsets [T, 2], sensitivity). Over MAX_TOKENS: overlapping windows, and each
    token takes its logits from the window where it is furthest from an edge."""
    enc = tok(text, return_offsets_mapping=True, return_tensors="pt", truncation=False)
    ids = enc["input_ids"][0]
    offsets = enc["offset_mapping"][0].numpy().astype(np.int32)
    T = len(ids)
    starts = [0] if T <= MAX_TOKENS else list(range(0, T - OVERLAP, MAX_TOKENS - OVERLAP))
    logits = np.zeros((T, model.config.num_token_labels), dtype=np.float32)
    margin = np.full(T, -1)
    sens = 0.0
    for s in starts:
        e = min(s + MAX_TOKENS, T)
        x = ids[s:e].unsqueeze(0).to(dev)
        out = model(input_ids=x, attention_mask=torch.ones_like(x))
        lg = out.logits[0].float().cpu().numpy()
        sens = max(sens, float(out.sensitivity_logits.float().sigmoid()))
        pos = np.arange(s, e)
        left = pos - s if s > 0 else np.full(len(pos), T)        # the text's own start is not a window edge
        right = e - 1 - pos if e < T else np.full(len(pos), T)    # nor is its end
        m = np.minimum(left, right)
        take = m > margin[s:e]
        logits[s:e][take] = lg[take]
        margin[s:e][take] = m[take]
    return logits, offsets, sens, len(starts)


def decode(model, logits, offsets, text, delta):
    lg = torch.from_numpy(logits).float().clone()
    lg[:, 1:] += delta                 # column 0 is "O"
    spans = model.viterbi.decode(lg, [tuple(o) for o in offsets.tolist()], text=text)
    return [(s.start, s.end, s.label) for s in spans]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default=None, help="cuda | mps | cpu (default: the first one available)")
    a = ap.parse_args()

    path = snapshot_download(REPO, revision=COMMIT)
    dev = pick_device(a.device)
    if dev != "cpu":
        torch.set_num_threads(1)    # the CPU only runs Viterbi (37x37 steps): threads make it 2x slower
    model = AutoModel.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16).to(dev).eval()
    tok = model.tokenizer

    config = {"model": REPO, "commit": COMMIT, "deltas": DELTAS, "max_tokens": MAX_TOKENS, "overlap": OVERLAP,
              "dtype": "bfloat16", "variants": list(VARIANTS), "score": "1.0 (one point per delta)",
              "device": dev}
    tickets = load_tickets(limit=a.limit, smoke=a.smoke)
    failed, t_all = 0, time.time()
    with recorder("pii-tracer", config, a.smoke) as rec:
        cache = rec.dir / "logits"
        todo = [r for r in tickets if not all(rec.has(snap(v, d), r["id"]) for v in VARIANTS for d in DELTAS)]
        print(f"pii-tracer: {len(todo)} of {len(tickets)} tickets to do, device {dev}")
        for n, r in enumerate(todo, 1):
            for v in VARIANTS:
                missing = [d for d in DELTAS if not rec.has(snap(v, d), r["id"])]
                if not missing:
                    continue
                vtext, index = variant(r["text"], v)
                f = cache / v / f"{r['id']}.npz"
                t0, t_model = time.time(), None     # latency only when the model ran, not for a cache hit
                try:
                    cached = None
                    if f.exists():
                        try:
                            z = np.load(f)
                            if logits_match(z, f.parent, r["id"], r["text"]):     # the cache is keyed by id: changed text = stale
                                cached = z["logits"].astype(np.float32), z["offsets"]
                        except Exception:       # a file cut short by an interruption: compute again
                            f.unlink()
                    if cached:
                        logits, offsets = cached
                    else:
                        logits, offsets, sens, windows = encode(model, tok, vtext, dev)
                        t_model = round(time.time() - t0, 3)
                        f.parent.mkdir(parents=True, exist_ok=True)
                        tmp = f.with_name(f.stem + ".tmp.npz")      # written whole, then renamed
                        np.savez_compressed(tmp, logits=logits.astype(np.float16), offsets=offsets, sha=text_sha(r["text"]))
                        tmp.replace(f)
                        rec.log(r["id"], variant=v, sensitivity=round(sens, 4), tokens=len(offsets),
                                windows=windows, model_s=t_model)
                    found = {d: sorted({(*o, TYPES[lab], 1.0, f"tracer:{lab}")
                                        for s, t, lab in decode(model, logits, offsets, vtext, d)
                                        if (o := to_original(s, t, index))}) for d in missing}
                except Exception:
                    failed += 1
                    for d in missing:           # never overwrite a delta already saved
                        rec.save(snap(v, d), r["id"], status="api_error")
                    rec.log(r["id"], variant=v, error=traceback.format_exc())
                    continue
                for d, spans in found.items():
                    rec.save(snap(v, d), r["id"], spans, latency_s=t_model)
                    if a.smoke and v == "raw" and d in (0, 3):
                        print(f"  {r['id']} δ{d:+d} {len(spans):4d} spans  model {t_model or 0:4.1f}s  "
                              f"{len(offsets)} tokens  {r['meta']['language'][:28]}")
                        if d == 0:
                            show(r["text"], spans, n=4, seed=n)
            if n % 25 == 0:
                print(f"  {n}/{len(todo)}  {(time.time() - t_all) / n:.1f}s per ticket", flush=True)
    print(f"-> {rec.dir}  ({failed} failures, {(time.time() - t_all) / max(1, len(todo)):.1f}s per ticket for both "
          f"variants and {len(DELTAS)} deltas, device {dev})")
    raise SystemExit(failed > 0)


if __name__ == "__main__":
    main()
