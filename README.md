# PII Detection in Support Tickets: Can a System 1 Decision Model Replace an NER Stack?

This project investigates whether a **System 1 decision model** ([TypeSafe](https://typesafe.ai)'s **Jev**, which returns calibrated yes/no probabilities rather than generating text) can reliably detect personal data in support tickets — without training data, fine-tuning, or a GPU.

We evaluated PII detection on **2,437 multilingual support tickets** — mostly Ukrainian and Ukrainian interleaved with English technical terms, plus Russian/surzhyk and English. To establish a strong reference baseline, we evaluated multiple open NER models (GLiNER variants, Ukrainian NER, and `perplexity-ai/PII-Tracer`), selected the best performer (**PII-Tracer**), and stacked it with hand-written regex rules and a learned gradient-boosted scorer — then compared zero-shot Jev head-to-head against that stack and a standalone regex baseline on a held-out test set.

**Short answer: yes.** Zero-shot Jev reaches **98.0% macro recall** (**99.8% relaxed**, **93.3% fully clean tickets**) within a 1% non-PII token loss budget at **$0.38 per 1,000 tickets** — matching the trained `PII-Tracer + GBDT` stack on safe-ticket rate and outperforming it on relaxed recall, identifier names, dates of birth, and organisation/online IDs. Explore the results in the **[live interactive report](https://blark5.github.io/pii-redact/src/benchmark/performance.html)** or read the full breakdown in [`RESULTS.md`](RESULTS.md).

![Macro recall vs. token loss on the held-out test split](src/benchmark/results/comparison.test.png)

---

## Results at a Glance

Held-out **test split** (**1,705 tickets**, **28,487 PII spans** across 11 types) under a fixed **≤ 1.0% standalone non-PII token loss budget**. Every score cutoff was chosen on dev (732 tickets) and applied unchanged to test. Brackets are 95% stratified bootstrap intervals.

| System | Macro Recall | Relaxed Macro (≥50%) | Loss (FPR) | Safe Tickets | Cost / 1k Tickets |
|---|---:|---:|---:|---:|---:|
| **Regex + PII-Tracer + GBDT** (`pii-tracer`) | **98.9%** `[98.6–99.3]` | 99.2% `[98.9–99.5]` | 0.94% | 93.2% | local GPU |
| **Jev, zero-shot** (`jev`) | 98.0% `[97.5–98.5]` | **99.8%** `[99.7–99.9]` | 0.99% | **93.3%** | **$0.38** |
| **Regex + Jev** (`jev+regex`) | 98.0% `[97.5–98.4]` | **99.8%** `[99.7–99.9]` | 0.98% | 93.2% | $0.36 |
| **Regex baseline** (`regex`) | 57.0% `[55.7–58.3]` | 62.6% `[61.3–64.0]` | 0.15% | 3.4% | CPU (~4 ms) |

**Key findings:**
- **Decision models are viable for production-grade PII redaction.** `pii-tracer` leads by **+0.90 pp** on strict macro recall, while `jev` leads by **+0.63 pp** on relaxed recall (≥50% of each item hidden) and achieves identical safe-ticket rate (**93.3%** vs. **93.2%**) with no training data and no GPU.
- **Why strict vs. relaxed diverges:** Jev scores each distinct word independently, so it hides ≥50% of **100%** of addresses (97.3% of address characters), but leaves a short fragment exposed in ~15% of addresses (85.1% strict vs. 99.8% for `pii-tracer`). Conversely, Jev beats `pii-tracer` on `DATE_OF_BIRTH` (98.5% vs. 95.7%), `ORGANISATION_ID` (99.7% vs. 97.2%), `ONLINE_ID` (99.9% vs. 97.5%), and names inside code/branch identifiers (98.0% vs. 91.3%).
- **Regex is a weak standalone baseline (57.0% macro)** and adds no measurable gain on top of Jev (`jev+regex` vs. `jev`: −0.05 pp, n.s.).

👉 **Interactive report (live in browser):** [Open interactive ticket-diff viewer](https://blark5.github.io/pii-redact/src/benchmark/performance.html) *(or open [`src/benchmark/performance.html`](src/benchmark/performance.html) locally)*  
👉 **Full Markdown report** (per-type tables, hard slices, decoy analysis, ablations): [`RESULTS.md`](RESULTS.md)  
Raw tables: [`comparison.test.md`](src/benchmark/results/comparison.test.md) · [`comparison.dev.md`](src/benchmark/results/comparison.dev.md)

---

## Systems Compared

1. **Jev zero-shot (`jev`):** [TypeSafe](https://typesafe.ai)'s `jev-1.14.0` System 1 decision model. Given the ticket and a concise redaction policy, it scores each distinct word once (`P(PII)`), skipping a data-independent list of **59,230 common words** ([`skip_words.txt`](src/pipelines/jev/skip_words.txt)).
2. **PII-Tracer + learned scorer (`pii-tracer`):** Best open NER model from our model screening (`perplexity-ai/PII-Tracer`, beating GLiNER variants and Ukrainian NER), decoded across 73 Viterbi bias levels (`δ ∈ [-10, +8]`), combined with regex hits and ~155 token/layout/context features in a cross-fitted `HistGradientBoostingClassifier` ([`src/pipelines/pii_tracer/`](src/pipelines/pii_tracer/)).
3. **Regex baseline (`regex`):** Hand-written rules in [`src/regex/v1_rules/`](src/regex/v1_rules/) with checksum validation (Luhn, IBAN mod-97, Ukrainian RNOKPP tax IDs, EDRPOU company IDs) and placeholder filtering.

### Optimizing Jev: +16.9 pp Recall, 5.7× Lower Cost

Designed on disjoint 100-ticket dev subsets (`tune` → `check` → `confirm`) to prevent overfitting ([`src/pipelines/jev/experiments/`](src/pipelines/jev/experiments/)):

| Variant | Change | Macro Recall (≤1% loss) | Cost / 1k Tickets |
|---|---|---:|---:|
| `D2` | Initial policy v1, ±6-word context window | 82.0% (`tune`) | $1.98 |
| `P2` | Rewritten policy v2 (identifier names, device IDs, all value parts, label keep-list) | 98.8% (`tune`, +16.9 `*`) | $1.99 |
| `W3` / `W12` / `WL` | Varying context windows (±3, ±12, whole line) | 99.9 / 98.8 / 98.8% (n.s.) | $1.64–$3.45 |
| `V0S` | Distinct word only (no window), short prompt wording | 97.7% (`tune`, n.s.) | $0.58 |
| **`V0S` + skip list** | Skip 59k general-vocabulary words (49% fewer queries) | **97.5%** (`check`) / **99.5%** (`confirm`) | **$0.35** |

---

## Dataset & Evaluation

- **Benchmark ([`data/dataset.tar.gz`](data/dataset.tar.gz)):** **2,437** synthetic support tickets (**1,954** with PII, **483** clean), **40,852** PII spans across 11 types (`PERSON_NAME`, `INFRASTRUCTURE`, `EMAIL`, `ORGANISATION_ID`, `ONLINE_ID`, `PHONE`, `FINANCIAL`, `GOVERNMENT_ID`, `CREDENTIAL`, `ADDRESS`, `DATE_OF_BIRTH`), and **14,090** labelled look-alike decoys (masked cards, `example.com` emails, order/trace IDs, doc IPs, sample names).
- **Multilingual, realistic text:** Median 3,762 chars (~A4) containing logs, stack traces, URLs, config dumps, and tables; mostly Ukrainian and Ukrainian interleaved with English technical terms, plus Russian/surzhyk and English. Generated via a multi-stage seeded plan → generate → annotate → audit → fix pipeline (2,175 Gemini, 262 Claude; generator code excluded).
- **Fixed stratified split:** 732 dev / 1,705 test ([`src/benchmark/split.json`](src/benchmark/split.json)).
- **Core metrics ([`src/benchmark/scoring.py`](src/benchmark/scoring.py)):**
  - *Protected item:* at most `min(2, ⌊n/4⌋)` of an item's `n` alphanumeric characters remain visible (relaxed: ≥50% hidden).
  - *Macro recall:* unweighted mean across all 11 PII types.
  - *Loss (standalone FPR):* redacted non-PII tokens ÷ all non-PII tokens, excluding free spill adjacent to redacted PII (same chunk or ≤3 tokens).
  - *Safe tickets:* PII tickets with zero leaked items.

### Caveats

- **Synthetic data:** Dev and test come from the same generator, so test metrics measure out-of-sample generalisation within this synthetic distribution rather than live production tickets.
- **Learned scorer upper bound:** Some GBDT features (cue words, comment-header patterns) reflect knowledge of the dataset's taxonomy. Without them, `pii-tracer` scores **98.1%** on dev (matching zero-shot `jev`), and its recall drops 1.9 pp on Claude-written tickets vs. Gemini-written ones (vs. 0.4 pp for `jev`).

---

## Repository Layout

```text
README.md                       Overview and quickstart
RESULTS.md                      Full experimental report (tables, failure modes, ablations)
data/dataset.tar.gz             2,437-ticket synthetic benchmark (unpacks to data/dataset.jsonl)
src/
  benchmark/                    Scoring harness, bootstrap evaluation, and reports
    build.py                      Builds dev/test gold & input JSONLs from dataset.jsonl
    scoring.py                    Span protection, token loss, sweeps, stratified bootstrap
    evaluate.py                   Per-run evaluation, dev cutoff selection, plots & reports
    compare.py                    Paired cross-system comparison tables & chart
    performance.py                Builds performance.html (offline interactive ticket viewer)
    performance.html              Pre-built interactive viewer (live on GitHub Pages)
    results/                      Saved dev & test reports, metrics JSON, and PNG plots
  lib/                          Resumable run writer, regex loader, string-to-span alignment
  regex/v1_rules/               Checksum-validated regex ruleset
  pipelines/
    regex_only/                   Standalone regex baseline
    jev/                          Zero-shot Jev pipeline (final/, final_regex/, skip_words.txt)
      experiments/                  Dev ablation scripts, saved scores.tar.gz, skip-list builder
    pii_tracer/                   PII-Tracer GPU runner, Numba Viterbi decoder, GBDT stack
  runs/                         Saved system outputs (runs.tar.gz) + run metadata
```

---

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) (Python 3.12; every script declares its own inline dependencies).

### 1. Re-score saved runs & run tests (offline, ~1 min)

```bash
tar -xzf data/dataset.tar.gz -C data               # unpack data/dataset.jsonl
tar -xzf src/runs/runs.tar.gz -C src/runs          # unpack the four saved runs
uv run src/benchmark/build.py                      # build dev/test splits

uv run src/benchmark/evaluate.py                   # evaluate on dev (selects cutoffs)
uv run src/benchmark/evaluate.py --split test      # evaluate on test using frozen dev cutoffs
uv run src/benchmark/compare.py --split test       # -> src/benchmark/results/comparison.test.md

# unit & regression tests
uv run src/lib/test_lib.py
uv run src/benchmark/test_benchmark.py

# reproduce Jev dev ablation table offline from saved scores
bash src/pipelines/jev/experiments/compare_all.sh
```

### 2. Re-run detectors from scratch

```bash
# Regex baseline (CPU, ~5s)
uv run src/pipelines/regex_only/run.py --name regex.rerun

# Jev zero-shot (~$0.30 dev / ~$0.65 test)
TYPESAFE_API_KEY=... uv run src/pipelines/jev/run.py final --out /tmp/jev
TYPESAFE_API_KEY=... uv run src/pipelines/jev/run.py final --out /tmp/jev --split test

# PII-Tracer + GBDT stack (GPU for logits, then CPU ~3 min)
uv run src/pipelines/pii_tracer/run_tracer.py
uv run src/pipelines/pii_tracer/tracer_decode.py scored
uv run src/pipelines/pii_tracer/train.py
```
