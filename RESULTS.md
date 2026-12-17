# Experimental Report: PII Detection in Multilingual Support Tickets

Full evaluation of four PII-detection systems on a held-out test split (**1,705 tickets**, **28,487 PII spans**, **11 entity types**), plus the dev-set ablation study that produced the final zero-shot Jev pipeline.

All systems are scored on identical tickets by the same harness ([`src/benchmark/scoring.py`](src/benchmark/scoring.py)). Every score cutoff is selected strictly on the dev split (**732 tickets**) under a fixed **≤ 1.0% standalone non-PII token loss budget** and applied unchanged to test. Confidence intervals and significance markers (`*`) come from a **1,000-resample stratified bootstrap** over tickets (paired across systems).

---

## 1. Headline Results

### Test Split (1,705 tickets, 28,487 PII items)

| System (Run) | Dev Cutoff | Macro Recall | Relaxed Macro (≥50%) | Micro Recall | Loss (FPR) | Precision | Safe Tickets | Cost / 1k Tickets |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Regex + PII-Tracer + GBDT** (`pii-tracer`) | 0.0179 | **98.9%** `[98.6–99.3]` | 99.2% `[98.9–99.5]` | 99.4% | 0.94% `[0.88–1.00]` | 89.1% | 93.2% | local GPU |
| **Jev, zero-shot** (`jev`) | 0.48 | 98.0% `[97.5–98.5]` | **99.8%** `[99.7–99.9]` | **99.5%** | 0.99% `[0.92–1.06]` | 89.0% | **93.3%** | **$0.38** |
| **Regex + Jev** (`jev+regex`) | 0.49 | 98.0% `[97.5–98.4]` | **99.8%** `[99.7–99.9]` | **99.5%** | 0.98% `[0.91–1.05]` | 89.2% | 93.2% | $0.36 |
| **Regex baseline** (`regex`) | 0.50 | 57.0% `[55.7–58.3]` | 62.6% `[61.3–64.0]` | 32.4% | 0.15% `[0.13–0.17]` | 96.1% | 3.4% | CPU (~4 ms) |

- **Threshold transfer:** Every scored system passed the dev-to-test transfer check — test macro recall and standalone FPR matched dev within sampling noise, and all four runs stayed within the 1.0% loss budget on test.
- **No failed or missing tickets:** 1,705 / 1,705 tickets completed cleanly for all four runs (`0` invalid spans).

![Macro recall vs. token loss on the test split](src/benchmark/results/comparison.test.png)

### Paired Bootstrap Differences vs. `pii-tracer` (Test)

Differences are `system − pii-tracer` in percentage points (`*` = 95% CI excludes 0):

| System | Δ Macro Recall | Δ Relaxed Macro | Δ Micro Recall | Δ Loss (FPR) | Δ Safe Tickets | Items Only This / Only Ref |
|---|---:|---:|---:|---:|---:|---:|
| `jev` | **−0.90** `[-1.47, -0.36] *` | **+0.63** `[+0.34, +0.96] *` | +0.11 `[-0.05, +0.28]` | +0.05 `[-0.03, +0.12]` | +0.15 `[-1.54, +1.90]` | 157 / 125 |
| `jev+regex` | **−0.95** `[-1.55, -0.40] *` | **+0.64** `[+0.35, +0.96] *` | +0.10 `[-0.07, +0.27]` | +0.04 `[-0.03, +0.12]` | +0.00 `[-1.83, +1.83]` | 157 / 129 |
| `regex` | **−41.92** `[-43.16, -40.58] *` | **−36.56** `[-37.91, -35.15] *` | **−67.01** `[-67.86, -66.13] *` | **−0.79** `[-0.85, -0.74] *` | **−89.83** `[-91.44, -88.22] *` | 2 / 19,092 |

Key takeaways:
1. **`pii-tracer` and `jev` trade the lead depending on partial-redaction tolerance.** `pii-tracer` leads by **0.90 pp** on strict macro recall, while `jev` leads by **0.63 pp** on relaxed macro recall (≥50% of characters hidden) and protects more total individual PII items (157 unique catches vs. 125 for `pii-tracer`).
2. **Regex adds nothing on top of Jev.** `jev+regex` differs from `jev` by **−0.05 pp** macro recall (not significant; dev: +0.15 pp, n.s.).
3. **Zero-shot vs. trained stack trade-off.** `jev` requires no labelled training data, no GPU, and no custom feature engineering, at **$0.38 per 1,000 tickets**. `pii-tracer` runs locally on GPU+CPU, but its trained GBDT scorer uses cue words and header features tailored to ticket structure (see [Caveats](#6-methodology--caveats)).

### Dev Split Reference (732 tickets, 12,365 PII items)

| System | Cutoff | Macro Recall | Relaxed Macro (≥50%) | Micro Recall | Loss (FPR) | Safe Tickets |
|---|---:|---:|---:|---:|---:|---:|
| `pii-tracer` *(cross-fitted)* | 0.0179 | **99.1%** `[98.6–99.5]` | 99.3% `[98.8–99.7]` | 99.4% | 1.00% `[0.90–1.09]` | 93.0% |
| `jev+regex` | 0.49 | 98.2% `[97.3–98.9]` | **99.6%** `[99.0–99.9]` | **99.6%** | 0.99% `[0.89–1.08]` | **95.1%** |
| `jev` | 0.48 | 98.1% `[97.2–98.8]` | 99.5% `[98.9–99.9]` | 99.5% | 0.97% `[0.88–1.06]` | 94.2% |
| `regex` | 0.50 | 57.8% `[55.9–59.6]` | 63.6% `[61.4–65.6]` | 32.1% | 0.18% `[0.14–0.21]` | 3.1% |

---

## 2. Recall by PII Type & Failure-Mode Analysis (Test)

| PII Type | Items | `pii-tracer` | `jev` | `jev+regex` | `regex` | Notes |
|---|---:|---:|---:|---:|---:|---|
| `PERSON_NAME` | 18,830 | 99.7% | **99.9%** | **99.9%** | 13.3% | Jev handles inflected Ukrainian/Russian names & identifier names |
| `INFRASTRUCTURE` | 3,429 | 99.0% | **99.6%** | **99.6%** | 87.1% | Internal hostnames, IPs, connection strings |
| `ONLINE_ID` | 1,043 | 97.5% | **99.9%** | **99.9%** | 25.8% | Handles, UUIDs, device/advertising IDs, user IDs |
| `EMAIL` | 947 | **100.0%** | **100.0%** | **100.0%** | 91.9% | Saturated for both learned and zero-shot detectors |
| `ORGANISATION_ID` | 935 | 97.2% | 99.7% | **99.8%** | 41.5% | EDRPOU, contract & client IDs (`pii-tracer` misses 7% of contracts) |
| `PHONE` | 749 | **100.0%** | 99.7% | 99.7% | **100.0%** | Regex rules already saturate phones |
| `FINANCIAL` | 655 | 99.7% | **100.0%** | **100.0%** | 95.9% | IBANs & payment cards (Luhn/mod-97 checksums) |
| `CREDENTIAL` | 518 | **100.0%** | 99.4% | 99.6% | 75.5% | API keys, JWTs, bearer tokens, prose passwords |
| `ADDRESS` | 496 | **99.8%** | 85.1% | 84.3% | 0.4% | **Jev's primary strict-recall gap** (see below) |
| `GOVERNMENT_ID` | 489 | **99.6%** | 96.5% | 96.5% | 67.3% | Jev misses 16/52 `driver_licence` codes (short alphanumeric tokens) |
| `DATE_OF_BIRTH` | 396 | 95.7% | **98.5%** | 98.2% | 28.5% | `pii-tracer` misses more DOBs where cue words are absent |

### Why Jev Trails on Addresses Under Strict Recall (85.1% vs. 99.8%)

Jev scores each distinct word independently without span-level boundary merging. On **100.0%** of test addresses, Jev hides at least half of the address — covering **97.3% of all address letters and digits** — so relaxed recall is **100.0%**. However, in ~15% of addresses a short fragment (such as a building/apartment token or short street descriptor) stays visible, exceeding the strict `min(2, ⌊n/4⌋)` leaked-character allowance.

By contrast, `pii-tracer` operates on contiguous token sequences with BIOES Viterbi decoding plus neighbour context features, so once it detects an address it almost always redacts the entire span (**99.8%** strict recall).

---

## 3. Hard Slices, Multilingual Robustness & False-Positive Profile (Test)

### Hard Placements & Cross-Generator Generalisation

| Slice (Test) | Items | `pii-tracer` | `jev` | `regex` |
|---|---:|---:|---:|---:|
| Standard placements (`-`) | 26,792 | 99.5% | **99.6%** | 32.1% |
| Inside URLs (`url`) | 512 | **100.0%** | **100.0%** | 76.0% |
| Inside file paths (`path`) | 255 | **100.0%** | **100.0%** | 0.0% |
| Inside code/branch/pod identifiers (`identifier`) | 503 | 91.3% | **98.0%** | 0.0% |
| Real PII inside test-like snippets (`test_data`) | 425 | **99.5%** | 98.4% | 51.3% |
| Written by Gemini | 25,789 | **99.6%** | **99.6%** | 32.4% |
| Written by Claude | 2,698 | 97.7% | **99.2%** | 32.8% |

- **Identifiers:** Names embedded in technical tokens (e.g., `test_petrenko_fixture`, `feature/opetrenko/fix`) are `pii-tracer`'s largest hard-slice weakness (**91.3%**), whereas Jev reaches **98.0%**.
- **Cross-generator drift:** `jev` drops only 0.4 pp between Gemini- and Claude-written tickets (99.6% → 99.2%), whereas `pii-tracer` drops 1.9 pp (99.6% → 97.7%), reflecting slight overfitting of the trained GBDT stack to Gemini's ticket templates.
- **Multilingual stability:** Both systems stay above 99% across all 7 language mixes — `jev`: **99.2%–99.8%** (`uk+en` 99.5%, `uk` 99.7%, `uk+ru/surzhyk` 99.5%, `en+uk` 99.3%, `uk+ru-quote` 99.4%, `en` 99.8%, `ru+en` 99.2%); `pii-tracer`: **99.1%–99.9%**.

### Where Each System Spends Its 1% Loss Budget (Test)

Out of **944,518** non-PII tokens on test:

- **`jev`** redacts **9,331** standalone non-PII tokens (0.99% loss: 3,778 decoy tokens + 5,553 other tokens; plus 0.73% free spill next to PII). Its main decoy false alarms are structurally PII-like look-alikes: `masked_card` (160/164), `broadcast_mac` (149/151), `emulator_imei` (101/101), `phone_mask` (121/265), `hotline` (110/197), and `iban_placeholder` (95/178). Meanwhile it cleanly ignores technical IDs (`commit_sha` 0/134, `request_id` 0/134, `trace_id` 0/134, `example_email` 0/363, `service_account` 0/150).
- **`pii-tracer`** redacts **8,868** standalone non-PII tokens (0.94% loss: 3,767 decoy tokens + 5,101 other tokens; plus 0.31% free spill). Because the GBDT learned the synthetic decoy patterns on dev, it avoids more masked phones (`phone_mask` 6/265) and IBAN placeholders (20/178), but destroys more business/infra IDs (`order_no` 196/431, `invoice` 175/493, `order` 146/615, `request_id` 124/134, `cdn_ip` 86/89).

---

## 4. Jev Design & Cost-Optimization Study (Dev)

To avoid overfitting to the full dev split, Jev prompt/architecture decisions were run on three disjoint stratified 100-ticket subsets of dev (`tune` → `check` → `confirm`, defined in [`sets.json`](src/pipelines/jev/experiments/sets.json), scored offline by [`compare_all.sh`](src/pipelines/jev/experiments/compare_all.sh) into [`results.txt`](src/pipelines/jev/experiments/results.txt)):

| Stage | Variant | What Changed | Set (100 tix) | Macro Recall (≤1% loss) | Δ vs. Base | Cost / 1k Tickets |
|---|---|---|---:|---:|---:|---:|
| 1. Policy | `D2` | Policy v1, ±6-word context window | `tune` | 82.0% `[78.7–85.5]` | — | $1.98 |
| 1. Noise | `D2r` | Exact repeat of `D2` (run-to-run noise floor) | `tune` | 82.0% | −0.0 `[-0.9, +1.5]` | $1.98 |
| 1. Policy | `P2` | Policy v2 (names in identifiers, device IDs, all value parts, label keep-list) | `tune` | **98.8%** `[97.3–100.0]` | **+16.9 `*`** | $1.99 |
| 2. Context | `W3` / `W6L` / `W12` / `WL` | ±3 / −8,+4 / ±12 words / whole line | `tune` | 99.9 / 99.1 / 98.8 / 98.8% | n.s. vs. `P2` | $1.64–$3.45 |
| 2. Wording | `V0S` | Distinct word only (no context), short prompt wording | `tune` | 97.7% `[95.6–99.5]` | −1.2 (n.s.) | $0.58 |
| 3. Fresh set | `V0S` vs. `P2` / `W3` | Held-out check of top three leads | `check` | 97.5% vs. 96.6% / 97.0% | +0.9 (n.s.) | $0.58 |
| 4. Skip list | `V0S + skip` | Never query 59,230 common words (skips 48.9% of chunks) | `check` | 97.5% (vs. `P2+skip` 97.6%) | −0.1 (n.s.) | **$0.35** |
| 5. Confirm | `V0S + skip` | Final check on untouched 100-ticket confirmation set | `confirm` | **99.5%** `[98.8–100.0]` | — | **$0.345** |

### Design Findings

1. **Policy wording dominated everything (+16.9 pp).** Explicitly naming edge categories (names inside identifiers, device/network IDs, every part of multi-token values) and negative examples (field labels like `IBAN`, `token`, `reporter`) drove virtually the entire accuracy jump.
2. **Per-occurrence context windows did not pay off.** Because Jev already receives the full ticket in its shared `state`, repeating a ±6 or ±12 word window inside every question tripled token cost without a statistically significant gain on `check`. Asking once per distinct word (`V0S`) cut cost by **3.4×** ($1.99 → $0.58 / 1k).
3. **Data-independent skip list cut cost another 40%.** [`skip_words.txt`](src/pipelines/jev/skip_words.txt) (59,230 exact case-sensitive Ukrainian, Russian, English, and IT vocabulary forms) was generated strictly from linguistic rules and morphological dictionaries — never looking at the dataset — then filtered against `zxcvbn` password/name lists and an independent adversarial review ([`experiments/skip_words/`](src/pipelines/jev/experiments/skip_words/)). It removes 48–49% of word queries with zero measurable recall drop, bringing final cost to **$0.35–$0.38 / 1k tickets** (**5.7× cheaper** than `P2`).

---

## 5. Per-System Reports & Artifacts

All detailed per-run tables, threshold sweeps, decoy breakdowns, calibration stats, and plots are checked into [`src/benchmark/results/`](src/benchmark/results/):

- **Cross-system tables:** [`comparison.test.md`](src/benchmark/results/comparison.test.md) | [`comparison.dev.md`](src/benchmark/results/comparison.dev.md)
- **`pii-tracer`:** [test report](src/benchmark/results/pii-tracer/test/report.md) ([curve](src/benchmark/results/pii-tracer/test/curve.png), [by type](src/benchmark/results/pii-tracer/test/recall_by_type.png)) | [dev report](src/benchmark/results/pii-tracer/dev/report.md)
- **`jev`:** [test report](src/benchmark/results/jev/test/report.md) ([curve](src/benchmark/results/jev/test/curve.png), [by type](src/benchmark/results/jev/test/recall_by_type.png)) | [dev report](src/benchmark/results/jev/dev/report.md)
- **`jev+regex`:** [test report](src/benchmark/results/jev+regex/test/report.md) ([curve](src/benchmark/results/jev+regex/test/curve.png), [by type](src/benchmark/results/jev+regex/test/recall_by_type.png)) | [dev report](src/benchmark/results/jev+regex/dev/report.md)
- **`regex`:** [test report](src/benchmark/results/regex/test/report.md) ([curve](src/benchmark/results/regex/test/curve.png), [by type](src/benchmark/results/regex/test/recall_by_type.png)) | [dev report](src/benchmark/results/regex/dev/report.md)
- **Jev ablation log:** [`src/pipelines/jev/experiments/results.txt`](src/pipelines/jev/experiments/results.txt)
- **Interactive viewer:** [Live on GitHub Pages](https://blark5.github.io/pii-redact/src/benchmark/performance.html) (source file: [`src/benchmark/performance.html`](src/benchmark/performance.html))

---

## 6. Methodology & Caveats

### Metrics ([`src/benchmark/scoring.py`](src/benchmark/scoring.py))

- **Protected item (strict):** A gold PII span of `n` alphanumeric characters is protected if at most `min(2, ⌊n/4⌋)` alphanumeric characters remain unredacted. Missing a 1–2 character case ending does not count as a leak; exposing a surname does. Predicted entity types do not affect recall.
- **Macro recall (ranking metric):** Unweighted average of item recall across the 11 PII types, giving rare high-impact types (`CREDENTIAL`, `ADDRESS`, `DATE_OF_BIRTH`) the same weight as `PERSON_NAME`.
- **Relaxed macro recall (≥50%):** Same macro average, counting an item as protected once at least 50% of its alphanumeric characters are hidden.
- **Loss (standalone FPR):** Redacted non-PII tokens divided by all non-PII tokens. Non-PII tokens immediately adjacent to redacted PII (same whitespace-delimited chunk or within ≤ 3 tokens inside the same redacted region) count as free spill. Operating budget: **≤ 1.0%** (~5 standalone non-PII tokens per ticket).
- **Safe tickets:** Share of PII-containing tickets with zero leaked items (releasable after redaction).

### Caveats

1. **Synthetic benchmark.** Dev and test tickets come from the same structured generation pipeline, so test scores measure generalisation to unseen tickets from that distribution, not real production traffic.
2. **`pii-tracer`'s strict-recall lead is an upper bound.** Its GBDT scorer includes cue-word and comment-header features written with knowledge of the dataset's PII and decoy taxonomy. Dropping those feature groups reduces dev macro recall from 99.0% to 98.1% (matching zero-shot `jev`), and its recall already drops 1.9 pp on Claude-written tickets vs. Gemini-written ones.
3. **String-to-span alignment.** Systems that emit strings rather than character offsets (such as `v1_rules`, which scans normalized text) map hits back via [`src/lib/align.py`](src/lib/align.py) by redacting all exact and Unicode-folded occurrences. Jev does not need string alignment because it scores words directly at their source spans.
