# Comparison on dev: 732 tickets, 4 runs

All runs scored by the same scorer on the same tickets. 95% intervals from a stratified bootstrap over tickets (1000 resamples). Recall is comparable only at similar loss: read it with the loss column. Definitions: README.md (Metrics).

## Overview

| run | kind | cutoff | macro recall | relaxed macro (≥50%) | relaxed pAUC (0–1%) | micro recall | loss % | within limit | safe tickets | precision | failed / missing | $ / ticket | s / ticket |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pii-tracer (reference) | curve | 0.0179 | 99.1 [98.6–99.5] | 99.3 [98.8–99.7] | 96.8 [96.0–97.5] | 99.4 | 1.00 [0.90–1.09] | yes (≤ 1%) | 93.0 | 88.4 | 0 / 0 | – | – |
| jev+regex | curve | 0.49 | 98.2 [97.3–98.9] | 99.6 [99.0–99.9] | 89.3 [87.0–91.5] | 99.6 | 0.99 [0.89–1.08] | yes (≤ 1%) | 95.1 | 89.1 | 0 / 0 | 0.00036 | 0.007 |
| jev | curve | 0.48 | 98.1 [97.2–98.8] | 99.5 [98.9–99.9] | 93.2 [91.1–95.1] | 99.5 | 0.97 [0.88–1.06] | yes (≤ 1%) | 94.2 | 89.1 | 0 / 0 | 0.00039 | 0.106 |
| regex | curve | 0.5 | 57.8 [55.9–59.6] | 63.6 [61.4–65.6] | 57.7 [55.4–59.9] | 32.1 | 0.18 [0.14–0.21] | yes (≤ 1%) | 3.1 | 95.3 | 0 / 0 | – | 0.004 |

## Recall by PII type (%)

| type | items | pii-tracer | jev+regex | jev | regex |
|---|---|---|---|---|---|
| PERSON_NAME | 8235 | 99.6 | 100.0 | 100.0 | 13.6 |
| INFRASTRUCTURE | 1417 | 98.3 | 99.7 | 99.7 | 85.9 |
| EMAIL | 387 | 99.7 | 100.0 | 99.5 | 95.1 |
| ORGANISATION_ID | 427 | 98.8 | 96.5 | 96.0 | 41.5 |
| ONLINE_ID | 491 | 99.2 | 100.0 | 100.0 | 25.3 |
| PHONE | 317 | 100.0 | 99.4 | 98.7 | 99.7 |
| FINANCIAL | 257 | 100.0 | 100.0 | 100.0 | 94.2 |
| GOVERNMENT_ID | 257 | 100.0 | 96.5 | 96.5 | 69.6 |
| CREDENTIAL | 213 | 100.0 | 100.0 | 100.0 | 83.1 |
| ADDRESS | 183 | 99.5 | 89.6 | 89.6 | 0.5 |
| DATE_OF_BIRTH | 181 | 95.0 | 98.9 | 98.9 | 27.6 |

## Paired differences: each run minus pii-tracer

Points; * = the 95% interval excludes 0. Items: gold PII items protected only by this run / only by the reference.

| run | macro recall | relaxed macro (≥50%) | micro recall | loss (standalone FPR) | safe tickets | precision | items only this / only reference |
|---|---|---|---|---|---|---|---|
| jev+regex | -0.87 [-1.75, -0.12] * | +0.23 [-0.35, +0.80] | +0.18 [-0.09, +0.46] | -0.01 [-0.13, +0.12] | +2.04 [-0.51, +4.60] | +0.67 [-0.60, +1.88] | 70 / 48 |
| jev | -1.02 [-1.90, -0.26] * | +0.14 [-0.46, +0.71] | +0.12 [-0.16, +0.41] | -0.02 [-0.14, +0.10] | +1.19 [-1.36, +3.75] | +0.73 [-0.55, +1.97] | 70 / 55 |
| regex | -41.28 [-43.23, -39.41] * | -35.74 [-37.86, -33.69] * | -67.25 [-68.44, -66.04] * | -0.82 [-0.92, -0.73] * | -89.95 [-92.16, -87.39] * | +6.84 [+5.59, +8.03] * | 1 / 8317 |

## Macro recall, row minus column (points; * = interval excludes 0)

| | pii-tracer | jev+regex | jev | regex |
|---|---|---|---|---|
| pii-tracer | – | +0.87 * | +1.02 * | +41.28 * |
| jev+regex | -0.87 * | – | +0.15 | +40.41 * |
| jev | -1.02 * | -0.15 | – | +40.26 * |
| regex | -41.28 * | -40.41 * | -40.26 * | – |

## Read before concluding

- Runs marked *one point* have no scores: they can't be moved along the loss axis, so compare them with a curve at the same loss (plot), not only by the table.
- pii-tracer: Regex + PII-Tracer + learned scorer (train.py). Dev: cross-fitted probabilities, each ticket scored by a model that never saw it; evaluate.py picks the cutoff on these same dev tickets, so the dev numbers are slightly optimistic. Test: the final model, trained on all dev tickets.
- pii-tracer: See README.md (Caveats): cue words and header patterns favour this synthetic dataset; take its lead as an upper bound.
- jev+regex: Jev + regex, run "jev+regex" (a control, not the chosen system): the Jev spans of final/ unchanged, plus the regex hard hits (score 1.0); soft hits dropped. Jev spans take the type of a regex hit they overlap, else PERSON_NAME. Same answers and cache as final/, so on tickets it has run this asks nothing. cost_usd as final/'s (regex costs ~4 ms of CPU).
- jev: The chosen Jev system, run "jev" (design variant V0S, no regex): one Noul per distinct word value of the ticket, with no context and a short wording, asked over the ticket and redaction policy v2 (design.py). Words on skip_words.txt (59k forms written from general language knowledge, not from the data, then reviewed adversarially; exact match) are never asked. Every chunk takes its value's P(yes) as its score. No regex: on dev, regex v1 hard hits on top of Jev changed macro recall by -0.04 [-0.55, +0.33] points. Every span is typed PERSON_NAME: Jev was asked "PII or not", not which kind, and the type doesn't enter recall or FPR. cost_usd is what the ticket's request costs: real tokens when asked; for answers reused from the cache, the request's character estimate times V0S's measured real/estimated token ratio.
- regex: Regex alone, for reference: how much each model adds on top of it.

![macro recall against loss](comparison.dev.png)
