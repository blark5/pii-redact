# Comparison on test: 1705 tickets, 4 runs

All runs scored by the same scorer on the same tickets. 95% intervals from a stratified bootstrap over tickets (1000 resamples). Recall is comparable only at similar loss: read it with the loss column. Definitions: README.md (Metrics).

## Overview

| run | kind | cutoff | macro recall | relaxed macro (≥50%) | relaxed pAUC (0–1%) | micro recall | loss % | within limit | safe tickets | precision | failed / missing | $ / ticket | s / ticket |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pii-tracer (reference) | curve | 0.0179 | 98.9 [98.6–99.3] | 99.2 [98.9–99.5] | 97.2 [96.7–97.6] | 99.4 | 0.94 [0.88–1.00] | yes (≤ 1%) | 93.2 | 89.1 | 0 / 0 | – | – |
| jev | curve | 0.48 | 98.0 [97.5–98.5] | 99.8 [99.7–99.9] | 94.4 [93.1–95.5] | 99.5 | 0.99 [0.92–1.06] | yes (≤ 1%) | 93.3 | 89.0 | 0 / 0 | 0.00038 | 0.344 |
| jev+regex | curve | 0.49 | 98.0 [97.5–98.4] | 99.8 [99.7–99.9] | 90.3 [88.7–91.7] | 99.5 | 0.98 [0.91–1.05] | yes (≤ 1%) | 93.2 | 89.2 | 0 / 0 | 0.00036 | 0.007 |
| regex | curve | 0.5 | 57.0 [55.7–58.3] | 62.6 [61.3–64.0] | 57.4 [56.0–59.0] | 32.4 | 0.15 [0.13–0.17] | yes (≤ 1%) | 3.4 | 96.1 | 0 / 0 | – | 0.004 |

## Recall by PII type (%)

| type | items | pii-tracer | jev | jev+regex | regex |
|---|---|---|---|---|---|
| PERSON_NAME | 18830 | 99.7 | 99.9 | 99.9 | 13.3 |
| INFRASTRUCTURE | 3429 | 99.0 | 99.6 | 99.6 | 87.1 |
| EMAIL | 947 | 100.0 | 100.0 | 100.0 | 91.9 |
| ORGANISATION_ID | 935 | 97.2 | 99.7 | 99.8 | 41.5 |
| ONLINE_ID | 1043 | 97.5 | 99.9 | 99.9 | 25.8 |
| PHONE | 749 | 100.0 | 99.7 | 100.0 | 100.0 |
| FINANCIAL | 655 | 99.7 | 100.0 | 100.0 | 95.9 |
| GOVERNMENT_ID | 489 | 99.6 | 96.5 | 96.5 | 67.3 |
| CREDENTIAL | 518 | 100.0 | 99.4 | 99.6 | 75.5 |
| ADDRESS | 496 | 99.8 | 85.1 | 84.3 | 0.4 |
| DATE_OF_BIRTH | 396 | 95.7 | 98.5 | 98.2 | 28.5 |

## Paired differences: each run minus pii-tracer

Points; * = the 95% interval excludes 0. Items: gold PII items protected only by this run / only by the reference.

| run | macro recall | relaxed macro (≥50%) | micro recall | loss (standalone FPR) | safe tickets | precision | items only this / only reference |
|---|---|---|---|---|---|---|---|
| jev | -0.90 [-1.47, -0.36] * | +0.63 [+0.34, +0.96] * | +0.11 [-0.05, +0.28] | +0.05 [-0.03, +0.12] | +0.15 [-1.54, +1.90] | -0.06 [-0.82, +0.72] | 157 / 125 |
| jev+regex | -0.95 [-1.55, -0.40] * | +0.64 [+0.35, +0.96] * | +0.10 [-0.07, +0.27] | +0.04 [-0.03, +0.12] | +0.00 [-1.83, +1.83] | +0.06 [-0.68, +0.80] | 157 / 129 |
| regex | -41.92 [-43.16, -40.58] * | -36.56 [-37.91, -35.15] * | -67.01 [-67.86, -66.13] * | -0.79 [-0.85, -0.74] * | -89.83 [-91.44, -88.22] * | +6.98 [+6.31, +7.70] * | 2 / 19092 |

## Macro recall, row minus column (points; * = interval excludes 0)

| | pii-tracer | jev | jev+regex | regex |
|---|---|---|---|---|
| pii-tracer | – | +0.90 * | +0.95 * | +41.92 * |
| jev | -0.90 * | – | +0.05 | +41.02 * |
| jev+regex | -0.95 * | -0.05 | – | +40.97 * |
| regex | -41.92 * | -41.02 * | -40.97 * | – |

## Read before concluding

- Runs marked *one point* have no scores: they can't be moved along the loss axis, so compare them with a curve at the same loss (plot), not only by the table.
- pii-tracer: Regex + PII-Tracer + learned scorer (train.py). Dev: cross-fitted probabilities, each ticket scored by a model that never saw it; evaluate.py picks the cutoff on these same dev tickets, so the dev numbers are slightly optimistic. Test: the final model, trained on all dev tickets.
- pii-tracer: See README.md (Caveats): cue words and header patterns favour this synthetic dataset; take its lead as an upper bound.
- jev: The chosen Jev system, run "jev" (design variant V0S, no regex): one Noul per distinct word value of the ticket, with no context and a short wording, asked over the ticket and redaction policy v2 (design.py). Words on skip_words.txt (59k forms written from general language knowledge, not from the data, then reviewed adversarially; exact match) are never asked. Every chunk takes its value's P(yes) as its score. No regex: on dev, regex v1 hard hits on top of Jev changed macro recall by -0.04 [-0.55, +0.33] points. Every span is typed PERSON_NAME: Jev was asked "PII or not", not which kind, and the type doesn't enter recall or FPR. cost_usd is what the ticket's request costs: real tokens when asked; for answers reused from the cache, the request's character estimate times V0S's measured real/estimated token ratio.
- jev+regex: Jev + regex, run "jev+regex" (a control, not the chosen system): the Jev spans of final/ unchanged, plus the regex hard hits (score 1.0); soft hits dropped. Jev spans take the type of a regex hit they overlap, else PERSON_NAME. Same answers and cache as final/, so on tickets it has run this asks nothing. cost_usd as final/'s (regex costs ~4 ms of CPU).
- regex: Regex alone, for reference: how much each model adds on top of it.

![macro recall against loss](comparison.test.png)
