#!/bin/bash
# Re-scores every saved design variant offline (no API calls) and writes results.txt. About a minute.
#   bash src/pipelines/jev/experiments/compare_all.sh
set -e
cd "$(dirname "$0")"
[ -d scores ] || tar -xzf scores.tar.gz          # the saved variant scores
cd ../../../..
S=src/pipelines/jev/experiments/score.py
{
echo "### 1. Definition: policy v1 (D2) vs policy v2 (P2); D2r = D2 repeated, Jev's run-to-run noise   [tune, 100 tickets]"
uv run -q $S D2 D2r P2 --base D2 --noise D2r
echo; echo "### 2. Context around the word, and shorter wording (QS, V0S), against P2   [tune]"
uv run -q $S P2 V0 V1 W3 W6L W12 WL QS V0S --base P2
echo; echo "### 3. The three leads on a fresh set   [check, 100 tickets]"
uv run -q $S P2 W3 V0S --base P2 --set check
echo; echo "### 4. The chosen variant, V0S, with the skip list   [check]"
uv run -q $S V0S P2 --base P2 --set check --skip
echo; echo "### 5. V0S on the last untouched set   [confirm, 100 tickets]"
uv run -q $S V0S --set confirm --skip
} > src/pipelines/jev/experiments/results.txt 2>&1
echo "-> src/pipelines/jev/experiments/results.txt"
