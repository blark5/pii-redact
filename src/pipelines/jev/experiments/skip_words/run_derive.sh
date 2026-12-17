#!/bin/bash
cd "$(dirname "$0")"
exec uv run -q --no-project --with pymorphy3 --with pymorphy3-dicts-uk --with pymorphy3-dicts-ru --with zxcvbn --with wordfreq python derive.py "$@"
