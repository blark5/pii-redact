#!/bin/bash
cd "$(dirname "$0")"
exec uv run -q --no-project --with pymorphy3 --with pymorphy3-dicts-uk --with pymorphy3-dicts-ru --with lemminflect --with names --with gender-guesser python make_skip_general.py "$@"
