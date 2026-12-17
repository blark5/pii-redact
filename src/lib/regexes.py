"""Load a regex variant from src/regex/<name>/ by name.

    from lib.regexes import load
    detect = load("v1_rules")
    detect(text)    # -> [{"start", "end", "type", "score", "source", "strength"}, ...]  spans of the original text

Each variant is a folder regex/<name>/ whose __init__.py defines detect(text). It is loaded as its own package, so
two variants can be loaded side by side and each may use relative imports (from .rules import scan).
"""

import importlib.util
import sys
from pathlib import Path

REGEX = Path(__file__).resolve().parents[1] / "regex"


def available():
    return sorted(p.name for p in REGEX.iterdir() if (p / "__init__.py").exists())


def load(name):
    folder = REGEX / name
    if not (folder / "__init__.py").exists():
        raise SystemExit(f"no regex variant {name!r} (have: {', '.join(available())})")
    mod_name = f"regex_variant_{name}"
    if mod_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(mod_name, folder / "__init__.py",
                                                      submodule_search_locations=[str(folder)])
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[mod_name].detect
