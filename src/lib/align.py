"""Turn strings a system returned without offsets (an LLM's list of PII, a regex match on normalised text) into
character spans of the original ticket text.

    from align import occurrences
    occurrences("Mykola Kovalskyi", text)   # -> [(112, 128), (2141, 2157), ...]  every occurrence, code-point offsets

Two searches, and every occurrence either finds:
1. Exact: the string as it is.
2. Folded: the string and the text both folded, i.e. NFKC per character (with its combining marks, so a decomposed й
   is the same as a composed one; fullwidth digits become digits), every dash one dash, every apostrophe one apostrophe
   (Мар'яна = Мар’яна), and whitespace and invisible characters removed. So an IBAN with its spaces removed, a name with
   a non-breaking space or a hyphen turned into a dash is found again, also when another copy occurs verbatim.
   A folded hit that overlaps an exact one is the same occurrence and is not added.
Both searches are plain substring searches: time grows with the length of the text, never exponentially.

whole=True (for strings an LLM returned): drop a hit glued to a letter or digit on its left, or to a digit on its right, so
"12" is not redacted inside "0501234567". Letters after a hit are allowed: a name returned without its case ending
(Петренко in Петренком) is still found. Regex matches don't use it: they come from real positions, and on dev 4 true hits
are glued (a bot token after "bot" in a URL, a masked IBAN before its last digits).

An empty result means the string could not be aligned: count it and report it, do not drop it silently. An empty or
whitespace-only string gives [].
"""

import re
import unicodedata
from functools import lru_cache

GAP = re.compile("[\\s\xad\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]")       # what normalize() maps or drops
DASH = re.compile("[-\u2010-\u2015\u2212]")
APOSTROPHE = re.compile("['\u02bc\u2019\u2018`\u00b4\u2032\u02b9]")


def _fold_char(seg):
    out = []
    for ch in unicodedata.normalize("NFKC", seg):
        if GAP.fullmatch(ch):
            continue
        out.append("-" if DASH.fullmatch(ch) else "'" if APOSTROPHE.fullmatch(ch) else ch)
    return out


@lru_cache(maxsize=64)
def fold(text):
    """(folded text, [(start, end) in text of each folded character])"""
    chars, where, i = [], [], 0
    while i < len(text):
        j = i + 1
        while j < len(text) and unicodedata.combining(text[j]):     # a character and its combining marks fold together
            j += 1
        for ch in _fold_char(text[i:j]):
            chars.append(ch)
            where.append((i, j))
        i = j
    return "".join(chars), where


def _glued(text, a, b):
    left = a > 0 and text[a - 1].isalnum() and text[a].isalnum()
    right = b < len(text) and text[b].isdigit() and text[b - 1].isdigit()
    return left or right


def occurrences(match, text, whole=False):
    if not match.strip():       # an empty string would match everywhere, with zero width
        return []
    found = [m.span() for m in re.finditer(re.escape(match), text)]
    fm, _ = fold(match)
    if fm:
        ft, where = fold(text)
        at = ft.find(fm)
        while at != -1:
            a, b = where[at][0], where[at + len(fm) - 1][1]
            if not any(a < e and s < b for s, e in found):
                found.append((a, b))
            at = ft.find(fm, at + 1)
    return sorted(x for x in found if not (whole and _glued(text, *x)))
