"""Derive the two frozen skip lists from the general list (skip_words_general.raw.txt, made by make_skip_general.py
from general knowledge, without looking at the data).

    ./run_derive.sh            # writes skip_words_general*.txt here and ../../skip_words.txt (refuses to overwrite)

1. skip_words_general.txt: the raw list minus every form of the month names and of the address-type words, and minus
   the Capitalised forms of the adjectives street names are made of (Велика, Мала, Нова, Шлях...). Those are
   not PII, but in a date of birth ("7 жовтня 1996") or an address ("вул. Франка, буд. 149, кв. 200") they are half of
   the item's characters, so leaving them visible fails the item even under relaxed (≥50%) matching.
2. skip_words_general_lc.txt: list 1 plus the LOWERCASE forms that make_skip_general.py dropped only because a
   dictionary also knows them as a name, surname, place or organisation (має = Мая, дані = Дана, коли = Коля, лист, кеш,
   логін, key, null, true, page...). Assumption: a person's name written in Ukrainian or Russian text is capitalised,
   so the lowercase form is the common word. Kept out even in lowercase: English given names and the hand-listed names
   (mark, bill, jan, grant: lowercase Latin is what logins look like), name-only forms (мишко, симко, яків), and every
   capitalised form. On dev, 99.2% of Cyrillic name tokens are capitalised; 44% of Latin ones are not.
3. ../../skip_words.txt (strict list): list 2 with the riskier parts cut to what can't plausibly be a name, login or
   password:
   - lowercase Cyrillic: all of it;
   - Capitalised Cyrillic: only words that are, in every Ukrainian and Russian reading, a preposition, conjunction,
     particle, pronoun, interjection, adverb, predicative or verb form (Після, Перевірте, Також): capitalised nouns,
     adjectives and numerals are where surnames, places and companies are;
   - lowercase Latin: minus every word on zxcvbn's lists of the 30k most common passwords, US first names and surnames;
   - Capitalised Latin: only English function words (The, If, After), minus those lists too;
   - ALL CAPS: only 3+ letters (two capitals can be someone's initials).
   - pieces of an apostrophe word that are only there because the ASCII apostrophe splits tokens and are not words
     themselves (ятниця, ютер: П'ятниця is also a surname): removed;
   - Latin words that don't occur in a real English corpus (wordfreq) and aren't on the generator's hand-written tech,
     acronym or abbreviation lists (invented inflections like apter, riales: some are surnames or logins): removed.
   Minus review_removed.txt: entries flagged by an independent adversarial review without project context (2026-12-10).
Every list is exact and case-sensitive; months and address words are removed from lists 2 and 3 as well.
"""

import argparse
import os
import re

import ast

import pymorphy3
from wordfreq import zipf_frequency
from zxcvbn.frequency_lists import FREQUENCY_LISTS

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "skip_words_general.raw.txt")
LOG = os.path.join(HERE, "build_log.txt")
OUT1 = os.path.join(HERE, "skip_words_general.txt")
OUT2 = os.path.join(HERE, "skip_words_general_lc.txt")
OUT3 = os.path.join(HERE, "..", "..", "skip_words.txt")   # the list the final Jev system uses
REVIEW = os.path.join(HERE, "review_removed.txt")
SAFE_POS = {"PREP", "CONJ", "PRCL", "NPRO", "INTJ", "ADVB", "PRED", "VERB", "INFN", "GRND"}
NAME_TAGS = {"Name", "Surn", "Patr", "Geox", "Orgn", "Trad"}
CYR = re.compile(r"[а-яіїєґё]", re.I)
DATE = "2026-12-10"

MONTH_LEMMAS = {
    "uk": "січень лютий березень квітень травень червень липень серпень вересень жовтень листопад грудень".split(),
    "ru": "январь февраль март апрель май июнь июль август сентябрь октябрь ноябрь декабрь".split(),
}
MONTH_EN = ("january february march april may june july august september october november december "
            "jan feb mar apr jun jul aug sep sept oct nov dec").split()
MONTH_EN += [m + "s" for m in MONTH_EN[:12]]
ADDRESS_LEMMAS = {
    "uk": ("вулиця провулок проспект площа бульвар шосе узвіз набережна майдан квартира будинок корпус під'їзд поверх "
           "офіс область район село селище місто").split(),
    "ru": ("улица переулок проспект площадь бульвар шоссе набережная квартира дом корпус подъезд этаж офис область район "
           "село посёлок поселок город").split(),
}
ADDRESS_TOKENS = ("вул пров просп пр-т пр пл бул бульв наб кв буд корп оф обл р-н смт с м г д ул пер пгт "
                  "street str st avenue ave apt apartment suite floor road rd lane blvd building bldg office zip "
                  "postcode").split()
# Capitalised forms of the adjectives and nouns that street and place names are made of (Велика Васильківська, Мала
# Житомирська, Новий Світ, Великий Шлях): the capitalised word is then part of an address
STREET_PART_LEMMAS = {"uk": "великий малий новий старий верхній нижній середній шлях".split(),
                      "ru": "большой малый новый старый верхний нижний средний".split()}
# filters of make_skip_general.py whose lowercase forms list 2 takes back
TAKE_BACK = ("pymorphy_name_tag", "en_surname")
# lowercase forms that are names and hardly anything else: never taken back
NAME_ONLY = set("мишко симко яків".split())


def forms(lemmas, lang):
    m = pymorphy3.MorphAnalyzer(lang=lang)
    out = set()
    for lem in lemmas:
        for p in m.parse(lem):
            if p.normal_form == lem.replace("ё", "е") or p.normal_form == lem:
                out |= {f.word for f in p.lexeme}
    return out | {w.replace("ё", "е") for w in out}      # the generator also writes ё words with е


def variants(words):
    out = set()
    for w in words:
        for v in {w, w.replace("'", "’"), w.replace("'", "ʼ")}:
            out |= {v, v.capitalize(), v.upper()}
    return out


def removed_by(name):
    s = open(LOG, encoding="utf-8").read()
    m = re.search(r"== removed by " + name + r" \((\d+) lower-case shown\) ==\n(.*?)\n\n", s, re.S)
    words = [w.split(":")[0] for w in m.group(2).split()]
    assert len(words) == int(m.group(1)), name
    return set(words)


def all_caps(w):
    letters = [c for c in w if c.isalpha()]
    return len(letters) > 1 and all(c.isupper() for c in letters)


def strict(words):
    uk, ru = pymorphy3.MorphAnalyzer(lang="uk"), pymorphy3.MorphAnalyzer(lang="ru")

    def safe_cap(w):
        ps = [p for m in (uk, ru) for p in m.parse(w.lower()) if p.is_known]
        return bool(ps) and all(p.tag.POS in SAFE_POS and not (NAME_TAGS & p.tag.grammemes) for p in ps)

    tree = ast.parse(open(os.path.join(HERE, "make_skip_general.py"), encoding="utf-8").read())
    en = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
              and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "EN")
    en_function = set(en["function"].split())
    hand = set()
    for n in tree.body:
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in (
                "TECH", "TECH_CASED", "ACRONYMS", "LITERAL"):
            hand |= {x.lower() for x in ast.literal_eval(n.value).split()}
    apos_pieces = set()
    for w in words:
        for ap in ("’", "ʼ"):
            if ap in w:
                apos_pieces |= {x for x in w.split(ap) if x}
    not_words = {x for x in apos_pieces if not any(p.is_known for m in (uk, ru) for p in m.parse(x.lower()))}
    bad = set().union(*(FREQUENCY_LISTS[k] for k in ("passwords", "male_names", "female_names", "surnames")))
    out = set()
    for w in words:
        if all_caps(w):
            keep = len(w) >= 3
        elif CYR.search(w):
            keep = w == w.lower() or safe_cap(w)
        elif w == w.lower():
            keep = w not in bad and (w in hand or zipf_frequency(w, "en") > 0)
        else:
            keep = w.lower() in en_function and w.lower() not in bad
        if CYR.search(w) and (w in not_words or w.lower() in not_words):
            keep = False
        if keep:
            out.add(w)
    review = set()
    if os.path.exists(REVIEW):
        review = {x.split("#")[0].strip() for x in open(REVIEW, encoding="utf-8")} - {""}
    return out - review, len(review & out)


def write(path, words, lines, force):
    if os.path.exists(path) and not force:
        raise SystemExit(f"{path} exists: pass --force to overwrite")
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(f"# {x}\n" for x in lines) + "".join(w + "\n" for w in sorted(words)))
    print(f"{os.path.relpath(path)}: {len(words)} words")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    raw = {w.rstrip("\n") for w in open(RAW, encoding="utf-8") if w.strip() and not w.startswith("#")}
    drop = variants(forms(MONTH_LEMMAS["uk"], "uk") | forms(MONTH_LEMMAS["ru"], "ru") | set(MONTH_EN)
                    | forms(ADDRESS_LEMMAS["uk"], "uk") | forms(ADDRESS_LEMMAS["ru"], "ru") | set(ADDRESS_TOKENS))
    street = {w.capitalize() for w in forms(STREET_PART_LEMMAS["uk"], "uk") | forms(STREET_PART_LEMMAS["ru"], "ru")}
    l1 = raw - drop - street
    back = set().union(*(removed_by(n) for n in TAKE_BACK))
    back = {w for w in back if w == w.lower()} - drop - NAME_ONLY
    l2 = l1 | back
    print(f"raw {len(raw)}; months and address words removed {len(raw - l1)}; lowercase name-homonyms added {len(l2 - l1)}")
    common = ["Exact, case-sensitive match. One word per line. Derived by skip_general/derive.py on " + DATE + " from",
              "skip_general/skip_words_general.raw.txt (written from general language knowledge, not from the data)."]
    write(OUT1, l1, ["General skip list: the raw general list minus month names and address-type words."] + common, a.force)
    write(OUT2, l2, ["General skip list, lowercase variant: skip_words_general.txt plus the lowercase forms dropped only",
                     "for also being a name, surname, place or organisation (має, дані, коли, лист, key, null...)."] + common,
          a.force)
    l3, n_review = strict(l2)
    print(f"strict: {len(l3)} words ({n_review} removed by the review list)")
    write(OUT3, l3, ["General skip list, strict variant: skip_words_general_lc.txt cut to lowercase Cyrillic, capitalised",
                     "Cyrillic function words/adverbs/verbs, Latin words not on common password or name lists, capitalised",
                     "English function words, and 3+ letter acronyms (see derive.py)."] + common, a.force)
    print("added back:", " ".join(sorted(l2 - l1)))


if __name__ == "__main__":
    main()
