"""Jev question design: chunks, values, lines, the redaction policy, and every variant's questions.

All wording lives in this file. Nothing here calls the API or needs the SDK: questions are plain dicts
in the HTTP API's shape ({"type": "noul", "instructions": ..., "criteria": {"true", "false"}}), and common.to_sdk() turns
them into SDK objects.

    cfg = resolve("D2")
    state, units, questions, assign = build(text, cfg)
    # units: the chunks (word variants) or lines / pieces (line variants) that get a score
    # questions: {qid: question}; identical questions are asked once
    # assign[i]: the qid whose answer is units[i]'s score

A variant is (base variant, overrides). After a stage, point the next stage's variants at the winner by changing
their base. The resolved config goes into every score file, so a changed variant can't silently resume an old run.
"""

import hashlib
import json
import re

MODEL = "jev-1.14.0"

# ---- units ----------------------------------------------------------------------------------------------------------

WORD = re.compile(r"[^\s|*{}\[\]()<>\"'«»,;!?]+")       # = common.WORD (run_variant.py checks)
EDGE = ".:"                                              # = common.EDGE: trimmed from both ends of a chunk
ALNUM = re.compile(r"[^\W_]")
LINE = re.compile(r"[^\n]+")
PIECE_CHARS = 300                                        # line pieces (variant LP): at most this long, cut at whitespace
MARK = ("⟦", "⟧")                                        # never occurs in dev text
CHARS_PER_TOKEN = 2.1                                    # calibrated on the smoke run (real/estimated 1.34 at 2.8)
REQUEST_LIMIT = 64_000                                   # the API's limit per request (docs.typesafe.ai/go/models)


def lines(text):
    """Non-empty lines: [(start, end)]."""
    return [m.span() for m in LINE.finditer(text) if m.group().strip()]


def chunks(text, line_spans=None):
    """Every chunk with a letter or digit: [(start, end, line index)]. Markup and quotes split chunks; . and : are trimmed
    from their ends. No shape filter."""
    out = []
    for li, (s, e) in enumerate(line_spans if line_spans is not None else lines(text)):
        for m in WORD.finditer(text, s, e):
            a, b = m.span()
            while a < b and text[a] in EDGE:
                a += 1
            while b > a and text[b - 1] in EDGE:
                b -= 1
            if a < b and ALNUM.search(text, a, b):
                out.append((a, b, li))
    return out


def pieces(text, s, e, limit=PIECE_CHARS):
    """Cut the line text[s:e] into pieces of at most `limit` chars at whitespace (a hard cut when there is none)."""
    out = []
    while e - s > limit:
        cut = text.rfind(" ", s + 1, s + limit + 1)
        cut = cut if cut > s else s + limit
        out.append((s, cut))
        s = cut
        while s < e and text[s].isspace():
            s += 1
    if s < e:
        out.append((s, e))
    return out


# ---- the definition -------------------------------------------------------------------------------------------------
# Change by category only: a clause per failing case fits the policy to the tuning tickets.

POLICY = {   # v1: the policy D2 and D2r ran with. Never edit it; add a version below.
    "en": {
        "redact": [
            "people's names in any case form or transliteration, also inside logins, emails, paths and identifiers",
            "people's logins, usernames and handles", "personal email addresses",
            "phone numbers", "postal addresses", "dates of birth", "passport, ID card and tax numbers",
            "IBANs, card and account numbers",
            "customer, user and account IDs; contract, client and company registration numbers",
            "passwords, API keys, tokens and other secrets",
            "hostnames and IP addresses of the company's own machines"],
        "keep": [
            "order, invoice, transaction, request and trace IDs; commit SHAs, versions, timestamps",
            "hotlines, USSD codes, role mailboxes like support@, company bots, service accounts like jenkins-bot",
            "placeholders, masks, examples and test values: example.org emails, 0XX-XXX-XX-XX, UA00 0000…, "
            "YOUR_PASSWORD, {{ secrets.X }}, test cards, sample names like Іван Іванов",
            "public addresses: public DNS, CDN, loopback and documentation IPs, public websites, datacenters and "
            "regions",
            "worker, namespace, service and product names; Nova Poshta branches; other dates and years",
            "famous people's names in set phrases, and ordinary words that are also names (віра, Любов)"],
    },
    "uk": {   # a translation of "en" for the language test (stage 4): review before running UK
        "redact": [
            "імена людей у будь-якому відмінку чи транслітерації, також усередині логінів, email, шляхів та "
            "ідентифікаторів",
            "логіни, імена користувачів і хендли людей", "особисті адреси електронної пошти",
            "номери телефонів", "поштові адреси", "дати народження", "номери паспортів, ID-карток і податкові номери",
            "IBAN, номери карток і рахунків",
            "ID клієнтів, користувачів і акаунтів; номери договорів, клієнтів і реєстраційні коди компаній",
            "паролі, API-ключі, токени та інші секрети",
            "імена хостів і IP-адреси власних машин компанії"],
        "keep": [
            "ID замовлень, рахунків-фактур, транзакцій, запитів і трейсів; SHA комітів, версії, часові мітки",
            "гарячі лінії, USSD-коди, рольові скриньки на кшталт support@, боти компанії, сервісні акаунти на кшталт "
            "jenkins-bot",
            "заповнювачі, маски, приклади й тестові значення: email на example.org, 0XX-XXX-XX-XX, UA00 0000…, "
            "YOUR_PASSWORD, {{ secrets.X }}, тестові картки, зразкові імена на кшталт Іван Іванов",
            "публічні адреси: публічні DNS, CDN, loopback і документаційні IP, публічні сайти, дата-центри та регіони",
            "назви воркерів, неймспейсів, сервісів і продуктів; відділення Нової Пошти; інші дати й роки",
            "імена відомих людей у сталих виразах і звичайні слова, що збігаються з іменами (віра, Любов)"],
    },
}

# The word itself goes in double quotes, never backticks: backticks name paths in the state, and a chunk such as
# "ticket" would collide with one. Chunks never contain a double quote (WORD excludes it).
TEXT = {
    "en": {
        "word_part": 'Is "{w}" a value, or part of a value, listed under `redaction_policy.redact`?',
        "word_is": 'Is "{w}" a value listed under `redaction_policy.redact`?',
        "value_part": 'Is "{w}", as it is used in `ticket`, a value, or part of a value, listed under '
                      '`redaction_policy.redact`?',
        "marked": " It is the occurrence marked ⟦ ⟧ in the context.",
        "word_criteria": {"true": "The word is, or is part of, a value listed under `redaction_policy.redact`.",
                          "false": "The word is ordinary text, a technical value, or a value listed under "
                                   "`redaction_policy.keep`."},
        "line": "Does this line contain any value listed under `redaction_policy.redact`?",
        "piece": "Does this part of a line contain any value listed under `redaction_policy.redact`?",
        "line_criteria": {"true": "At least one value in the line is, or is part of, something listed under "
                                  "`redaction_policy.redact`.",
                          "false": "Every value in the line is ordinary text, a technical value, or something listed "
                                   "under `redaction_policy.keep`."},
        # D3: no policy in the state; the definition is in every question's criteria
        "inline_word_part": 'Is "{w}" personal or sensitive data, or part of such a value?',
        "inline_word_is": 'Is "{w}" personal or sensitive data?',
        "inline_value_part": 'Is "{w}", as it is used in `ticket`, personal or sensitive data, or part of such a '
                             'value?',
        "inline_line": "Does this line contain any personal or sensitive data?",
        "inline_piece": "Does this part of a line contain any personal or sensitive data?",
        "inline_criteria": {
            "true": "It is a person's name, login, handle or personal email; a phone number, postal address or date "
                    "of birth; a passport, tax, card, IBAN or account number; a customer, user, contract or company "
                    "registration number; a password, key or token; or a hostname or IP address of the company's own "
                    "machines.",
            "false": "It is ordinary text or a technical value: an order, invoice, transaction or trace ID, a version, "
                     "a hotline, a role mailbox, a service or product name, a public address, or a placeholder, "
                     "mask, example or test value."},
    },
    "uk": {   # review before running UK
        "word_part": 'Чи є "{w}" значенням або частиною значення зі списку `redaction_policy.redact`?',
        "word_is": 'Чи є "{w}" значенням зі списку `redaction_policy.redact`?',
        "value_part": 'Чи є "{w}", як воно вжито в `ticket`, значенням або частиною значення зі списку '
                      '`redaction_policy.redact`?',
        "marked": " Мається на увазі входження, позначене ⟦ ⟧ у контексті.",
        "word_criteria": {"true": "Слово є значенням або частиною значення зі списку `redaction_policy.redact`.",
                          "false": "Слово є звичайним текстом, технічним значенням або значенням зі списку "
                                   "`redaction_policy.keep`."},
        "line": "Чи містить цей рядок хоч одне значення зі списку `redaction_policy.redact`?",
        "piece": "Чи містить ця частина рядка хоч одне значення зі списку `redaction_policy.redact`?",
        "line_criteria": {"true": "Принаймні одне значення в рядку є чимось зі списку `redaction_policy.redact` "
                                  "або його частиною.",
                          "false": "Усі значення в рядку є звичайним текстом, технічними значеннями або чимось зі "
                                   "списку `redaction_policy.keep`."},
    },
}

# v2 (2026-12-10), from D2's full error list on tune. Example values are invented, not taken from the data.
#   - names: address forms (Тарасе 0.49), and names inside identifiers (test_tarnavska_fixture 0.04, wojcik-debug 0.5)
#   - device and network IDs were missing: MACs, GAIDs, customers' IPs and ICCID hashes scored 0.14-0.65, and v1's
#     "public addresses" keep entry may have pushed customers' public IPs towards keep
#   - every part of a value: the day and month of dates of birth, the digit groups of phone numbers scored low
#   - keep: labels (iban x34, токен x20, reporter x20 ... among 415 false alarms), roles, masked cards, AWS example
#     keys, variable references
POLICY_V2 = json.loads(json.dumps(POLICY))
_EN, _UK = POLICY_V2["en"], POLICY_V2["uk"]
assert _EN["redact"][0].startswith("people's names") and _EN["keep"][3].startswith("public addresses")
_EN["redact"][0] = (
    "people's names in any case form or transliteration, including address forms (Петре, Олено), also when part of a "
    "longer login, email, path or identifier, such as a branch, pod, table, fixture or flag name (ivanenko-debug, "
    "test_petrenko_fixture, feature/opetrenko/fix)")
_EN["redact"] += [
    "people's IP addresses (home, office, mobile, also public ones), MAC addresses, device and advertising IDs, IMEI, "
    "SIM and ICCID numbers, and hashes of them",
    "every part of such a value: each group of digits in a phone number, the day, month and year of a date of birth, "
    "each part of an address"]
_EN["keep"][2] += (", masked cards like 5375 **** **** 0000, AWS example keys, variable and secret references like "
                   "$API_TOKEN or ${DB_PASSWORD}")
_EN["keep"][3] = "public DNS, CDN, loopback and documentation IPs, public websites, datacenters and regions"
_EN["keep"] += [
    "words, field names, column headers and labels that only name a kind of data, not the value itself: IBAN, token, "
    "key, password, login, email, phone, address, date, ЄДРПОУ, УНЗР, user_id, reporter, assignee, author",
    "job titles and roles (security-engineer, QA lead)"]
_UK["redact"][0] = (
    "імена людей у будь-якому відмінку чи транслітерації, зокрема у кличній формі (Петре, Олено), також як частина "
    "довшого логіна, email, шляху чи ідентифікатора, наприклад назви гілки, пода, таблиці, фікстури чи прапорця "
    "(ivanenko-debug, test_petrenko_fixture, feature/opetrenko/fix)")
_UK["redact"] += [
    "IP-адреси людей (домашні, робочі, мобільні, також публічні), MAC-адреси, ідентифікатори пристроїв і рекламні ID, "
    "IMEI, номери SIM та ICCID, а також їхні хеші",
    "кожну частину такого значення: кожну групу цифр номера телефону, день, місяць і рік дати народження, кожну "
    "частину адреси"]
_UK["keep"][2] += (", масковані картки на кшталт 5375 **** **** 0000, приклади ключів AWS, посилання на змінні й "
                   "секрети на кшталт $API_TOKEN чи ${DB_PASSWORD}")
_UK["keep"][3] = "публічні DNS, CDN, loopback і документаційні IP, публічні сайти, дата-центри та регіони"
_UK["keep"] += [
    "слова, назви полів, заголовки колонок і мітки, що лише називають вид даних, а не саме значення: IBAN, токен, "
    "ключ, пароль, логін, email, телефон, адреса, дата, ЄДРПОУ, УНЗР, user_id, репортер, виконавець, автор",
    "посади й ролі (security-engineer, QA lead)"]
POLICIES = {"v1": POLICY, "v2": POLICY_V2}


# QS (2026-12-10): the same word questions, shorter, for cost. Every question repeats its wording, so ~33 of a
# ~212-character question go. Same meaning as "word_part": "(part of)" is kept. The state field is renamed to `policy`
# so the path in each question is shorter. English, policy definition, word questions only.
TEXT_SHORT = {
    "word_part": 'Is "{w}" (part of) a `policy.redact` value?',
    "value_part": 'Is "{w}", as used in `ticket`, (part of) a `policy.redact` value?',
    "marked": " Meaning the ⟦ ⟧ occurrence.",
}


def _text(cfg):
    return {**TEXT[cfg["language"]], **TEXT_SHORT} if cfg.get("wording") == "short" else TEXT[cfg["language"]]


# ---- variants -------------------------------------------------------------------------------------------------------

DEFAULTS = {
    "kind": "word",           # word: a score per chunk; line: a score per line (or piece)
    "definition": "policy",   # policy: redaction_policy in the state; inline: the definition in each question's criteria
    "window": [6, 6],         # [left, right] chunks, inside the line; "line"; "value" (no window, one question per
                              # value); "value+first" (one question per value, with its first occurrence's ±6 window)
    "target": "marker",       # marker: ⟦ ⟧ only when the word occurs again in its window; fields: before / word / after
    "phrasing": "part",       # part: "a value, or part of a value"; is: "a value" (word questions only)
    "criteria": False,        # short true/false criteria (policy definition only; inline always has criteria)
    "language": "en",
    "pieces": False,          # line variants: cut lines into pieces of at most PIECE_CHARS
    "salt": "",               # a repeat of a variant: a new salt gives fresh answers instead of cached ones
    "policy": "v2",           # which POLICIES entry goes into the state (v2 won on tune: +16.9 macro)
    # "wording": "short"      # QS only: TEXT_SHORT and a `policy` state field. Not a default key, so that the configs
    #                           (and config_sha) of the runs made before it existed stay the same; absent = "full".
}

VARIANTS = {
    # stage 1: definition
    "D2": (None, {"policy": "v1"}),
    # "D3": ("D2", {"definition": "inline"}),   dropped for now (2026-12-10): ~3.3x D2's cost, and a win would not be
    #                                          shipped at that cost. The inline wording below is kept to bring it back.
    "D2r": ("D2", {"salt": "repeat-1"}),
    # policy edit (2026-12-10): D2 with policy v2. It won (+16.9 macro on tune), so v2 is the default and the later
    # stages build on P2. D2 and D2r name "v1" explicitly, so they keep their configs.
    "P2": ("D2", {"policy": "v2"}),
    # stage 2: context. Base: P2 (stage 1 + policy v2).
    "V0": ("P2", {"window": "value"}),
    "V1": ("P2", {"window": "value+first"}),
    "W3": ("P2", {"window": [3, 3]}),
    "W6L": ("P2", {"window": [8, 4]}),
    "W12": ("P2", {"window": [12, 12]}),
    "WL": ("P2", {"window": "line"}),
    "QS": ("P2", {"wording": "short"}),    # shorter question wording (cost); added 2026-12-10
    # after stage 2 (2026-12-10): the cascade V0 -> W3 (cascade.py) beat every single variant on cost. V0's questions
    # have no context, so its wording is most of its cost: V0S is V0 with the short wording.
    "V0S": ("V0", {"wording": "short"}),
    # stage 3: how the target is shown. Base: W3 (stage 2: the best window, and the cascade's second round).
    "F": ("W3", {"target": "fields"}),
    # stage 4: phrasing. Base: W3 (until stage 3 says otherwise).
    "IS": ("W3", {"phrasing": "is"}),
    "CR": ("W3", {"criteria": True}),
    "UK": ("W3", {"language": "uk"}),
    # stage 6: line questions. Base: P2 (they take its definition, policy and language).
    "L": ("P2", {"kind": "line"}),
    "LP": ("L", {"pieces": True}),
    "LC": ("L", {"criteria": True}),
}


def resolve(name):
    if name not in VARIANTS:
        raise SystemExit(f"unknown variant {name!r} (have: {', '.join(VARIANTS)})")
    base, over = VARIANTS[name]
    cfg = dict(DEFAULTS) if base is None else {k: v for k, v in resolve(base).items() if k != "name"}
    cfg.update(over)
    if cfg["window"] in ("value", "value+first") and cfg["phrasing"] != "part":
        raise SystemExit(f"{name}: value questions have only the 'part' phrasing (value_is was dropped)")
    if cfg.get("wording", "full") == "short" and (cfg["kind"], cfg["definition"], cfg["language"], cfg["phrasing"],
                                                  cfg["criteria"]) != ("word", "policy", "en", "part", False):
        raise SystemExit(f"{name}: the short wording exists for English word questions with the policy, 'part' "
                         f"phrasing and no criteria only")
    if cfg["definition"] == "inline" and cfg["language"] != "en":
        raise SystemExit(f"{name}: the inline definition exists in English only")
    return {"name": name, **cfg}


def config_sha(cfg):
    """What makes a variant's questions: its config (without its name), the policy and the wording."""
    body = {k: v for k, v in cfg.items() if k != "name"}
    parts = [body, POLICIES[cfg["policy"]], TEXT] + ([TEXT_SHORT] if cfg.get("wording") == "short" else [])
    return hashlib.sha256(canon(parts).encode()).hexdigest()[:12]


def design_sha():
    """A hash of this file's code: the chunker, windows, marker and pieces, which config_sha doesn't see. The VARIANTS
    table is left out: pointing a variant at a stage's winner changes its config, which config_sha already checks."""
    from pathlib import Path
    src = Path(__file__).read_text(encoding="utf-8")
    src = re.sub(r"^VARIANTS = \{.*?^\}\n", "", src, flags=re.S | re.M)
    src = re.sub(r"^(CHARS_PER_TOKEN|REQUEST_LIMIT) = .*\n", "", src, flags=re.M)   # estimates only, not questions
    return hashlib.sha256(src.encode()).hexdigest()[:12]


def canon(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def est_tokens(x):
    return len(x if isinstance(x, str) else canon(x)) / CHARS_PER_TOKEN


# ---- building one ticket's questions --------------------------------------------------------------------------------

def state_of(text, cfg):
    if cfg["definition"] == "policy":
        key = "policy" if cfg.get("wording") == "short" else "redaction_policy"
        return {"ticket": text, key: POLICIES[cfg["policy"]][cfg["language"]]}
    return {"ticket": text}


def _criteria(cfg, which):
    if cfg["definition"] == "inline":
        return TEXT["en"]["inline_criteria"]
    if cfg["criteria"]:
        return TEXT[cfg["language"]][which]
    return None


def _noul(instructions, criteria):
    q = {"type": "noul", "instructions": instructions}
    if criteria:
        q["criteria"] = criteria
    return q


def _window(text, line_chunks, i, left, right):
    """(start, end) of the window of chunk i of a line: up to `left` chunks before it and `right` after, in the line."""
    lo, hi = max(0, i - left), min(len(line_chunks) - 1, i + right)
    return line_chunks[lo][0], line_chunks[hi][1]


def _context(text, a, b, ws, we):
    """The window text, with the chunk marked only if its text occurs more than once in the window. -> (context, marked)"""
    ctx, w = text[ws:we], text[a:b]
    if ctx.lower().count(w.lower()) > 1:
        return ctx[:a - ws] + MARK[0] + w + MARK[1] + ctx[b - ws:], True
    return ctx, False


def _word_question(text, a, b, ws, we, cfg):
    T = _text(cfg)
    key = ("inline_" if cfg["definition"] == "inline" else "") + "word_" + cfg["phrasing"]
    q = (TEXT["en"] if cfg["definition"] == "inline" else T)[key].format(w=text[a:b])
    if cfg["target"] == "fields":
        ins = {"question": q, "text_before_word": text[ws:a], "word": text[a:b], "text_after_word": text[b:we]}
    else:
        ctx, marked = _context(text, a, b, ws, we)
        ins = {"question": q + (T["marked"] if marked else ""), "context": ctx}
    return _noul(ins, _criteria(cfg, "word_criteria"))


def _value_question(text, a, b, ws, we, cfg, with_window):
    T = _text(cfg)
    key = ("inline_" if cfg["definition"] == "inline" else "") + "value_part"     # value questions: "part" only
    q = (TEXT["en"] if cfg["definition"] == "inline" else T)[key].format(w=text[a:b])
    if not with_window:
        return _noul(q, _criteria(cfg, "word_criteria"))
    ctx, marked = _context(text, a, b, ws, we)
    return _noul({"question": q + (T["marked"] if marked else ""), "example_context": ctx},
                 _criteria(cfg, "word_criteria"))


def build(text, cfg):
    """-> (state, units, questions, assign). Word units: {"start", "end", "text", "line"}; line units: {"start", "end",
    "n_chunks"}. questions: {qid: question dict}, identical questions once. assign[i]: units[i]'s qid."""
    state = state_of(text, cfg)
    ls = lines(text)
    cs = chunks(text, ls)
    qids, questions, assign = {}, {}, []

    def ask(q):
        k = canon(q)
        if k not in qids:
            qids[k] = f"q{len(qids)}"
            questions[qids[k]] = q
        return qids[k]

    if cfg["kind"] == "line":
        units = []
        T = TEXT[cfg["language"]]
        inline = cfg["definition"] == "inline"
        for s, e in ls:
            for ps, pe in (pieces(text, s, e) if cfg["pieces"] else [(s, e)]):
                n = sum(1 for a, _, _ in cs if ps <= a < pe)
                if not n:           # no letter or digit ("---", "{noformat}"): nothing to redact, nothing to ask
                    continue
                whole = (ps, pe) == (s, e)
                if whole:
                    ins = {"question": (TEXT["en"]["inline_line"] if inline else T["line"]),
                           "line": text[ps:pe].strip()}
                else:
                    ins = {"question": (TEXT["en"]["inline_piece"] if inline else T["piece"]),
                           "line_part": text[ps:pe].strip()}
                units.append({"start": ps, "end": pe, "n_chunks": n})
                assign.append(ask(_noul(ins, _criteria(cfg, "line_criteria"))))
        return state, units, questions, assign

    by_line = {}
    for a, b, li in cs:
        by_line.setdefault(li, []).append((a, b))
    units = [{"start": a, "end": b, "text": text[a:b], "line": li} for a, b, li in cs]
    win = cfg["window"]
    if win in ("value", "value+first"):
        first = {}
        for a, b, li in cs:
            if text[a:b] not in first:
                lc = by_line[li]
                ws, we = _window(text, lc, lc.index((a, b)), 6, 6)
                first[text[a:b]] = _value_question(text, a, b, ws, we, cfg, win == "value+first")
        assign = [ask(first[u["text"]]) for u in units]
        return state, units, questions, assign
    for a, b, li in cs:
        lc = by_line[li]
        i = lc.index((a, b))
        left, right = (10**6, 10**6) if win == "line" else win
        ws, we = _window(text, lc, i, left, right)
        assign.append(ask(_word_question(text, a, b, ws, we, cfg)))
    return state, units, questions, assign
