"""Regex step. scan(text) -> list of (rule, category, strength, match).

strength: "hard" = sensitive on its own, "soft" = hint for the LLM, "neg" = looks like a placeholder.
"""

import ipaddress
import re
import unicodedata

HARD, SOFT, NEG = "hard", "soft", "neg"


def normalize(text):
    """NFKC, drop invisible/bidi chars, map exotic spaces and dashes to ASCII. Only the regex step sees this."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub("[\xad\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]", "", text)
    text = re.sub("[\xa0\u1680\u2000-\u200a\u202f\u205f\u3000\t\f\v]", " ", text)
    text = re.sub("[\u2010-\u2015\u2212]", "-", text)
    return text.replace("\r\n", "\n").replace("\r", "\n")


# ---- checksums -------------------------------------------------------------------------------------------------------

def luhn(d):
    total = 0
    for i, ch in enumerate(reversed(d)):
        n = int(ch) * (2 if i % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


CARD_PREFIXES = ("4", "34", "37", "35", "36", "38", "50", "51", "52", "53", "54", "55", "56", "57", "58", "62", "65",
                 "67", "6011", "9804")
TEST_CARDS = {"4111111111111111", "4242424242424242", "4012888888881881", "5555555555554444", "5105105105105100",
              "378282246310005", "371449635398431", "6011111111111117", "4000056655665556", "5200828282828210"}


def iban_ok(s):
    s = s.replace(" ", "").upper()
    if not 15 <= len(s) <= 34:
        return False
    try:
        return int("".join(str(int(c, 36)) for c in s[4:] + s[:4])) % 97 == 1
    except ValueError:
        return False


def rnokpp_ok(c):
    s = sum(int(d) * w for d, w in zip(c[:9], (-1, 5, 7, 9, 4, 6, 10, 5, 7)))
    return (s % 11) % 10 == int(c[9])


def edrpou_ok(c):
    d, v = [int(x) for x in c], int(c)
    w = [1, 2, 3, 4, 5, 6, 7] if v < 30_000_000 or v > 60_000_000 else [7, 1, 2, 3, 4, 5, 6]
    s = sum(a * b for a, b in zip(d, w)) % 11
    if s == 10:
        s = sum(a * (b + 2) for a, b in zip(d, w)) % 11 % 10
    return s == d[7]


def placeholder(v):
    v = v.strip().strip("'\"`")
    return len(v) < 4 or bool(PLACEHOLDER.match(v))


PLACEHOLDER = re.compile(r"""^(
    [*x•#.\-_?]+ | <[^>]*> | \{[^}]*\} | \$\{[^}]*\} | \[[^\]]*\] | %[^%]*% | (?-i:\$[A-Z_][A-Z0-9_]*)
  | .*(your|example|placeholder|changeme|change[_-]?me|redacted|dummy|xxx|\*\*\*|\.\.\.).*
  | (my[_-]?(password|pass|pwd|secret|token|key)|secret|password|passwd|pass|pwd|none|null|nil|undefined|foo|bar
       |baz|test|testing|todo|admin|root|string|value|token|key|sample|hidden|masked|protected|removed)
)$""", re.I | re.X)


def ctx(text, m, before=60, after=20):
    return text[max(0, m.start() - before): m.end() + after].lower()


# ---- plain patterns: (rule, category, strength, regex) ----------------------------------------------------------------

UP, LO = "А-ЯІЇЄҐЁ", "а-яіїєґё'’ʼ"
PATRONYMIC = ("(?:ович|овича|овичу|овичем|евич|евича|йович|йовича|івна|івни|івні|івну|івною|ївна|ївни|ївні|ївну|"
              "ічна|ічни|овна|овны|евна|евны)")
SEP = r"[\s\-()]*"

PATTERNS = [
    # secrets
    ("private_key", "CREDENTIAL", HARD, r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED |PGP )?PRIVATE KEY(?: BLOCK)?-----"),
    ("aws_access_key", "CREDENTIAL", HARD, r"\b(?:AKIA|ASIA|ABIA|ACCA)[A-Z0-9]{16}\b"),
    ("aws_secret_key", "CREDENTIAL", HARD, r"(?i)aws.{0,20}secret.{0,20}?[=:]\s*[\"']?[A-Za-z0-9/+]{40}(?![A-Za-z0-9/+])"),
    ("github_token", "CREDENTIAL", HARD, r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})\b"),
    ("gitlab_token", "CREDENTIAL", HARD, r"\bglpat-[A-Za-z0-9_-]{20,}\b"),
    ("slack_token", "CREDENTIAL", HARD, r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b"),
    ("slack_webhook", "CREDENTIAL", HARD, r"https://hooks\.slack\.com/services/T[A-Z0-9]+/B[A-Z0-9]+/[A-Za-z0-9]+"),
    ("google_api_key", "CREDENTIAL", HARD, r"\bAIza[0-9A-Za-z_-]{35}\b"),
    ("stripe_key", "CREDENTIAL", HARD, r"\b(?:sk|rk)_live_[0-9a-zA-Z]{20,}\b"),
    ("sk_token", "CREDENTIAL", HARD, r"\bsk-(?:proj-|ant-[a-z0-9]+-)?[A-Za-z0-9_-]{32,}\b"),
    ("telegram_bot_token", "CREDENTIAL", HARD, r"(?<![\d:])\d{8,10}:[A-Za-z0-9_-]{35}\b"),
    ("jwt", "CREDENTIAL", HARD, r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{10,}"),
    ("azure_account_key", "CREDENTIAL", HARD, r"AccountKey=[A-Za-z0-9+/=]{40,}"),
    # personal
    ("jira_mention", "PERSON_NAME", HARD, r"\[~(?:accountid:)?[^\]\s]+\]"),
    ("author_tag", "PERSON_NAME", HARD, rf"@author[ \t]+[A-Z{UP}][\w'’-]+(?:[ \t]+[A-Z{UP}][\w'’-]+)+"),
    ("ua_name_patronymic", "PERSON_NAME", HARD, rf"\b[{UP}][{LO}]+\s+[{UP}][{LO}]+{PATRONYMIC}\b"),
    ("ua_surname_initials", "PERSON_NAME", HARD, rf"\b[{UP}][{LO}]{{2,}}\s+[{UP}]\.\s?[{UP}]\."),
    ("ua_initials_surname", "PERSON_NAME", HARD, rf"(?<![{UP}{LO}])[{UP}]\.\s?[{UP}]\.\s?[{UP}][{LO}]{{2,}}\b"),
    ("ua_phone_intl", "PHONE", HARD, rf"(?<![\d+])\+380{SEP}\d{{2}}{SEP}\d{{3}}{SEP}\d{{2}}{SEP}\d{{2}}(?!\d)"),
    ("ua_phone_local", "PHONE", SOFT, rf"(?<![\d+])(?:380|\(?0)(?:39|50|63|66|67|68|73|91|92|93|94|95|96|97|98|99)\)?"
                                      rf"{SEP}\d{{3}}[\s-]?\d{{2}}[\s-]?\d{{2}}(?!\d)"),
    ("intl_phone", "PHONE", SOFT, r"(?<![\w+])\+(?!380)\d{1,3}[\s\-()]*\d[\d\s\-()]{7,14}\d(?!\d)"),
    ("date_of_birth", "DATE_OF_BIRTH", HARD, r"(?i)(?:дата народження|д\.\s?н\.|народився|народилася|date of birth|\bdob\b|"
                                             r"born on)\D{0,20}(?:\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{4}-\d{2}-\d{2})"),
    ("ua_address", "ADDRESS", SOFT, rf"(?:вул\.|вулиця|вулиці|просп\.|проспект|бульв\.|бульвар|пров\.|провулок|площа|пл\.)"
                                    rf"\s?[{UP}][^\n,;]{{2,40}},?\s*(?:буд\.|б\.|будинок)?\s*\d+[а-я]?"),
    ("en_address", "ADDRESS", SOFT, r"\b\d{1,5}\s+[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\s+(?:Street|St\.|Avenue|Ave\.|Road|Rd\.|"
                                    r"Boulevard|Blvd\.|Lane|Ln\.|Drive|Dr\.|Court|Ct\.)(?!\w)"),
    ("ssn", "GOVERNMENT_ID", HARD, r"(?i)(?:ssn|social security)\D{0,20}\d{3}-\d{2}-\d{4}\b"),
    # infrastructure
    ("internal_hostname", "INFRASTRUCTURE", SOFT,
     r"(?i)(?<![\w.-])(?!(?:org|com|net|java|javax|sun|jdk|io|edu)\.)[a-z0-9][a-z0-9-]*(?:\.[a-z0-9-]+)*"
     r"\.(?:internal|corp|lan|intra|intranet|local)(?!\w|\.\w)"),
]
PATTERNS = [(n, c, s, re.compile(rx)) for n, c, s, rx in PATTERNS]

# ---- patterns that need extra checks ---------------------------------------------------------------------------------

AUTH_HEADER = re.compile(r"(?i)\bauthorization\s*[:=]\s*[\"']?(?:bearer|basic|token)\s+([A-Za-z0-9._~+/=-]{12,})")
URL_CREDS = re.compile(r"(?i)\b[a-z][a-z0-9+.-]{1,15}://([^\s:/@'\"]+):([^\s@/'\"]+)@[^\s/'\"]+")
ASSIGNMENT = re.compile(
    r"(?i)(?<![A-Za-z0-9])(?:password|passwd|pwd|пароль|secret|client[_-]?secret|api[_-]?key|access[_-]?key|"
    r"secret[_-]?key|auth[_-]?token|access[_-]?token|refresh[_-]?token|token|private[_-]?key)"
    r"[\"']?\s*(?:[:=]|=>|:=)\s*[\"']?([^\s\"',;}{)(\]<>]{4,})")

EMAIL = re.compile(r"(?<![\w.+-])([A-Za-z0-9._%+-]+)@((?:[A-Za-z0-9-]+\.)+([A-Za-z]{2,24}))\b")
ROLE_LOCAL = {"support", "info", "admin", "administrator", "noreply", "no-reply", "donotreply", "dev", "user", "users",
              "commits", "issues", "jira", "notifications", "security", "webmaster", "postmaster", "root", "abuse",
              "sales", "hello", "contact", "team", "help", "helpdesk", "billing", "git", "office", "hr", "careers",
              "jobs", "press", "marketing", "privacy", "legal", "service", "announce", "builds", "ci", "bot", "alerts",
              "monitoring", "ops", "devops"}
FAKE_LOCAL = {"user", "username", "name", "email", "someone", "foo", "bar", "test", "me", "you", "yourname",
              "john.doe", "jane.doe", "firstname.lastname", "first.last", "xxx"}
FILE_EXT = {"png", "jpg", "jpeg", "gif", "svg", "js", "ts", "css", "java", "jar", "py", "xml", "json", "yml", "yaml",
            "html", "txt", "log", "properties", "kt", "go", "rb", "php"}
FAKE_DOMAIN = re.compile(r"(^|\.)(example|test|invalid|localhost)(\.|$)|^(domain|company|email|mail|acme|foo|bar)\.com$")

CARD = re.compile(r"(?<![\w-])(?:\d[ -]?){12,18}\d(?![\w-])")
CARD_GROUPED = re.compile(r"^\d{4}([ -])\d{4}\1\d{4}\1\d{4}(?:\1\d{1,3})?$")
CARD_CTX = re.compile(r"\bcard|картк|карта|карти|visa|mastercard|cvv|cvc|кредитк|\bpan\b|amex|prostir")
IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]){11,30}\b")

DIGITS = {n: re.compile(rf"(?<![\d-])(?<!\d[.,:])\d{{{n}}}(?![\d-]|[.,:]\d)") for n in (8, 9, 10)}
RNOKPP_CTX = re.compile(r"рнокпп|\bіпн\b|\bінн\b|ідентифікаційн|податков|облікової картки|\btax|\bitin\b|\binn\b|rnokpp")
EDRPOU_CTX = re.compile(r"єдрпоу|едрпоу|edrpou|usreou|код компанії|код юридичної|код за")
ID_DOC_CTX = re.compile(r"паспорт|passport|id-картк|id картк|id card|посвідчен|військов|квиток")
UA_DOC_SERIES = re.compile(rf"(?<![{UP}{LO}\w])[{UP}]{{2}}\s?№?\s?\d{{6}}(?!\d)")
UNZR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])-\d{5}(?!\d)")

IPV4 = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?!\d|\.\d)")
VERSION_BEFORE = re.compile(r"(version|ver\.|\bv\.?\s*|release|build|jdk)\W*$")
DOC_NETS = [ipaddress.ip_network(n) for n in ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24")]


def scan(text):
    text = normalize(text)
    out = []
    add = lambda rule, cat, strength, match: out.append((rule, cat, strength, match))

    for rule, cat, strength, rx in PATTERNS:
        for m in rx.finditer(text):
            add(rule, cat, NEG if strength == HARD and "EXAMPLE" in m[0].upper() else strength, m[0])

    for m in AUTH_HEADER.finditer(text):
        add("auth_header", "CREDENTIAL", NEG if placeholder(m[1]) else HARD, m[1])
    for m in URL_CREDS.finditer(text):
        user, pwd = m[1], m[2]
        if pwd.isdigit() and len(pwd) <= 5:
            continue  # host:port
        weak = placeholder(pwd) or user.lower() in {"user", "username", "login", "name", "test"}
        add("url_credentials", "CREDENTIAL", NEG if weak else HARD, m[0])
    for m in ASSIGNMENT.finditer(text):
        add("secret_assignment", "CREDENTIAL", NEG if placeholder(m[1]) else SOFT, m[0])

    url_creds = [m.span() for m in URL_CREDS.finditer(text)]
    for m in EMAIL.finditer(text):
        local, domain, tld = m[1].lower().split("+")[0], m[2].lower(), m[3].lower()
        if tld in FILE_EXT or local in ROLE_LOCAL or domain.startswith(("lists.", "list.")) \
                or any(s <= m.start() < e for s, e in url_creds):
            continue
        fake = local in FAKE_LOCAL or "xxx" in local or FAKE_DOMAIN.search(domain)
        add("email", "EMAIL", NEG if fake else HARD, m[0])

    for m in CARD.finditer(text):
        d = re.sub(r"\D", "", m[0])
        if not (13 <= len(d) <= 19 and (d.startswith(CARD_PREFIXES) or 2221 <= int(d[:4]) <= 2720) and luhn(d)):
            continue
        strength = NEG if d in TEST_CARDS else HARD if CARD_GROUPED.match(m[0]) or CARD_CTX.search(ctx(text, m)) else SOFT
        add("payment_card", "FINANCIAL", strength, m[0])

    for m in IBAN.finditer(text):
        s = m[0].replace(" ", "")
        for n in range(len(s), 14, -1):  # regex may swallow a trailing uppercase word
            if iban_ok(s[:n]):
                add("iban", "FINANCIAL", HARD, s[:n])
                break

    for m in DIGITS[10].finditer(text):
        if rnokpp_ok(m[0]):
            if RNOKPP_CTX.search(ctx(text, m)):
                add("rnokpp", "GOVERNMENT_ID", HARD, m[0])
            elif not 1_000_000_000 <= int(m[0]) <= 2_100_000_000:  # not a unix timestamp
                add("rnokpp", "GOVERNMENT_ID", SOFT, m[0])
    for m in DIGITS[8].finditer(text):
        if edrpou_ok(m[0]) and EDRPOU_CTX.search(ctx(text, m)):
            add("edrpou", "ORGANISATION_ID", HARD, m[0])
    for m in DIGITS[9].finditer(text):
        if ID_DOC_CTX.search(ctx(text, m)):
            add("ua_id_card", "GOVERNMENT_ID", HARD, m[0])
    for m in UA_DOC_SERIES.finditer(text):
        add("ua_document_series", "GOVERNMENT_ID", HARD if ID_DOC_CTX.search(ctx(text, m)) else SOFT, m[0])
    for m in UNZR.finditer(text):
        c = ctx(text, m)
        add("ua_unzr", "GOVERNMENT_ID", HARD if "унзр" in c or "unzr" in c or "запис" in c else SOFT, m[0])

    for m in IPV4.finditer(text):
        if all(int(o) < 10 for o in m[0].split(".")) or VERSION_BEFORE.search(text[max(0, m.start() - 20): m.start()].lower()):
            continue
        try:
            ip = ipaddress.ip_address(m[0])
        except ValueError:
            continue
        if not (ip.is_loopback or ip.is_unspecified or ip.is_multicast or ip.is_reserved or ip.is_link_local
                or any(ip in n for n in DOC_NETS) or m[0].startswith("255.")):
            add("ipv4", "INFRASTRUCTURE", SOFT, m[0])

    return list(dict.fromkeys(out))  # dedupe, keep order
