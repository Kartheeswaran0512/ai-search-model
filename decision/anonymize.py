"""
Local email preprocessing and anonymization. Standard library only.

    raw email (subject, plain text or HTML body, sender, date, message id)
    -> HTML to plain text
    -> "Re:" / "Fwd:" removed from the subject
    -> quoted reply thread removed; for a forward with no real message on
       top, the forwarded email itself is kept (that is the application)
    -> signature removed (from the sign-off line on)
    -> personal data replaced by typed placeholders
    -> leftover personal data scanned for again (must be empty)
    -> record for labelling + a before/after review entry

PRIVACY RULES (by design, and checked by tests)
    - Nothing here touches the network: no HTTP, sockets, cloud NER,
      translation or LLM. Raw email never leaves this machine.
    - The review file contains the RAW text side by side with the result.
      It is for the local human review only: keep it in the private folder
      and delete it after review. Never commit or share it.
    - Sender and message ids are stored only as SALTED hashes (the salt is
      a local secret kept apart from the data), so emails from the same
      sender can be grouped without storing who sent them.
    - Automatic detection misses things, names above all. Every
      anonymized email must be reviewed by a person before use.

Placeholders are single lowercase words starting with "xx" (xxname,
xxphone, ...): the tokenizer keeps them as ONE token, and no word in the
recruitment data starts with "xx". A form like <NAME> would be split by
the tokenizer into the ordinary word "name".

Run (from the project root; input and output paths in a private folder):
    python -m decision.anonymize --input PRIVATE/raw.jsonl --output PRIVATE/anonymized.jsonl \\
        --review PRIVATE/review.md --salt-file PRIVATE/salt.txt
    python -m decision.anonymize --eml-dir PRIVATE/eml/ ...         (.eml files instead of JSONL)

Raw JSONL fields: subject, body (plain text) and/or html, from_name,
from_address, date (ISO or RFC 2822), message_id. All optional except a body.
"""

import argparse
import datetime
import email
import email.policy
import email.utils
import glob
import hashlib
import html
import json
import os
import re
import sys
from html.parser import HTMLParser


# -------------------------
# Placeholders
# -------------------------

PLACEHOLDERS = {
    "name": "xxname",
    "email": "xxemail",
    "phone": "xxphone",
    "url": "xxurl",
    "address": "xxaddress",
    "pin": "xxpin",
    "id": "xxid",
    "file": "xxfile",
    "dob": "xxdob",
    "aadhaar": "xxaadhaar",
    "pan": "xxpan",
    "company": "xxcompany",
    "college": "xxcollege",
    "city": "xxcity",
}

PLACEHOLDER_WORDS = set(PLACEHOLDERS.values())


# Capitalized words that are NOT names (roles, tech, greetings, months ...).
# Lowercase. Used so "I am Java Developer" or "Dear Hiring Manager" keep their words.
NOT_NAMES = {
    "sir", "madam", "mam", "maam", "team", "all", "hr", "hiring", "manager", "managers", "recruiter",
    "recruitment", "candidate", "applicant", "concern", "whom", "it", "may", "hi", "hello", "dear",
    "greetings", "good", "morning", "afternoon", "evening", "respected", "thanks", "thank", "regards",
    "best", "warm", "kind", "sincerely", "yours", "faithfully", "a", "an", "the", "currently", "working",
    "interested", "applying", "looking", "writing", "fresher", "experienced", "senior", "junior", "lead",
    "software", "developer", "engineer", "tester", "designer", "analyst", "executive", "intern", "trainee",
    "qa", "ui", "ux", "full", "stack", "frontend", "backend", "mobile", "web", "android", "ios", "react",
    "native", "java", "python", "javascript", "typescript", "node", "angular", "vue", "flutter", "kotlin",
    "swift", "selenium", "figma", "manual", "automation", "test", "testing", "product", "graphic", "visual",
    "talent", "acquisition", "payroll", "people", "operations", "generalist", "data", "devops", "sdet",
    "b.tech", "b.e", "mca", "bca", "mba", "bsc", "b.sc", "m.tech", "me", "i", "from", "with", "and",
    "january", "february", "march", "april", "june", "july", "august", "september", "october",
    "november", "december", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "pfa", "please", "kindly", "cv", "resume", "portfolio", "linkedin", "github", "naukri", "indeed",
    "very", "really", "also", "glad", "happy", "excited", "pleased", "available", "open", "sure", "ready",
    "eager", "keen", "confident", "passionate", "seeking", "enclosing", "attaching", "sharing", "not",
    "alerts", "alert", "jobs", "careers", "notifications", "support", "info", "noreply", "admin", "mail",
    "myself",
}

# Shared mailboxes: their local part ("careers@...") is not a person's name
GENERIC_MAILBOXES = {
    "careers", "career", "jobs", "job", "hr", "noreply", "no-reply", "donotreply", "info", "admin",
    "recruitment", "hiring", "talent", "support", "notifications", "alerts", "team", "mail", "contact",
}

DEFAULT_CITIES = [
    "chennai", "madurai", "coimbatore", "trichy", "tiruchirappalli", "salem", "erode", "tirunelveli",
    "vellore", "thanjavur", "tiruppur", "hosur", "pondicherry", "puducherry", "bangalore", "bengaluru",
    "hyderabad", "mumbai", "pune", "delhi", "new delhi", "noida", "gurgaon", "gurugram", "kolkata",
    "kochi", "cochin", "trivandrum", "thiruvananthapuram", "mysore", "mysuru", "ahmedabad", "jaipur",
    "lucknow", "chandigarh", "indore", "nagpur", "visakhapatnam", "vijayawada",
]


# -------------------------
# HTML -> text
# -------------------------

class _TextExtractor(HTMLParser):
    BLOCK = {"br", "p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "table", "ul", "ol", "blockquote"}
    SKIP = {"script", "style", "head", "title"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.skipping = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skipping += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skipping = max(0, self.skipping - 1)
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skipping:
            self.parts.append(data)


def looks_like_html(text):
    return bool(re.search(r"<\s*(html|body|div|p|br|span|table|a)\b", text or "", re.IGNORECASE))


def html_to_text(markup):
    """HTML -> plain text: tags removed, scripts/styles dropped, entities decoded, blocks on new lines."""
    parser = _TextExtractor()
    parser.feed(markup or "")
    parser.close()

    return normalize_whitespace(html.unescape("".join(parser.parts)))


def normalize_whitespace(text):
    """Unify newlines, collapse runs of spaces, at most one empty line in a row."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]

    result = []

    for line in lines:
        if line == "" and (not result or result[-1] == ""):
            continue
        result.append(line)

    return "\n".join(result).strip()


# -------------------------
# Subject, quoted threads, signatures
# -------------------------

SUBJECT_PREFIX = re.compile(r"^\s*((re|fw|fwd|aw|wg)\s*(\[\d+\])?\s*:\s*)+", re.IGNORECASE)


def clean_subject(subject):
    """'RE: Fwd: Application' -> ('Application', True)."""
    subject = normalize_whitespace(subject or "").replace("\n", " ")
    cleaned = SUBJECT_PREFIX.sub("", subject).strip()

    return cleaned, cleaned != subject


FORWARD_MARKERS = [
    re.compile(r"^-{2,}\s*forwarded message\s*-{2,}$", re.IGNORECASE),
    re.compile(r"^begin forwarded message:?$", re.IGNORECASE),
]

REPLY_MARKERS = [
    re.compile(r"^-{2,}\s*original message\s*-{2,}$", re.IGNORECASE),
    re.compile(r"^_{5,}$"),
]

HEADER_LINE = re.compile(r"^(from|sent|date|to|cc|subject)\s*:", re.IGNORECASE)


def _is_reply_header(lines, i):
    """'On <date>, <someone> wrote:' on one or two lines, or an Outlook 'From: ... Sent/Date: ...' block."""
    line = lines[i]

    if re.match(r"^on\b", line, re.IGNORECASE):
        if line.rstrip().endswith("wrote:"):
            return True
        if i + 1 < len(lines) and lines[i + 1].rstrip().endswith("wrote:"):
            return True

    if re.match(r"^from\s*:", line, re.IGNORECASE):
        following = lines[i + 1:i + 5]
        return any(re.match(r"^(sent|date)\s*:", l, re.IGNORECASE) for l in following)

    return False


def _unquote(lines):
    return [re.sub(r"^(>\s?)+", "", line) for line in lines]


def split_thread(body, min_own_tokens=8, forward_hint=False):
    """
    Separate the sender's own message from quoted / forwarded content.

    Returns {"text", "quoted_removed", "forwarded", "removed", "headers"}:
      - reply: keep the text above the quote, however short ("Yes, Thursday
        works."); the quote is removed
      - forward ("Forwarded message" marker, or forward_hint=True because the
        subject started with FW:/Fwd:) with fewer than min_own_tokens words
        of its own on top ("FYI"): keep the FORWARDED email instead, because
        that is the application; its header lines are dropped
      - lines starting with ">" are quoted text
    """
    lines = normalize_whitespace(body).split("\n")

    for i, line in enumerate(lines):
        is_marker = any(marker.match(line) for marker in FORWARD_MARKERS)
        is_quote = (any(marker.match(line) for marker in REPLY_MARKERS)
                    or _is_reply_header(lines, i) or line.startswith(">"))

        if not (is_marker or is_quote):
            continue

        is_forward = is_marker or forward_hint

        own = "\n".join(lines[:i]).strip()
        rest = lines[i:] if line.startswith(">") or (HEADER_LINE.match(line) and not is_marker) else lines[i + 1:]

        # Header lines of the quoted/forwarded part ("From: Name <address>") name
        # the original sender: returned so their name can be removed too
        headers = [l for l in _unquote(lines[i:i + 8]) if HEADER_LINE.match(l) or l.rstrip().endswith("wrote:")]

        if is_forward:
            # Skip the forwarded header block (From:/Date:/Subject:/To:) and unquote
            content = _unquote(rest)
            while content and (HEADER_LINE.match(content[0]) or content[0].strip() == ""
                               or content[0].rstrip().endswith("wrote:")):
                content = content[1:]

            forwarded_text = "\n".join(content).strip()

            if len(re.findall(r"\w+", strip_signature(own)["text"])) < min_own_tokens and forwarded_text:
                return {"text": normalize_whitespace(forwarded_text), "quoted_removed": False,
                        "forwarded": True, "removed": own, "headers": headers}

        return {"text": own, "quoted_removed": True, "forwarded": False,
                "removed": "\n".join(lines[i:]).strip(), "headers": headers}

    return {"text": "\n".join(lines).strip(), "quoted_removed": False, "forwarded": False, "removed": "",
            "headers": []}


def sender_names(from_name, from_address):
    """
    Name parts for one sender. Parts from the address ("karthik.raman@") are
    used only if they also appear in the display name (so "anitha.design@"
    never turns the word "design" into a name), or if there is no display
    name. Shared mailboxes (careers@, alerts@) contribute nothing.
    """
    local_part = (from_address or "").split("@")[0].lower()

    if local_part in GENERIC_MAILBOXES:
        return []

    display = [p.lower() for p in re.findall(r"[A-Za-z]{2,}", from_name or "")]
    address = re.findall(r"[a-z]{2,}", re.sub(r"[._\-\d]+", " ", local_part))

    if display:
        return [p for p in display if p not in NOT_NAMES]

    return [p for p in address if p not in NOT_NAMES]


def header_sender_names(headers):
    """Names from 'From: Name <address>' and 'On ..., Name <address> wrote:' lines."""
    names = []

    for line in headers:
        found = re.search(r"^from\s*:\s*(.+)$", line, re.IGNORECASE) or re.search(r",\s*(.+?)\s+wrote:\s*$", line)

        if found:
            name, address = email.utils.parseaddr(found.group(1))
            names += sender_names(name, address)

    return names


SIGN_OFF = re.compile(
    r"^(thanks(\s*(and|&)\s*regards)?|thank you|regards|best regards|warm regards|kind regards|best wishes|"
    r"best|sincerely|yours sincerely|yours faithfully|yours truly|cheers|with regards)\s*[,.!]?\s*(.*)$",
    re.IGNORECASE,
)

MOBILE_FOOTER = re.compile(r"^(sent from my \w+|get outlook for \w+)", re.IGNORECASE)


def strip_signature(text, max_signature_lines=8):
    """
    Remove the signature: from a "--" line, a mobile footer, or a sign-off
    line ("Regards", "Thanks and regards, Priya") near the end, onwards.
    Returns {"text", "signature_removed", "signature"}.
    """
    lines = (text or "").split("\n")

    for i, line in enumerate(lines):
        stripped = line.strip()
        remaining = len(lines) - i

        if stripped == "--" or MOBILE_FOOTER.match(stripped):
            cut = i
        elif SIGN_OFF.match(stripped) and remaining <= max_signature_lines and len(stripped.split()) <= 6:
            cut = i
        else:
            continue

        return {"text": "\n".join(lines[:cut]).strip(), "signature_removed": True,
                "signature": "\n".join(lines[cut:]).strip()}

    return {"text": (text or "").strip(), "signature_removed": False, "signature": ""}


# -------------------------
# Personal data detection
# -------------------------

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
URL = re.compile(
    r"(https?://\S+|www\.\S+|\b(linkedin|github|gitlab|behance|dribbble|medium|bitbucket)\.com\S*"
    r"|\b([a-z0-9-]+\.)+(com|in|io|org|net|dev|me|co|ai|app)/\S*)",
    re.IGNORECASE,
)
FILE_NAME = re.compile(r"\b[\w().-]+\.(pdf|docx?|rtf|odt|pages)\b", re.IGNORECASE)
ID_WITH_LABEL = re.compile(
    r"\b(candidate|application|applicant|reference|ref|req|requisition|job|employee|emp|registration|reg)"
    r"(\s*(id|no|number|code))?\s*[:#.\-]?\s*(?=[A-Za-z]{0,6}[-_/]?\d{3,})([A-Za-z]{0,6}[-_/]?\d{3,}[A-Za-z0-9/-]*)",
    re.IGNORECASE,
)
ID_CODE = re.compile(r"\b[A-Z]{2,6}[-_/]?\d{4,}[A-Z0-9-]*\b")
# Spaced 4-4-4 form only; an unspaced 12-digit number is caught as a phone
AADHAAR = re.compile(r"(?<![\d-])\d{4}[ -]\d{4}[ -]\d{4}(?![\d-])")
PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
DOB = re.compile(r"\b(dob|d\.o\.b\.?|date of birth)\s*[:\-]?\s*\d{1,2}\s*[/.\-]\s*\d{1,2}\s*[/.\-]\s*\d{2,4}",
                 re.IGNORECASE)
PIN_WITH_LABEL = re.compile(r"\b(pin\s*code|pincode|pin|zip)\s*[:\-]?\s*[1-9]\d{2}\s?\d{3}\b", re.IGNORECASE)
PHONE_CANDIDATE = re.compile(r"(?<![\w+])\+?\(?\d[\d\s().-]{8,}\d(?![\w])")
ADDRESS_WORDS = re.compile(
    r"\b(street|st\.|road|rd\.?|nagar|colony|layout|lane|avenue|apartments?|flat\s*no|door\s*no|plot\s*no|"
    r"house\s*no|sector|main road|cross|block|phase|taluk|district)\b",
    re.IGNORECASE,
)
ORG_SUFFIX = re.compile(
    r"\b([A-Z][\w&.'-]*\s+){1,4}(Pvt\.?\s*Ltd\.?|Private\s+Limited|Limited|Ltd\.?|Technologies|Infotech|"
    r"Solutions|Inc\.?|LLC|Corp\.?|Corporation|Consultancy)(?=\W|$)"
)
COLLEGE = re.compile(
    r"\b([A-Z][\w.&'-]*\s+){1,6}(College|University|Institute|Polytechnic|School)"
    r"(\s+of(\s+[A-Z][\w&-]*){1,4})?\b"
)
WORKPLACE = re.compile(r"\b(working|work|employed|currently|interning|intern)\s+(at|with|in)\s+"
                       r"((?:[A-Z][\w&.-]*)(?:\s+[A-Z][\w&.-]*){0,3})")
# The keyword is matched in any case ("Myself", "DEAR"); the name must be capitalized
NAME_INTRO = re.compile(r"\b((?i:i am|i'm|my name is|this is|myself))\s+([A-Z][a-z]+(?:\s+[A-Z]\.?[a-z]*){0,2})")
GREETING_NAME = re.compile(r"^((?i:dear|hi|hello|hey))\s+([A-Z][a-z]+)\b", re.MULTILINE)
REPEATED_PLACEHOLDER = re.compile(r"\b(xx[a-z]+)(\s+\1\b)+")


def _not_name(candidate, keep_words):
    words = [w.strip(".").lower() for w in candidate.split()]
    return any(w in NOT_NAMES or w in keep_words or w in PLACEHOLDER_WORDS for w in words)


def _phone_like(match):
    digits = re.sub(r"\D", "", match)
    return 10 <= len(digits) <= 13


class Redactor:
    """Collects replacements and counts them by type."""

    def __init__(self):
        self.counts = {}

    def sub(self, kind, pattern, text, group=0, keep=None):
        def replace(match):
            value = match.group(group)

            if keep is not None and keep(value):
                return match.group(0)

            self.counts[kind] = self.counts.get(kind, 0) + 1
            whole = match.group(0)
            start = match.start(group) - match.start(0)
            end = match.end(group) - match.start(0)

            return whole[:start] + f" {PLACEHOLDERS[kind]} " + whole[end:]

        return pattern.sub(replace, text)


def anonymize_text(text, known_names=(), known_organizations=(), cities=DEFAULT_CITIES, keep_words=frozenset()):
    """
    Replace personal data with placeholders. Returns (text, {type: count}).

    known_names:          names known for this email (sender display name parts ...)
    known_organizations:  company / college / client names to always remove
    cities:               city names to replace (lowercase)
    keep_words:           extra lowercase words that must never be treated as a name
    """
    r = Redactor()
    keep_words = {w.lower() for w in keep_words}

    # Structured identifiers first, most specific first
    text = r.sub("email", EMAIL, text)
    text = r.sub("url", URL, text)
    text = r.sub("file", FILE_NAME, text)
    text = r.sub("dob", DOB, text)
    text = r.sub("aadhaar", AADHAAR, text)
    text = r.sub("pan", PAN, text)
    text = r.sub("id", ID_WITH_LABEL, text, group=4)
    text = r.sub("id", ID_CODE, text)
    text = r.sub("phone", PHONE_CANDIDATE, text, keep=lambda v: not _phone_like(v))
    text = r.sub("pin", PIN_WITH_LABEL, text)

    # Whole address lines
    lines = []
    for line in text.split("\n"):
        if ADDRESS_WORDS.search(line) and re.search(r"\d", line):
            r.counts["address"] = r.counts.get("address", 0) + 1
            line = PLACEHOLDERS["address"]
        lines.append(line)
    text = "\n".join(lines)

    # Organizations: given list, then legal-suffix names, colleges, "working at X"
    for organization in sorted(known_organizations, key=len, reverse=True):
        if organization.strip():
            text = r.sub("company", re.compile(r"\b" + re.escape(organization) + r"\b", re.IGNORECASE), text)

    text = r.sub("company", ORG_SUFFIX, text)
    text = r.sub("college", COLLEGE, text)
    city_set = {c.lower() for c in cities}
    text = r.sub("company", WORKPLACE, text, group=3,
                 keep=lambda v: _not_name(v, keep_words) or v.lower() in city_set)

    # Names: known names, then "I am X" / "Dear X" patterns
    parts = {p for name in known_names for p in re.findall(r"[A-Za-z]{2,}", name or "")}
    for part in sorted(parts, key=len, reverse=True):
        if part.lower() not in NOT_NAMES and part.lower() not in keep_words:
            text = r.sub("name", re.compile(r"\b" + re.escape(part) + r"\b", re.IGNORECASE), text)

    text = r.sub("name", NAME_INTRO, text, group=2, keep=lambda v: _not_name(v, keep_words))
    text = r.sub("name", GREETING_NAME, text, group=2, keep=lambda v: _not_name(v, keep_words))

    # PIN codes next to a city ("Chennai - 600001"), then cities.
    # A bare 6-digit number is NOT treated as a PIN: it is usually a salary.
    if cities:
        city_pin = re.compile(r"\b(" + "|".join(re.escape(c) for c in cities) + r")\s*[-,]?\s*([1-9]\d{2}\s?\d{3})\b",
                              re.IGNORECASE)
        text = r.sub("pin", city_pin, text, group=2)

    for city in sorted(cities, key=len, reverse=True):
        text = r.sub("city", re.compile(r"\b" + re.escape(city) + r"\b", re.IGNORECASE), text)

    # Tidy: one placeholder for a run of the same kind, single spaces, keep lines
    text = REPEATED_PLACEHOLDER.sub(r"\1", text)
    text = "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n"))

    return text, r.counts


def residual_pii(text):
    """Structured personal data still present after anonymization. Must be empty."""
    findings = []

    for kind, pattern in [("email", EMAIL), ("url", URL), ("file", FILE_NAME), ("dob", DOB),
                          ("aadhaar", AADHAAR), ("pan", PAN), ("id", ID_CODE), ("pin", PIN_WITH_LABEL)]:
        findings += [(kind, m.group(0)) for m in pattern.finditer(text)]

    findings += [("phone", m.group(0).strip()) for m in PHONE_CANDIDATE.finditer(text) if _phone_like(m.group(0))]

    return findings


def possible_names(text, known_words=frozenset()):
    """
    Capitalized words that are not known words, not placeholders and not in
    NOT_NAMES: candidates for the human reviewer to check. Not replaced
    automatically (too many false alarms: tools, skills, sentence starts).
    """
    known_words = {w.lower() for w in known_words}

    return sorted({
        word for word in re.findall(r"\b[A-Z][a-z]{2,}\b", text)
        if word.lower() not in NOT_NAMES and word.lower() not in known_words
    })


# -------------------------
# Whole email
# -------------------------

def salted_hash(value, salt):
    if not value:
        return None

    if not salt or len(salt) < 16:
        raise ValueError("A secret salt of at least 16 characters is required")

    return hashlib.sha256((salt + "\x00" + value.strip().lower()).encode("utf-8")).hexdigest()[:16]


def received_month(date):
    """'2026-03-14T10:00:00' or 'Sat, 14 Mar 2026 10:00:00 +0530' -> '2026-03' (None if unknown)."""
    if not date:
        return None

    try:
        parsed = datetime.datetime.fromisoformat(date.strip())
    except ValueError:
        try:
            parsed = email.utils.parsedate_to_datetime(date)
        except (TypeError, ValueError):
            return None

    return parsed.strftime("%Y-%m")


def preprocess_email(raw, salt, known_organizations=(), cities=DEFAULT_CITIES, keep_words=frozenset(),
                     known_words=frozenset()):
    """
    One raw email (dict) -> (record, review).

    record: the anonymized email, ready for labelling:
        {"id", "subject", "text", "source": "real_anonymized", "sender_group",
         "received_month", "has_quoted_thread", "forwarded", "subject_prefix_removed",
         "signature_removed", "was_html"}
        Labelling adds "label" (and optionally "case", "ambiguous", "also_mentions", ...).

    review: everything a person needs to check it, INCLUDING THE RAW TEXT.
    """
    body = raw.get("body") or ""
    was_html = False

    if raw.get("html") and not body.strip():
        body, was_html = html_to_text(raw["html"]), True
    elif looks_like_html(body):
        body, was_html = html_to_text(body), True

    subject, prefix_removed = clean_subject(raw.get("subject", ""))
    forward_hint = bool(re.match(r"^\s*(fw|fwd|wg)\s*:", raw.get("subject", ""), re.IGNORECASE))
    thread = split_thread(body, forward_hint=forward_hint)
    signature = strip_signature(thread["text"])

    known_names = sender_names(raw.get("from_name"), raw.get("from_address")) + header_sender_names(thread["headers"])

    options = {"known_names": known_names, "known_organizations": known_organizations,
               "cities": cities, "keep_words": keep_words}

    text, counts = anonymize_text(signature["text"], **options)
    subject_text, subject_counts = anonymize_text(subject, **options)

    for kind, count in subject_counts.items():
        counts[kind] = counts.get(kind, 0) + count

    message_hash = salted_hash(raw.get("message_id") or (subject + body), salt)

    record = {"id": f"rw-{message_hash}"}

    if subject_text:
        record["subject"] = subject_text

    record.update({
        "text": text,
        "source": "real_anonymized",
        "sender_group": salted_hash(raw.get("from_address"), salt),
        "received_month": received_month(raw.get("date")),
        "has_quoted_thread": thread["quoted_removed"] or thread["forwarded"],
        "forwarded": thread["forwarded"],
        "subject_prefix_removed": prefix_removed,
        "signature_removed": signature["signature_removed"],
        "was_html": was_html,
    })

    review = {
        "id": record["id"],
        "raw_subject": raw.get("subject", ""),
        "raw_body": body,
        "removed_thread": thread["removed"],
        "removed_signature": signature["signature"],
        "after_subject": subject_text,
        "after_text": text,
        "replacements": counts,
        "residual": residual_pii(subject_text + "\n" + text),
        "possible_names": possible_names(subject_text + "\n" + text, known_words),
        "empty_after": not re.search(r"\w", text) and not re.search(r"\w", subject_text),
    }

    return record, review


def review_markdown(reviews):
    """The local before/after review file. CONTAINS RAW PRIVATE TEXT."""
    flagged = [r for r in reviews if r["residual"] or r["possible_names"] or r["empty_after"]]

    lines = [
        "# Anonymization review (LOCAL ONLY)",
        "",
        "> **This file contains RAW, PRIVATE email text.** Keep it in the private folder, never commit,",
        "> upload or paste it anywhere (including AI assistants), and delete it after the review.",
        "",
        f"- Emails: {len(reviews)}",
        f"- Need attention (leftover personal data, possible names, or empty after cleaning): {len(flagged)}",
        "- Every email still needs a human read-through: automatic detection misses names.",
        "",
    ]

    for r in reviews:
        status = "CHECK" if r in flagged else "ok"
        lines += [
            f"## {r['id']} [{status}]",
            "",
            f"- Replacements: {r['replacements'] or 'none'}",
            f"- Leftover personal data: {r['residual'] or 'none'}",
            f"- Possible names to check: {', '.join(r['possible_names']) or 'none'}",
            "",
            "**BEFORE (raw)**",
            "",
            "```text",
            f"Subject: {r['raw_subject']}",
            r["raw_body"],
            "```",
            "",
            "**AFTER (what the model will see)**",
            "",
            "```text",
            f"Subject: {r['after_subject']}",
            r["after_text"],
            "```",
            "",
        ]

        if r["removed_thread"]:
            lines += ["Removed quoted/forwarded part:", "", "```text", r["removed_thread"], "```", ""]

        if r["removed_signature"]:
            lines += ["Removed signature:", "", "```text", r["removed_signature"], "```", ""]

    return "\n".join(lines) + "\n"


# -------------------------
# Reading raw email
# -------------------------

def read_eml(path):
    """A .eml file -> raw dict (plain text preferred over HTML; attachments ignored)."""
    with open(path, "rb") as file:
        message = email.message_from_binary_file(file, policy=email.policy.default)

    plain = message.get_body(preferencelist=("plain",))
    rich = message.get_body(preferencelist=("html",))
    from_name, from_address = email.utils.parseaddr(message.get("From", ""))

    return {
        "subject": str(message.get("Subject", "")),
        "body": plain.get_content() if plain is not None else "",
        "html": rich.get_content() if rich is not None else "",
        "from_name": from_name,
        "from_address": from_address,
        "date": str(message.get("Date", "")),
        "message_id": str(message.get("Message-ID", "")),
    }


def read_raw_jsonl(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_known_words():
    """Words from the Decision Model vocabulary, used only to reduce 'possible name' false alarms."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "models", "decision", "vocab.json")

    if not os.path.exists(path):
        return frozenset()

    with open(path, encoding="utf-8") as file:
        return frozenset(json.load(file)["tokens"])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local email anonymization (no network).")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="raw JSONL file")
    source.add_argument("--eml-dir", help="folder of .eml files")
    parser.add_argument("--output", required=True, help="anonymized JSONL (for labelling)")
    parser.add_argument("--review", required=True, help="before/after review markdown (contains RAW text)")
    parser.add_argument("--salt-file", required=True, help="local secret salt, kept apart from the data")
    parser.add_argument("--organizations", help="text file, one company/college/client name per line")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    with open(args.salt_file, encoding="utf-8") as file:
        salt = file.read().strip()

    organizations = []
    if args.organizations:
        with open(args.organizations, encoding="utf-8") as file:
            organizations = [line.strip() for line in file if line.strip()]

    raws = (read_raw_jsonl(args.input) if args.input
            else [read_eml(path) for path in sorted(glob.glob(os.path.join(args.eml_dir, "*.eml")))])

    known_words = load_known_words()
    records, reviews = [], []

    for raw in raws:
        record, review = preprocess_email(raw, salt, organizations, known_words=known_words)
        records.append(record)
        reviews.append(review)

    with open(args.output, "w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    with open(args.review, "w", encoding="utf-8", newline="\n") as file:
        file.write(review_markdown(reviews))

    attention = sum(1 for r in reviews if r["residual"] or r["possible_names"] or r["empty_after"])
    print(f"{len(records)} emails anonymized -> {args.output}")
    print(f"Review file (RAW TEXT, keep private, delete after review) -> {args.review}")
    print(f"{attention} need attention; every email still needs a human read-through.")


if __name__ == "__main__":
    main()
