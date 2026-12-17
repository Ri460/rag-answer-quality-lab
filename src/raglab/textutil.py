"""Tokenising and sentence splitting. Deliberately simple regexes."""
import re

STOPWORDS = set("""
a an and are as at be been being both but by can could did do does doing done for from
further had has have having he her here hers him his how i if in into is it its itself
just may me might more most must my no nor not of off on once only or other our out over
own same shall she should so some such than that the their them then there these they
this those through to too under until up upon us very was we were what when where which
while who whom why will with within would you your
""".split())

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-\./]*[a-z0-9]|[a-z0-9]")


def tokenize(text, drop_stopwords=True):
    """Lowercase word tokens. Keeps digits and things like 800-63b or tls1.2."""
    tokens = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        return [t for t in tokens if t not in STOPWORDS]
    return tokens


def normalize(text):
    """Collapse whitespace and unify quotes and dashes, for comparing short strings."""
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2013", "-").replace("\u2014", "-").replace("\u2011", "-")
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")


def split_sentences(text, min_words=4):
    """Split on sentence punctuation. Drops fragments too short to be a claim."""
    text = normalize_spacing(text)
    parts = _SENT_SPLIT_RE.split(text)
    out = []
    for part in parts:
        part = part.strip()
        if len(part.split()) >= min_words:
            out.append(part)
    return out


def normalize_spacing(text):
    return re.sub(r"[ \t\r\f\v]+", " ", text).strip()


def word_count(text):
    return len(text.split())
