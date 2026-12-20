"""Text helpers for the RAG metrics: sentence splitting, content tokens, quote matching.

These are deliberately simple and deterministic. They back the offline
claim extractor and verifier (`SentenceClaimExtractor`,
`LexicalClaimVerifier`) and the check that a judge's evidence quote really
appears in the context.
"""

from __future__ import annotations

import re
import string

# Abbreviations that end in a period but don't end a sentence. Lowercased, without the final period.
_ABBREVIATIONS = frozenset({
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "approx", "inc", "ltd",
    "co", "corp", "u.s", "u.k", "a.m", "p.m", "jan", "feb", "mar", "apr", "jun", "jul", "aug",
    "sep", "sept", "oct", "nov", "dec",
})

# Abbreviations only when a number follows: "No. 5", "Fig. 2". Otherwise "No." ends a sentence.
_NUMBER_ABBREVIATIONS = frozenset({"no", "nos", "fig", "vol", "p", "pp"})

# A sentence end: . ! or ? (optionally followed by a closing quote/bracket), then whitespace.
_BOUNDARY = re.compile(r"[.!?][\"')\]]*\s+")
_BULLET = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+")

# Short function words that carry no factual content. Kept small on purpose:
# negations ("not", "no", "never") are NOT here, because dropping them would
# make "X is not Y" look supported by "X is Y".
STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "of", "in", "on", "at", "to", "for", "from", "by", "with", "as",
    "is", "are", "was", "were", "be", "been", "being", "it", "its", "this", "that", "these", "those",
    "which", "who", "whom", "whose", "has", "have", "had", "do", "does", "did", "also", "into", "than",
    "then", "there", "their", "they", "he", "she", "his", "her", "them", "we", "our", "you", "your", "i",
    "about", "over", "after", "before", "during", "while", "so", "such", "can", "could", "would", "will",
    "may", "might", "should", "s",
})

_NUMBER = re.compile(r"^\d[\d,]*(?:\.\d+)?$")
_TOKEN = re.compile(r"[a-z0-9]+(?:[.,]\d+)*", re.UNICODE)


def split_sentences(text: str) -> list[str]:
    """Split text into sentences and list items.

    Handles the common traps: abbreviations ("Dr. Smith", "e.g. this"),
    decimals ("3.5"), initials ("J. R. R. Tolkien") and bullet or numbered
    lists, where each line is its own item. It is not a full sentence
    tokenizer, and doesn't need to be: its output only has to be close
    enough to "one claim per sentence" for the offline extractor.
    """
    out: list[str] = []
    for line in text.splitlines():
        line = _BULLET.sub("", line).strip()
        if not line:
            continue
        start = 0
        for m in _BOUNDARY.finditer(line):
            end = m.end()
            candidate = line[start:end].strip()
            last_word = candidate.rstrip("\"')]").rstrip(".!?").split()[-1:] or [""]
            word = last_word[0].lower()
            if m.group(0)[0] == ".":
                next_char = line[end:end + 1]
                if word in _NUMBER_ABBREVIATIONS:
                    if next_char.isdigit():
                        continue  # "No. 5"
                elif word in _ABBREVIATIONS or (len(word) == 1 and word.isalpha()):
                    continue  # "Dr." or an initial like "J."
            if candidate:
                out.append(candidate)
            start = end
        tail = line[start:].strip()
        if tail:
            out.append(tail)
    return out


def tokens(text: str) -> list[str]:
    """Lowercased word and number tokens. Numbers keep their separators: "1,200" and "3.5" stay whole."""
    return _TOKEN.findall(text.lower())


def content_tokens(text: str) -> list[str]:
    """Tokens minus stopwords, in order, duplicates kept."""
    return [t for t in tokens(text) if t not in STOPWORDS]


def numbers(text: str) -> set[str]:
    """Numeric tokens with thousands separators removed, so "1,200" matches "1200"."""
    return {t.replace(",", "") for t in tokens(text) if _NUMBER.match(t)}


_QUOTE_STRIP = str.maketrans({"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'"})
_ELLIPSIS = re.compile(r"\s*(?:\.\.\.|\u2026)\s*")


def _squash(text: str) -> str:
    text = text.translate(_QUOTE_STRIP).lower()
    text = "".join(ch if ch not in string.punctuation or ch in "'%$" else " " for ch in text)
    return " ".join(text.split())


def quote_in_context(quote: str, context: str) -> bool:
    """Does `quote` appear in `context`, ignoring case, punctuation and whitespace?

    An ellipsis splits the quote into fragments that must each appear, in
    order. Judges often shorten quotes that way, and "first part ... last
    part" is still checkable. An empty quote is never found.
    """
    haystack = f" {_squash(context)} "  # padded so fragments only match whole words
    fragments = [_squash(f) for f in _ELLIPSIS.split(quote.strip().strip('"'))]
    fragments = [f for f in fragments if f]
    if not fragments:
        return False
    pos = 0
    for frag in fragments:
        idx = haystack.find(f" {frag} ", pos)
        if idx < 0:
            return False
        pos = idx + len(frag) + 1  # keep the trailing space so the next fragment can start there
    return True
