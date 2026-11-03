"""Text normalisation shared by every step.

Two jobs:
1. passage IDs: hash the whitespace-normalised English text, so the same passage
   gets the same ID in every language and duplicates collapse;
2. tokenisation for BM25 that works for Indian scripts. Regex word patterns such
   as ``\\w+`` split Devanagari, Bengali, Tamil, Telugu and Urdu words at vowel
   signs (combining marks are not ``\\w``), so we only split on whitespace after
   turning punctuation, symbols and control characters into spaces.
"""
from __future__ import annotations

import hashlib
import sys
import unicodedata


def normalize_space(text: str) -> str:
    return " ".join(text.split())


def passage_id(english_text: str) -> str:
    digest = hashlib.sha1(normalize_space(english_text).encode("utf-8")).hexdigest()
    return "p" + digest[:16]


def _build_punct_table() -> dict[int, str]:
    table: dict[int, str] = {}
    for cp in range(sys.maxunicode + 1):
        cat = unicodedata.category(chr(cp))
        # P* punctuation, S* symbols, Z* separators, Cc/Cf controls and format chars
        # become spaces. ZWNJ/ZWJ (U+200C/U+200D) appear inside Indic words, so they
        # are deleted instead of splitting the word.
        if cp in (0x200C, 0x200D):
            table[cp] = ""
        elif cat[0] in ("P", "S", "Z") or cat in ("Cc", "Cf"):
            table[cp] = " "
    return table


_PUNCT_TABLE = _build_punct_table()

# Danda and double danda (U+0964, U+0965) are punctuation (Po) and already covered.


def tokenize(text: str) -> list[str]:
    """Lower-case, strip punctuation, split on whitespace. Script-agnostic."""
    return text.casefold().translate(_PUNCT_TABLE).split()


def clean_english_query(text: str) -> str:
    """MS MARCO queries sometimes start with stray punctuation such as '. what is ...' or ') ...'."""
    text = normalize_space(text)
    i = 0
    while i < len(text) and (text[i].isspace() or unicodedata.category(text[i])[0] == "P"):
        i += 1
    return text[i:].strip()
