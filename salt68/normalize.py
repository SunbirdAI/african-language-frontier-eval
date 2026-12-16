"""Text normaliser applied to predictions and references before scoring.

A copy of Whisper's ``BasicTextNormalizer`` (default settings) from
``transformers.models.whisper.english_normalizer``, vendored so scoring does not
need ``transformers``. It matches the Sunflower evaluation, so scores are
comparable with Sunbird's published numbers. ``tests/test_normalize.py`` checks
it against the original when ``transformers`` is installed.

What it does: lowercase; delete text inside ``<...>``, ``[...]`` and ``(...)``;
NFKC-normalise; replace every mark (M*), symbol (S*) and punctuation (P*)
character with a space; collapse whitespace.

Known quirk, kept for comparability: a combining mark with no precomposed
form after NFKC (e.g. a tone mark on ``ɛ`` or ``ɔ``) becomes a space, which
splits the word. Precomposed accented letters (``é``, ``ọ``) are kept intact.
"""

from __future__ import annotations

import re
import unicodedata

_BRACKETS = re.compile(r"[<\[][^>\]]*[>\]]")
_PARENS = re.compile(r"\(([^)]+?)\)")
_SPACES = re.compile(r"\s+")


def _remove_symbols(s: str) -> str:
    return "".join(
        " " if unicodedata.category(c)[0] in "MSP" else c
        for c in unicodedata.normalize("NFKC", s)
    )


def normalize(s: str) -> str:
    s = s.lower()
    s = _BRACKETS.sub("", s)
    s = _PARENS.sub("", s)
    s = _remove_symbols(s).lower()
    return _SPACES.sub(" ", s)
