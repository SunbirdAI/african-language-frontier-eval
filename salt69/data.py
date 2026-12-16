"""Load SALT-69 and expand it into translation items.

An item is one (row, source language, target language) triple. Items are
identified by ``src_lang``, ``tgt_lang`` and ``row`` (the row index in the
pinned dataset revision); prediction files use the same three keys, so the
scorer can join predictions to references it loads itself.
"""

from __future__ import annotations

from dataclasses import dataclass

from salt69.languages import LANGUAGES, PIVOT

DATASET = "Sunbird/salt-69"
CONFIG = "sunflower"
SPLIT = "test"
# Pinned so scores stay comparable if the dataset changes (e.g. when Ikposo
# returns). Pass --revision main to evaluate the latest version instead.
REVISION = "29e0e72ed8617c9c5b09a53c79ec745a04e9836e"


@dataclass(frozen=True)
class Item:
    row: int
    src_lang: str
    tgt_lang: str
    source: str
    reference: str

    @property
    def key(self) -> tuple[str, str, int]:
        return (self.src_lang, self.tgt_lang, self.row)

    @property
    def lang(self) -> str:
        """The African language of the pair."""
        return self.tgt_lang if self.src_lang == PIVOT else self.src_lang

    @property
    def direction(self) -> str:
        return "e2x" if self.src_lang == PIVOT else "x2e"


def load_rows(revision: str = REVISION) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset(DATASET, CONFIG, split=SPLIT, revision=revision)
    return ds.to_list()


def shared_rows(rows: list[dict], languages=None) -> set[int]:
    """Rows translated into every language: the 79 like-for-like rows."""
    languages = list(languages or LANGUAGES)
    return {
        i
        for i, r in enumerate(rows)
        if r[f"{PIVOT}_text"] and all(r[f"{lang}_text"] for lang in languages)
    }


def build_items(
    rows: list[dict],
    languages: list[str] | None = None,
    limit: int | None = None,
) -> list[Item]:
    """Both directions for each language, over rows with both sides present.

    ``limit`` keeps the first N rows per language (for smoke tests only;
    the scorer marks such results incomplete).
    """
    languages = languages or list(LANGUAGES)
    unknown = sorted(set(languages) - set(LANGUAGES))
    if unknown:
        raise ValueError(f"Unknown language code(s): {unknown}")
    items: list[Item] = []
    for lang in languages:
        pairs = [
            (i, r[f"{PIVOT}_text"], r[f"{lang}_text"])
            for i, r in enumerate(rows)
            if r[f"{PIVOT}_text"] and r[f"{lang}_text"]
        ]
        if not pairs:
            raise ValueError(f"{lang}: no rows with a translation")
        for i, eng, xx in pairs[:limit]:
            items.append(Item(i, PIVOT, lang, eng, xx))
            items.append(Item(i, lang, PIVOT, xx, eng))
    return items
