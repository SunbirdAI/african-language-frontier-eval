"""Score predictions against SALT-68 references.

Method (same as the Sunflower evaluation, so numbers are comparable):

1. Clean each raw prediction with :func:`salt68.prompt.clean_output`.
2. Normalise prediction and reference with :func:`salt68.normalize.normalize`.
3. Score each sentence on its own: sacrebleu ``CHRF()`` (chrF2, default
   settings) and ``BLEU(effective_order=True)``.
4. Average sentence scores over the 100 rows of each direction.
5. Average directions over languages for the aggregates.

Note that step 3-4 (mean of sentence chrF) is *not* sacrebleu's corpus chrF,
which FLORES-style leaderboards report; the two are not interchangeable.

Scores are on a 0-100 scale. (Sunflower's internal results store chrF / 100.)
"""

from __future__ import annotations

from collections import defaultdict
from statistics import mean

from sacrebleu.metrics import BLEU, CHRF

from salt68.data import Item
from salt68.languages import GROUPS, LANGUAGES
from salt68.normalize import normalize
from salt68.prompt import clean_output

_BLEU = BLEU(effective_order=True)
_CHRF = CHRF()

METRICS = ("chrf", "bleu")


def sentence_scores(prediction: str, reference: str) -> dict[str, float]:
    pred, ref = normalize(prediction), normalize(reference)
    return {
        "chrf": _CHRF.sentence_score(pred, [ref]).score,
        "bleu": _BLEU.sentence_score(pred, [ref]).score,
    }


def score_items(items: list[Item], raw: dict[tuple, str]) -> list[dict]:
    """Per-item records with cleaned prediction and sentence scores."""
    records = []
    for item in items:
        prediction = clean_output(raw[item.key])
        records.append(
            {
                "row": item.row,
                "src_lang": item.src_lang,
                "tgt_lang": item.tgt_lang,
                "lang": item.lang,
                "direction": item.direction,
                "prediction": prediction,
                **sentence_scores(prediction, item.reference),
            }
        )
    return records


def _round(x: float) -> float:
    return round(x, 2)


def _summarise(per_lang: dict[str, dict], langs: list[str], suffix: str = "") -> dict:
    out: dict = {"n_languages": len(langs)}
    if not langs:
        return out
    for metric in METRICS:
        x2e = mean(per_lang[lang][f"{metric}_x2e{suffix}"] for lang in langs)
        e2x = mean(per_lang[lang][f"{metric}_e2x{suffix}"] for lang in langs)
        out[f"{metric}_x2e"] = _round(x2e)
        out[f"{metric}_e2x"] = _round(e2x)
        out[metric] = _round((x2e + e2x) / 2)
    return out


def aggregate(records: list[dict], shared: set[int]) -> dict:
    """Per-language and aggregate scores from :func:`score_items` records."""
    by_cell: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in records:
        by_cell[(r["lang"], r["direction"])].append(r)

    per_lang: dict[str, dict] = {}
    for lang in LANGUAGES:
        cells = {d: by_cell.get((lang, d), []) for d in ("e2x", "x2e")}
        if not cells["e2x"] or not cells["x2e"]:
            continue
        name, family, group = LANGUAGES[lang]
        entry = {"name": name, "family": family, "group": group}
        for d, recs in cells.items():
            entry[f"n_{d}"] = len(recs)
            entry[f"empty_{d}"] = sum(1 for r in recs if not r["prediction"])
            shared_recs = [r for r in recs if r["row"] in shared]
            for metric in METRICS:
                entry[f"{metric}_{d}"] = _round(mean(r[metric] for r in recs))
                if shared_recs:
                    entry[f"{metric}_{d}_shared79"] = mean(
                        r[metric] for r in shared_recs
                    )
        per_lang[lang] = entry

    scored = list(per_lang)
    aggregates = {"all": _summarise(per_lang, scored)}
    for group in GROUPS:
        aggregates[group] = _summarise(
            per_lang, [lang for lang in scored if per_lang[lang]["group"] == group]
        )
    with_shared = [lang for lang in scored if "chrf_x2e_shared79" in per_lang[lang]]
    aggregates["all_shared79"] = _summarise(per_lang, with_shared, "_shared79")

    for entry in per_lang.values():  # shared79 is only kept in the aggregates
        for key in [k for k in entry if k.endswith("_shared79")]:
            del entry[key]
    return {"aggregate": aggregates, "per_language": per_lang}
