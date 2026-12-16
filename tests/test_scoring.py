"""Scoring matches the Sunflower evaluation.

golden.json holds (raw prediction, reference, chrF, BLEU) computed with
Sunflower's ``eval_translation`` (clean_output + compute_sentence_metrics).
"""
import json
from pathlib import Path

import pytest

from salt69.data import build_items, shared_rows
from salt69.normalize import normalize
from salt69.prompt import clean_output
from salt69.scoring import aggregate, score_items, sentence_scores

GOLDEN = json.loads((Path(__file__).parent / "golden.json").read_text())


@pytest.mark.parametrize("pred,ref,chrf,bleu", GOLDEN)
def test_golden_sentence_scores(pred, ref, chrf, bleu):
    s = sentence_scores(clean_output(pred), ref)
    assert s["chrf"] == pytest.approx(chrf, abs=1e-4)
    assert s["bleu"] == pytest.approx(bleu, abs=1e-4)


def test_normalizer_matches_whisper():
    whisper = pytest.importorskip("transformers.models.whisper.english_normalizer")
    ref = whisper.BasicTextNormalizer()
    for text in ["Ɔ̀kɔ́ (note) [x] <b>Hi</b>!", "ẹ̀ṣọ́", "  A b\tc  ",
                 "Ŋ ɖ ƒ ʋ", "ሰላም።", "Doctor: Good morning—how are you?", ""]:
        assert normalize(text) == ref(text)


@pytest.mark.parametrize("raw,clean", [
    ("<think>long trace</think>\n\nOli otya?", "Oli otya?"),
    ("<think>unfinished trace", "<think>unfinished trace"),
    ("Translation: Oli otya?", "Oli otya?"),
    ("<|channel|>analysis<|final|>Oli otya?<|endoftext|>", "Oli otya?"),
    (None, ""),
])
def test_clean_output(raw, clean):
    assert clean_output(raw) == clean


def _rows():
    """Tiny stand-in for the dataset: 3 rows, two languages, one gap."""
    from salt69.languages import LANGUAGES
    rows = []
    for i in range(3):
        row = {f"{lang}_text": None for lang in LANGUAGES}
        row["eng_text"] = f"sentence number {i}"
        row["lug_text"] = f"sentensi {i}"
        row["hau_text"] = f"jumla {i}" if i < 2 else None
        rows.append(row)
    return rows


def test_aggregate_groups_and_shared_rows():
    rows = _rows()
    items = build_items(rows, ["lug", "hau"])
    assert len(items) == 2 * (3 + 2)
    raw = {it.key: it.reference for it in items}  # perfect except one
    raw[("lug", "eng", 2)] = ""
    result = aggregate(score_items(items, raw), shared_rows(rows, ["lug", "hau"]))
    lug, hau = result["per_language"]["lug"], result["per_language"]["hau"]
    assert (lug["group"], hau["group"]) == ("salt31", "new")
    assert lug["chrf_e2x"] == 100.0 and hau["chrf_x2e"] == 100.0
    assert lug["chrf_x2e"] == pytest.approx(200 / 3, abs=0.01)
    assert lug["empty_x2e"] == 1
    agg = result["aggregate"]
    assert agg["all"]["n_languages"] == 2
    assert agg["all"]["chrf_x2e"] == pytest.approx((200 / 3 + 100) / 2, abs=0.01)
    # rows 0 and 1 are shared; the empty prediction is in row 2
    assert agg["all_shared79"]["chrf_x2e"] == 100.0
