"""``salt68 score`` end to end on a stand-in dataset."""
import json

import pytest

from salt68 import cli
from salt68.data import build_items
from tests.test_scoring import _rows


@pytest.fixture
def rows(monkeypatch):
    data = _rows()
    monkeypatch.setattr(cli, "load_rows", lambda revision=None: data)
    # Expect only the two languages the stand-in rows have.
    import salt68.languages as L
    two = {k: L.LANGUAGES[k] for k in ("lug", "hau")}
    for module in ("salt68.cli", "salt68.data", "salt68.scoring"):
        monkeypatch.setattr(f"{module}.LANGUAGES", two)
    return data


def write_preds(path, items, drop=0, by_id=False):
    with path.open("w") as f:
        for it in items[drop:]:
            rec = ({"id": f"{it.src_lang}-{it.tgt_lang}-{it.row}"} if by_id else
                   {"src_lang": it.src_lang, "tgt_lang": it.tgt_lang, "row": it.row})
            f.write(json.dumps({**rec, "prediction": it.reference}) + "\n")


@pytest.mark.parametrize("by_id", [False, True])
def test_score_complete(rows, tmp_path, by_id):
    run = tmp_path / "runs" / "perfect"
    run.mkdir(parents=True)
    write_preds(run / "predictions.jsonl", build_items(rows), by_id=by_id)
    cli.main(["score", str(run / "predictions.jsonl"),
              "--results", str(tmp_path / "results")])
    result = json.loads((tmp_path / "results" / "perfect.json").read_text())
    assert result["complete"] and result["aggregate"]["all"]["chrf_x2e"] == 100.0
    assert (run / "per_language.csv").exists()
    cli.main(["leaderboard", "--results", str(tmp_path / "results")])


def test_score_refuses_incomplete(rows, tmp_path):
    run = tmp_path / "runs" / "partial"
    run.mkdir(parents=True)
    write_preds(run / "predictions.jsonl", build_items(rows), drop=1)
    with pytest.raises(SystemExit, match="have no prediction"):
        cli.main(["score", str(run / "predictions.jsonl"),
                  "--results", str(tmp_path / "results")])
    cli.main(["score", str(run / "predictions.jsonl"), "--allow-partial",
              "--results", str(tmp_path / "results")])
    assert not (tmp_path / "results" / "partial.json").exists()
