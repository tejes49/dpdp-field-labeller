import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from labeller import FieldLabeller, normalize

M = FieldLabeller()


def test_same_answers_as_the_trained_model():
    rows = [l.split("\t") for l in (ROOT / "tests/parity.tsv").read_text(encoding="utf-8").splitlines()]
    for (path, text, label, conf, by), (got, c, who) in zip(rows, M.label([r[0] for r in rows])):
        assert normalize(path) == text and got == label and who == by and abs(c - float(conf)) < 0.001, path


def test_unreadable_names_give_no_answer():
    assert M.label(["", "பெயர்", "customer.பெயர்"]) == [("NONE", 0.0, "unreadable")] * 3


def test_final_score_has_not_dropped():
    rows = [json.loads(l) for l in (ROOT / "eval/final_test.jsonl").read_text().splitlines()]
    pred = [p[0] for p in M.label([r["field"] for r in rows])]
    tp = sum(r["label"] == p != "NONE" for r, p in zip(rows, pred))
    f1 = 2 * tp / (sum(p != "NONE" for p in pred) + sum(r["label"] != "NONE" for r in rows))
    assert f1 > 0.92


def test_the_parent_decides_what_name_means():
    got = [p[0] for p in M.label(["customer.name", "patient.name", "product.name", "facility.name"])]
    assert got == ["NAME", "NAME", "NONE", "NONE"]
