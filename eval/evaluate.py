"""Score the combined labeller, the model alone and the rules alone on every test set."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from labeller import FieldLabeller, normalize, rule_label


def score(gold, pred):
    tp = sum(g == p != "NONE" for g, p in zip(gold, pred))
    pr = tp / max(1, sum(p != "NONE" for p in pred))
    rc = tp / max(1, sum(g != "NONE" for g in gold))
    return f"precision {100*pr:5.1f}  recall {100*rc:5.1f}  F1 {200*pr*rc/max(1e-9, pr+rc):5.1f}"


m = FieldLabeller()
alone = FieldLabeller()
alone.config["model_threshold"] = 0
for f in sorted((ROOT / "eval").glob("*.jsonl")):
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    names, gold = [r["field"] for r in rows], [r["label"] for r in rows]
    print(f"\n{f.stem} ({len(rows)} fields)")
    print("  rules    ", score(gold, [rule_label(normalize(n)) for n in names]))
    print("  model    ", score(gold, [p[0] for p in alone.label(names)]))
    print("  combined ", score(gold, [p[0] for p in m.label(names)]))
