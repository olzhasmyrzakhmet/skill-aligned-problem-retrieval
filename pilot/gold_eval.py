"""Score a pass-B label run against the hand-made gold set (P4 validation, critic edit 9).

    python -m pilot.gold_eval <label_B_out_dir> [--gold data/pilot/claude_audit/gold80_v3.json]
Reports per prompt variant: accuracy vs gold, per-class precision/recall/F1, top confusions; plus two-prompt agreement.
Unparsed answers count as wrong (never silently mapped to 기타).
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from pilot import config as C

GOLD = C.PILOT_DIR / "claude_audit" / "gold80_v3.json"
CATALOGUE = C.PILOT_DIR / "claude_audit" / "catalogue_v3.json"
UNPARSED = "__UNPARSED__"


def prf(gold: dict[str, str], pred: dict[str, str]) -> dict[str, dict]:
    out = {}
    for c in sorted(set(gold.values()) | set(pred.values())):
        tp = sum(1 for k, g in gold.items() if g == c and pred.get(k) == c)
        fp = sum(1 for k, g in gold.items() if g != c and pred.get(k) == c)
        fn = sum(1 for k, g in gold.items() if g == c and pred.get(k) != c)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        out[c] = {"n_gold": tp + fn, "tp": tp, "precision": round(p, 3), "recall": round(r, 3),
                  "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}
    return out


def evaluate(gold: dict[str, str], lb: dict[str, dict[str, str]]) -> dict:
    res = {"n": len(gold)}
    for v in ("0", "1"):
        pred = {k: lb[v].get(k, UNPARSED) for k in gold}
        acc = sum(pred[k] == g for k, g in gold.items()) / len(gold)
        conf = Counter((g, pred[k]) for k, g in gold.items() if pred[k] != g)
        pc = prf(gold, pred)
        res[f"variant{v}"] = {"accuracy": round(acc, 4), "unparsed": sum(p == UNPARSED for p in pred.values()),
                              "macro_f1_gold_classes": round(sum(pc[c]["f1"] for c in set(gold.values())) / len(set(gold.values())), 3),
                              "per_class": pc, "top_confusions": [[g, p, n] for (g, p), n in conf.most_common(15)]}
    agree = sum(lb["0"].get(k) == lb["1"].get(k) and lb["0"].get(k) != UNPARSED for k in gold) / len(gold)
    res["two_prompt_agreement"] = round(agree, 4)
    both = sum(lb["0"].get(k) == lb["1"].get(k) == g for k, g in gold.items()) / len(gold)
    res["both_correct"] = round(both, 4)
    return res


def to_ids(lb: dict, cat: dict) -> dict:
    """labels_b.json holds class names (Korean); gold uses ids. 기타 -> 'other'; unknown strings are kept (counted wrong)."""
    m = {e["name"]: e["id"] for e in cat["entries"]} | {"기타": "other"}
    return {v: {k: m.get(x, x) for k, x in d.items()} for v, d in lb.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--gold", default=str(GOLD))
    ap.add_argument("--catalogue", default=str(CATALOGUE))
    ap.add_argument("--json", help="write full result here")
    a = ap.parse_args()
    g = json.loads(Path(a.gold).read_text(encoding="utf-8"))
    gold = {k: (v["label"] if isinstance(v, dict) else v) for k, v in g.items()}
    lb = json.loads(next(Path(a.out_dir).rglob("labels_b.json")).read_text(encoding="utf-8"))
    r = evaluate(gold, to_ids(lb, json.loads(Path(a.catalogue).read_text(encoding="utf-8"))))
    if a.json:
        Path(a.json).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    for v in ("0", "1"):
        x = r[f"variant{v}"]
        print(f"variant {v}: acc={x['accuracy']:.3f} unparsed={x['unparsed']} macroF1={x['macro_f1_gold_classes']}")
        print("  F1:", {c: m["f1"] for c, m in x["per_class"].items() if m["n_gold"]})
        print("  top confusions (gold -> pred, n):", x["top_confusions"][:8])
    print(f"two-prompt agreement={r['two_prompt_agreement']:.3f} both_correct={r['both_correct']:.3f}")


if __name__ == "__main__":
    main()
