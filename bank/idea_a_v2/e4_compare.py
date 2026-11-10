"""Does the verifier beat what we already have? Development only, no paid call. Same pairs, same number kept.

python -m bank.idea_a_v2.e4_compare     results/idea_a_v2/e4_compare.json
"""
import json
import sys
import zipfile

import numpy as np

from bank import idea_a as I
from bank.idea_a_adjudicate import load_answers, wilson
from bank.idea_a_v2.e4 import auc
from pilot import config as C

MODEL = C.ROOT / "data" / "kaggle" / "idea_a_lora_out" / "out" / "B"
YES = {"exact", "ok"}


def kept(y: dict, s: dict, n: int) -> dict:
    top = sorted(y, key=lambda k: -s[k])[:n]
    hit = sum(y[k] for k in top)
    return {"kept": n, "yes": hit, "share": round(hit / max(1, n), 3), "wilson95": wilson(hit, n)}


def main() -> None:
    d = json.loads(zipfile.ZipFile(C.ROOT / "data" / "colab" / "e4_out" / "e4_out.zip").read("scores.json"))
    pairs = [tuple(p) for p in d["pairs"]]
    trained, base = dict(zip(pairs, d["trained"])), dict(zip(pairs, d["base"]))
    ids = {i: k for k, i in enumerate((MODEL / "ids.txt").read_text(encoding="utf-8").split("\n"))}
    qs = {i: k for k, i in enumerate((MODEL / "q_ids.txt").read_text(encoding="utf-8").split("\n"))}
    D, Q = np.load(MODEL / "L2.npy", mmap_mode="r"), np.load(MODEL / "L2.q.npy", mmap_mode="r")
    cos = lambda k: float(np.asarray(Q[qs[k[0]]]) @ np.asarray(D[ids[k[1]]]))
    adj = load_answers()
    rep = {"train": {k: d[k] for k in ("updates", "seen", "stopped", "train_s", "loss_first_200", "loss_last_200")}, "note": "Development only. Small samples. Prompt v2 labels on check; v3 labels on reserve, whose answers its author never saw."}
    sets = [("check_vs_owner", "check", "v2/check_label_haiku_low.jsonl", "owner"), ("reserve_vs_opus", "reserve", "reserve_label_haiku_low.jsonl", "opus")]
    for name, set_name, lab_file, truth in sets:
        pid = {p["pid"]: (p["qid"], p["cid"]) for p in json.loads((I.OUT / f"{set_name}_pairs.json").read_text(encoding="utf-8"))}
        lab = {pid[r["pid"]]: r["verdict"] for r in map(json.loads, filter(str.strip, (I.OUT / lab_file).read_text(encoding="utf-8").splitlines()))}
        if truth == "owner":
            y = {pid[a["pid"]]: a["verdict"] in YES for a in json.loads((I.OUT / "answers" / "check.json").read_text(encoding="utf-8"))["answers"] if a["verdict"] != "review"}
        else:
            y = {k: adj[k]["verdict"] in YES for k in pid.values() if adj[k]["verdict"] != "review"}
        ks = list(y)
        ex = [k for k in ks if lab[k] == "exact"]
        hit = sum(y[k] for k in ex)
        n = len(ex)
        b = {k: cos(k) for k in ks if k[0] in qs}
        rep[name] = {"pairs": len(ks), "yes": sum(y.values()), "labeler_exact": {"kept": n, "yes": hit, "share": round(hit / max(1, n), 3), "wilson95": wilson(hit, n)},
                     "verifier_same_count": kept(y, trained, n), "base_reranker_same_count": kept(y, base, n), "model_b_same_count": kept({k: y[k] for k in b}, b, n),
                     "auc": {"verifier": auc([int(y[k]) for k in ks], [trained[k] for k in ks]), "base_reranker": auc([int(y[k]) for k in ks], [base[k] for k in ks]), "model_b": auc([int(y[k]) for k in b], list(b.values()))}}
    (C.ROOT / "results" / "idea_a_v2" / "e4_compare.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
