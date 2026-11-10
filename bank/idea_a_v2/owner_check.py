"""How do the models and labelers do on the owner's own answers? No paid call.

python -m bank.idea_a_v2.owner_check     results/idea_a_v2/owner_check.json

Tune and check pairs: their query families were excluded from training of model B, so these are unseen for it. Prompt v2 and v3 were written from these answers, so v3 cannot be tested here.
"""
import json
import sys

import numpy as np

from bank import idea_a as I
from bank import idea_a_bank as B
from bank.fetch import BANK
from bank.idea_a_adjudicate import load_answers, wilson
from bank.idea_a_v2.e4 import auc, curve
from pilot import config as C

MODEL = C.ROOT / "data" / "kaggle" / "idea_a_lora_out" / "out" / "B"
YES = {"exact", "ok"}


def main() -> None:
    rows = []
    for name in ("tune", "check"):
        pairs = {p["pid"]: p for p in json.loads((I.OUT / f"{name}_pairs.json").read_text(encoding="utf-8"))}
        for a in json.loads((I.OUT / "answers" / f"{name}.json").read_text(encoding="utf-8"))["answers"]:
            if a["verdict"] != "review":
                rows.append({"set": name, "pid": a["pid"], "q": pairs[a["pid"]]["qid"], "c": pairs[a["pid"]]["cid"], "yes": a["verdict"] in YES})
    ids = (BANK / "emb" / "ids.txt").read_text(encoding="utf-8").split("\n")
    idx = {i: k for k, i in enumerate(ids)}
    Dz, Qz = B.load_z()
    ids2 = {i: k for k, i in enumerate((MODEL / "ids.txt").read_text(encoding="utf-8").split("\n"))}
    q2 = {i: k for k, i in enumerate((MODEL / "q_ids.txt").read_text(encoding="utf-8").split("\n"))}
    Db, Qb = np.load(MODEL / "L2.npy", mmap_mode="r"), np.load(MODEL / "L2.q.npy", mmap_mode="r")
    for r in rows:
        r["z"] = float(Qz[idx[r["q"]]] @ Dz[idx[r["c"]]])
        r["b"] = float(np.asarray(Qb[q2[r["q"]]]) @ np.asarray(Db[ids2[r["c"]]])) if r["q"] in q2 else None
    rep = {"note": "Unseen by model B. Pairs were chosen by strata, so shares are not product precision. Few no answers: read with care."}
    for name, sel in (("tune_and_check", rows), ("check", [r for r in rows if r["set"] == "check"])):
        s = [r for r in sel if r["b"] is not None]
        y = [int(r["yes"]) for r in s]
        rep[name] = {"pairs": len(s), "yes": sum(y), "no": len(y) - sum(y), "auc_search": auc(y, [r["z"] for r in s]), "auc_trained": auc(y, [r["b"] for r in s]),
                     "search_top": curve(y, [r["z"] for r in s]), "trained_top": curve(y, [r["b"] for r in s])}
    # labelers that did not see these answers
    user = {(r["q"], r["c"]): r["yes"] for r in rows if r["set"] == "check"}
    pid = {r["pid"]: (r["q"], r["c"]) for r in rows if r["set"] == "check"}
    v2 = {}
    for x in (I.OUT / "v2" / "check_label_haiku_low.jsonl").read_text(encoding="utf-8").splitlines():
        if x.strip():
            r = json.loads(x)
            if r["pid"] in pid:
                v2[pid[r["pid"]]] = r["verdict"]
    adj = load_answers()
    for name, get in (("haiku_v2_blind", lambda k: v2[k]), ("opus_blind", lambda k: adj[k]["verdict"])):
        said = [k for k in user if get(k) in YES]
        ex = [k for k in user if get(k) == "exact"]
        y, e = sum(user[k] for k in said), sum(user[k] for k in ex)
        rep[name] = {"yes": len(said), "owner_also_yes": y, "share": round(y / max(1, len(said)), 3), "wilson95": wilson(y, len(said)),
                     "exact": len(ex), "owner_yes_on_exact": e, "exact_share": round(e / max(1, len(ex)), 3), "exact_wilson95": wilson(e, len(ex)), "owner_no_caught": sum((not user[k]) and get(k) not in YES for k in user), "owner_no_total": sum(not v for v in user.values())}
    out = C.ROOT / "results" / "idea_a_v2" / "owner_check.json"
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
