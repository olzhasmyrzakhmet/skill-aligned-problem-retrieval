"""Labels for a demo of the trained model on queries it never saw in training.

python -m bank.idea_a_demo_trained --yes    data/bank/idea_a/demo_trained/labels.parquet, cap CAP_USD
python -m bank.idea_a_demo --labels data/bank/idea_a/demo_trained/labels.parquet --out demo/homework_finder_trained.html

Queries: reserved by older experiments, so the first job already encoded them and excluded them and their families from training and validation.
Idea A evaluation sets are not used. Choice by hash across semesters. Candidates may have been training endpoints, as in the real product.
"""
import json
import sys

import numpy as np
import polars as pl

from bank import idea_a as I
from bank import idea_a_bank as B
from bank.fetch import BANK
from bank.idea_a_h1_confirm import MODEL_DIR, run
from pilot import config as C

OUT = I.OUT / "demo_trained"
N = 90
CAP_USD = 0.4


def choose() -> list[str]:
    split = json.loads((C.ROOT / "data" / "kaggle" / "idea_a_lora_in" / "split_manifest.json").read_text(encoding="utf-8"))
    encoded = set((MODEL_DIR / "q_ids.txt").read_text(encoding="utf-8").split("\n"))
    status = dict(pl.read_parquet(I.TEXT_A).select("id", "status").iter_rows())
    ctx = I.load_ctx()
    pool = sorted((q for q in set(split["held_ids"]) & encoded - B.held_query_ids() if status.get(q) not in (None, "missing") and q in ctx["sem"]), key=lambda q: I.hkey("demo-trained", q))
    per = {s: [q for q in pool if ctx["sem"][q] == s] for s in I.SEMESTERS}
    print("candidates", len(pool), {s: len(v) for s, v in per.items()}, flush=True)
    qs, k = [], 0
    while len(qs) < N and any(per.values()):
        s = I.SEMESTERS[k % 6]
        k += 1
        if per[s]:
            qs.append(per[s].pop(0))
    return qs


def main() -> None:
    if "--yes" not in sys.argv:
        sys.exit("refusing without --yes")
    OUT.mkdir(parents=True, exist_ok=True)
    picked = OUT / "queries.json"
    qs = choose()
    if picked.exists() and json.loads(picked.read_text(encoding="utf-8")) != qs:
        sys.exit("queries changed")
    picked.write_text(json.dumps(qs, indent=0), encoding="utf-8")
    pool_path = OUT / "pool.parquet"
    if not pool_path.exists():
        ids = (BANK / "emb" / "ids.txt").read_text(encoding="utf-8").split("\n")
        ids_l2 = (MODEL_DIR / "ids.txt").read_text(encoding="utf-8").split("\n")
        q_ids = (MODEL_DIR / "q_ids.txt").read_text(encoding="utf-8").split("\n")
        pos, qpos, idx = {i: k for k, i in enumerate(ids_l2)}, {i: k for k, i in enumerate(q_ids)}, {i: k for k, i in enumerate(ids)}
        D = np.load(MODEL_DIR / "L2.npy")[[pos[i] for i in ids]]
        Q2 = np.load(MODEL_DIR / "L2.q.npy")
        Q = np.zeros_like(D)
        for q in qs:
            Q[idx[q]] = Q2[qpos[q]]
        B.build_pool(D, Q, set(qs), pool_path, OUT / "pool_deep.parquet")
    pool: dict[str, list[str]] = {}
    for q, c in pl.read_parquet(pool_path).sort(["qid", "z_rank"]).select("qid", "cid").iter_rows():
        pool.setdefault(q, []).append(c)
    ctx = I.load_ctx()
    import bank.idea_a_h1_confirm as H
    H.OUT = OUT
    H.CAP_USD = CAP_USD
    got, spent = run(I.client(), {q: B.params(B.prompt_for(ctx, q, pool[q])) for q in pool}, {q: len(pool[q]) for q in pool}, "rerank", B.BATCH_PRICE, 0.0)
    rows = [{"qid": q, "cid": c, "z_rank": k, "skill": got[q]["skill"], **got[q]["rows"][k]} for q in got for k, c in enumerate(pool[q], 1)]
    pl.DataFrame(rows).write_parquet(OUT / "labels.parquet")
    print("labeled", len(got), "of", len(pool), "usd", round(spent, 3))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
