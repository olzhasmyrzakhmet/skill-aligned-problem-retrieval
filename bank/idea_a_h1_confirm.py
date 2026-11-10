"""Fresh replication of H1 on eval18_a_diag. Rule: research/idea_a_hypotheses_20261105.md, H1 replication. Descriptive, outside the acceptance rule.

python -m bank.idea_a_h1_confirm --yes     pool -> Haiku scale -> blind Sonnet judge -> results/pilot/idea_a_h1_confirm.json, cap CAP_USD

Model B, same filters, prompt v3, display order and one problem per family as the final test. Separate output files; nothing of the final test changes.
"""
import json
import random
import sys
import time

import numpy as np
import polars as pl

from bank import idea_a as I
from bank import idea_a_bank as B
from bank import idea_a_eval as E
from bank.fetch import BANK
from pilot import config as C

MODEL_DIR = C.ROOT / "data" / "kaggle" / "idea_a_lora_out" / "out" / "B"
SET = "eval18_a_diag"
OUT = I.OUT / "h1_confirm"
REPORT = C.ROOT / "results" / "pilot" / "idea_a_h1_confirm.json"
CAP_USD = 2.0
YES = {"exact", "ok"}


def run(cl, reqs: dict[str, dict], n_of: dict[str, int], name: str, price: tuple[float, float], spent: float) -> tuple[dict[str, dict], float]:
    """One batch, then one retry of unparsable replies. Every paid reply is logged. The first parsable reply per request is used, without reading its verdict."""
    raw = OUT / f"{name}_raw.jsonl"
    good: dict[str, dict] = {}
    batches: list[str] = []
    if raw.exists():  # paid replies are reused, and the two attempts include earlier runs
        for line in raw.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["batch"] not in batches:
                batches.append(r["batch"])
            spent += r.get("usd", 0.0)
            got = I.parse_reply(r["text"], n_of[r["id"]])
            if got is not None and r["id"] not in good:
                good[r["id"]] = got
    for attempt in range(len(batches), 2):
        todo = [k for k in reqs if k not in good]
        if not todo:
            break
        if spent >= CAP_USD:
            sys.exit(f"cap reached at {spent:.2f}")
        b = cl.messages.batches.create(requests=[{"custom_id": k, "params": reqs[k]} for k in todo])
        print(name, "attempt", attempt, "submitted", b.id, len(todo), flush=True)
        while (st := cl.messages.batches.retrieve(b.id)).processing_status != "ended":
            time.sleep(20)
        with raw.open("a", encoding="utf-8") as f:
            for r in cl.messages.batches.results(b.id):
                if r.result.type != "succeeded":
                    continue
                m = r.result.message
                t = "".join(x.text for x in m.content if x.type == "text")
                usd = (m.usage.input_tokens * price[0] + m.usage.output_tokens * price[1]) / 1e6
                spent += usd
                got = I.parse_reply(t, n_of[r.custom_id])
                f.write(json.dumps({"id": r.custom_id, "batch": b.id, "text": t, "ok": got is not None, "usd": usd}, ensure_ascii=False) + "\n")
                if got is not None and r.custom_id not in good:
                    good[r.custom_id] = got
    print(name, "parsed", len(good), "of", len(reqs), "spent", round(spent, 3), flush=True)
    return good, spent


def bootstrap(lists: dict[str, list[str]], verdict: dict[tuple[str, str], str]) -> list[float]:
    qs = sorted(lists)
    rng = random.Random(0)
    counts = {q: (sum(verdict[(q, c)] in YES for c in lists[q]), len(lists[q])) for q in qs}
    rates = []
    for _ in range(10000):
        d = rng.choices(qs, k=len(qs))
        y, n = sum(counts[q][0] for q in d), sum(counts[q][1] for q in d)
        rates.append(y / n if n else 0.0)
    return [round(float(x), 4) for x in np.quantile(rates, [0.025, 0.975])]


def main() -> None:
    if "--yes" not in sys.argv:
        sys.exit("refusing without --yes")
    OUT.mkdir(parents=True, exist_ok=True)
    tq = json.loads((BANK / SET / "queries.json").read_text(encoding="utf-8"))
    ids = (BANK / "emb" / "ids.txt").read_text(encoding="utf-8").split("\n")
    ids_l2 = (MODEL_DIR / "ids.txt").read_text(encoding="utf-8").split("\n")
    q_ids = (MODEL_DIR / "q_ids.txt").read_text(encoding="utf-8").split("\n")
    pos, qpos, idx = {i: k for k, i in enumerate(ids_l2)}, {i: k for k, i in enumerate(q_ids)}, {i: k for k, i in enumerate(ids)}
    D = np.load(MODEL_DIR / "L2.npy")[[pos[i] for i in ids]]
    Q2 = np.load(MODEL_DIR / "L2.q.npy")
    Q = np.zeros_like(D)
    for q in tq:
        Q[idx[q]] = Q2[qpos[q]]
    pool_path = OUT / "pool.parquet"
    if not pool_path.exists():  # labels bind to this pool by position
        B.build_pool(D, Q, set(tq), pool_path, OUT / "pool_deep.parquet")
    pool: dict[str, list[str]] = {}
    for q, c in pl.read_parquet(pool_path).sort(["qid", "z_rank"]).select("qid", "cid").iter_rows():
        pool.setdefault(q, []).append(c)
    ctx = I.load_ctx()
    cl = I.client()
    got, spent = run(cl, {q: B.params(B.prompt_for(ctx, q, pool[q])) for q in pool}, {q: len(pool[q]) for q in pool}, "rerank", B.BATCH_PRICE, 0.0)
    unlabeled = sorted(set(pool) - set(got))  # after the one retry the rule allows: an empty list, which only lowers coverage
    fam = E.families()
    missing = set(E.missing_test_queries(tq))
    all_yes, exact = {}, {}
    for q in tq:
        rows = [{"qid": q, "cid": c, "z_rank": k, **got[q]["rows"][k]} for k, c in enumerate(pool[q], 1)] if q in got else []
        all_yes[q] = [] if q in missing else E.order_scale(rows, fam)
        by = {r["cid"]: r for r in rows}
        exact[q] = [c for c in all_yes[q] if by[c]["verdict"] == "exact"]
    pairs = sorted({(q, c) for q, v in all_yes.items() for c in v}, key=lambda p: I.hkey("judge", *p))
    key = {f"p{I.hkey('jk18', q, c)[:40]}": (q, c) for q, c in pairs}
    done, spent = run(cl, {k: E.judge_params(ctx, *p) for k, p in key.items()}, {k: 1 for k in key}, "judge", E.JUDGE_PRICE, spent)
    verdict = {key[k]: (done[k]["rows"][1]["verdict"] if k in done else "unparsed") for k in key}
    res = {"set": SET, "queries": len(tq), "missing_queries": len(missing), "unlabeled_queries_empty_lists": len(unlabeled), "usd": round(spent, 3), "unparsed_pairs_count_as_not_yes": sum(v == "unparsed" for v in verdict.values()),
           "note": "Judge shares the labeler's scale. Automatic, not a human check."}
    for name, ls in (("all_yes", all_yes), ("exact_only", exact)):
        ps = [(q, c) for q, v in ls.items() for c in v]
        y = sum(verdict[p] in YES for p in ps)
        res[name] = {"shown": len(ps), "yes": y, "yes_share": round(y / max(1, len(ps)), 4), "ci95": bootstrap(ls, verdict), "judge_exact": sum(verdict[p] == "exact" for p in ps), "judge_review": sum(verdict[p] == "review" for p in ps),
                     "share_of_queries_with_a_yes": round(len({q for q, c in ps if verdict[(q, c)] in YES}) / len(tq), 4), "mean_shown": round(len(ps) / len(tq), 3)}
    REPORT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
