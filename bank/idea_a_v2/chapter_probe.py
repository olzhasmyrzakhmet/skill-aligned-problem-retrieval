"""Is our list better than a random problem from the same chapter or the same curriculum tag? Development only, cap CAP_USD.

python -m bank.idea_a_v2.chapter_probe --yes     data/bank/idea_a_v2/chapter_probe/, results/idea_a_v2/chapter_probe.json

60 eval19_v2_dev queries chosen by hash. Arms, all under the product's filters (not a later semester, not the same workbook, one per duplicate family, problem text present):
  ours     the product's list: the labeler's 'exact' results, at most five;
  chapter  five random problems from the query's chapter (minorUnit);
  tag      five random problems with the query's curriculum tag set.
A blind Sonnet judge reads all candidates of a query, shuffled and without arm names, on the same scale. Sonnet is a model, not a teacher, and our list was chosen by a model applying the same scale, so this favours us; the chapter and tag arms are the honest floor, not a fair duel.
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
from bank import idea_a_h1_confirm as H
from bank.fetch import BANK
from bank.idea_a_v2.c1 import rows_of, shown
from pilot import config as C

SET = "eval19_v2_dev"
OUT = BANK / "idea_a_v2" / "chapter_probe"
REPORT = C.ROOT / "results" / "idea_a_v2" / "chapter_probe.json"
N_QUERIES = 60
PER_ARM = 5
CAP_USD = 2.0
SONNET_BATCH = (1.0, 5.0)
YES = {"exact", "ok"}


def eligible(q: str, c: str, ctx: dict, fam: dict) -> bool:
    return c != q and ctx["sem"].get(c, "z") <= ctx["sem"][q] and ctx["wb"].get(c) != ctx["wb"].get(q) and fam.get(c, c) != fam.get(q, q) and ctx["status"].get(c) != "missing" and bool(ctx["text"].get(c))


def pick(q: str, group: list[str], ctx: dict, fam: dict, rng: random.Random) -> list[str]:
    cands = [c for c in group if eligible(q, c, ctx, fam)]
    rng.shuffle(cands)
    out, seen = [], set()
    for c in cands:
        if fam.get(c, c) not in seen:
            seen.add(fam.get(c, c))
            out.append(c)
        if len(out) == PER_ARM:
            break
    return out


def boot(per_q: list[float], seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    a = np.array(per_q)
    m = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(4000)]
    return [round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]


def main() -> None:
    if "--yes" not in sys.argv:
        sys.exit("refusing without --yes: announce the cap in COORDINATION.md first")
    OUT.mkdir(parents=True, exist_ok=True)
    ctx, fam = I.load_ctx(), E.families()
    items = pl.read_parquet(BANK / "items.parquet").select("id", "minorUnit", "tagset")
    by_chapter, by_tag, tag = {}, {}, {}
    for i, mu, ts in items.iter_rows():
        by_chapter.setdefault(mu, []).append(i)
        by_tag.setdefault(ts, []).append(i)
        tag[i] = ts
    qs = sorted(json.loads((BANK / SET / "queries.json").read_text(encoding="utf-8")), key=lambda q: I.hkey("chapter_probe", q))[:N_QUERIES]
    every = set(json.loads((BANK / SET / "queries.json").read_text(encoding="utf-8")))
    pool = {q: c for q, c in B.pool_dict().items() if q in every}
    H.OUT = BANK / "idea_a_v2" / "m6" / "z"
    got, _ = H.run(None, {}, {q: len(pool[q]) for q in pool}, "rerank", B.BATCH_PRICE, 0.0)
    base = rows_of(got, pool)
    rng = random.Random(7)
    arms: dict[str, dict[str, list[str]]] = {"ours": {}, "chapter": {}, "tag": {}}
    for q in qs:
        arms["ours"][q] = shown(base.get(q, []), fam)
        arms["chapter"][q] = pick(q, by_chapter[ctx["minor"][q]], ctx, fam, rng)
        arms["tag"][q] = pick(q, by_tag[tag[q]], ctx, fam, rng)
    # one blind call per query: the union of the three arms, shuffled
    union = {q: sorted({c for a in arms.values() for c in a[q]}, key=lambda c: I.hkey("shuffle", q, c)) for q in qs}
    cl = I.client()
    H.OUT, H.CAP_USD = OUT, CAP_USD
    reqs = {}
    for q in qs:
        body = "\n\n".join(f"CANDIDATE {k + 1} (semester {ctx['sem'][c]}):\n{I.problem(ctx, c)}" for k, c in enumerate(union[q]))
        prompt = I.PROMPT.format(qs=ctx["sem"][q], q=I.problem(ctx, q), c=body)
        reqs[q] = {"model": I.MODELS["sonnet"], "max_tokens": 16000, "output_config": {"effort": "medium"}, "messages": [{"role": "user", "content": prompt}]}
    got, spent = H.run(cl, reqs, {q: len(union[q]) for q in qs}, "judge", SONNET_BATCH, 0.0)
    verdict = {(q, c): got[q]["rows"][k + 1]["verdict"] for q in got for k, c in enumerate(union[q])}
    done = [q for q in qs if q in got]
    rep = {"kind": "Development only. Blind Sonnet judge on the project's scale, not a teacher. Our list was selected by a model on the same scale, which favours it.", "queries": len(done), "usd": round(spent, 3), "arms": {}}
    for name, a in arms.items():
        shown_n = sum(len(a[q]) for q in done)
        yes = [sum(verdict[(q, c)] in YES for c in a[q]) for q in done]
        exact = [sum(verdict[(q, c)] == "exact" for c in a[q]) for q in done]
        rep["arms"][name] = {"shown": shown_n, "yes_share": round(sum(yes) / max(1, shown_n), 3), "exact_share": round(sum(exact) / max(1, shown_n), 3),
                             "exact_per_query": round(float(np.mean(exact)), 2), "exact_per_query_ci95": boot(exact), "yes_per_query": round(float(np.mean(yes)), 2),
                             "queries_with_an_exact": round(sum(e > 0 for e in exact) / len(done), 3), "queries_with_empty_arm": sum(not a[q] for q in done)}
    REPORT.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
