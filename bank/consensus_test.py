"""Fresh test of the consensus tier, deviation 204.

python -m bank.consensus_test queries   # data/bank/eval10/queries.json, once
python -m bank.consensus_test judge     # judges P's results only, cap $3.5
python -m bank.consensus_test recover   # collects a submitted batch after a network failure; sends nothing new
python -m bank.consensus_test report    # results/pilot/consensus_eval10.json

A shared result is one in the first 5 of both P and DT. Lists come from the existing parquet files; the judges see single pairs with no tier marks.
"""
import json
import sys
import time

import numpy as np
import polars as pl

from bank import dna
from bank import eval as ev
from bank.answer import build_index, display
from bank.fetch import BANK
from bank.precision_fix import category, judged_lookup
from bank.reserved import reserved_workbooks
from pilot import config as C

EVAL10 = BANK / "eval10"
POOL = "pool"
SHOW = 5
CAP = 3.5
RES = C.ROOT / "results" / "pilot" / "consensus_eval10.json"


def setup_io() -> None:
    ev.EVAL = EVAL10
    ev.USAGE = EVAL10 / "usage.jsonl"
    ev.CAP_USD = CAP
    ev.EST_USD.update({"A": 0.0023, "B": 0.0056})


def load_lists(qs: list[str]) -> dict[str, dict[str, list[str]]]:
    want = set(qs)
    out = {}
    for name, path, d1 in (("P", BANK / "rerank_final.parquet", True), ("DT", BANK / "rerank_dt.parquet", False)):
        idx = build_index(pl.read_parquet(path).filter(pl.col("qid").is_in(list(want))))
        out[name] = {q: [c["cid"] for c in display(idx.get(q, []), d1)["similar"][:SHOW]] for q in qs}
    return out


def tiers(p: list[str], d: list[str]) -> tuple[list[str], list[str]]:
    """(results of P also in DT, results only in P), both in P's order."""
    both = set(p) & set(d)
    return [c for c in p if c in both], [c for c in p if c not in both]


def shared_first(p: list[str], d: list[str]) -> list[str]:
    a, b = tiers(p, d)
    return a + b


def pooled(rows: dict[str, tuple[int, int]], qs: list[str]) -> float | None:
    g = sum(rows[q][0] for q in qs)
    n = sum(rows[q][1] for q in qs)
    return g / n if n else None


def diff_ci(a: dict[str, tuple[int, int]], b: dict[str, tuple[int, int]], qs: list[str], n_boot: int = 10000, seed: int = 0) -> dict:
    """Pooled share of a minus b, bootstrap over queries."""
    A, B = np.array([a[q] for q in qs], float), np.array([b[q] for q in qs], float)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(qs), (n_boot, len(qs)))
    sa, sb = A[ix].sum(1), B[ix].sum(1)
    ok = (sa[:, 1] > 0) & (sb[:, 1] > 0)
    d = sa[ok, 0] / sa[ok, 1] - sb[ok, 0] / sb[ok, 1]
    return {"delta": float(A[:, 0].sum() / A[:, 1].sum() - B[:, 0].sum() / B[:, 1].sum()), "ci_lo": float(np.quantile(d, 0.025)), "ci_hi": float(np.quantile(d, 0.975))}


def stage_queries() -> None:
    f = EVAL10 / "queries.json"
    if f.exists():
        sys.exit("queries.json exists: the list is fixed")
    d = ev.load_all()
    items = pl.read_parquet(BANK / "items.parquet")
    res = reserved_workbooks(items["workbookId"].to_list())
    wb = dict(items.select("id", "workbookId").iter_rows())
    have = set(pl.read_parquet(BANK / "rerank_dt.parquet")["qid"].unique().to_list()) & set(d["rr"]["qid"].unique().to_list())
    usable = {i for i in have if len(d["text"].get(i) or "") >= ev.MIN_CHARS and (BANK / "crops" / f"{i}.webp").exists() and wb.get(i) not in res}
    old = dna.all_eval_uuids() | dna.eval_ids()
    qs = ev.choose_queries(d["sem"], usable - old, 80, "bank-eval10")
    per = {s: sum(d["sem"][q] == s for q in qs) for s in ev.SEMESTERS}
    EVAL10.mkdir(exist_ok=True)
    f.write_text(json.dumps({"rule": "deviation 204: prefix bank-eval10, n=80, even across semesters, not in reserved workbooks, excludes every earlier set", "per_semester": per, "n_excluded": len(old),
                             "overlap_with_excluded": sorted(set(qs) & old), "queries": qs}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(len(qs), per, "overlap", sorted(set(qs) & old))


def load_queries() -> list[str]:
    return json.loads((EVAL10 / "queries.json").read_text(encoding="utf-8"))["queries"]


def check_against_eval9() -> None:
    """The list readers must reproduce the saved eval9 lists before any money is spent."""
    q9 = json.loads((BANK / "eval9" / "queries.json").read_text(encoding="utf-8"))["queries"]
    saved = json.loads((BANK / "eval9" / "rankings.json").read_text(encoding="utf-8"))
    got = load_lists(q9)
    for s in ("P", "DT"):
        bad = [q for q in q9 if got[s][q] != saved[s][q]]
        assert not bad, f"{s} differs from saved eval9 on {len(bad)} queries"
    print("list readers reproduce eval9 P and DT on", len(q9), "queries")


def stage_judge() -> None:
    check_against_eval9()
    setup_io()
    qs = load_queries()
    lists = load_lists(qs)
    (EVAL10 / "rankings.json").write_text(json.dumps(lists, ensure_ascii=False), encoding="utf-8")
    pairs = ev.pairs_of({"P": lists["P"]})
    if open_batches():
        sys.exit("a submitted batch was never collected: run recover first, do not pay twice")
    d = EVAL10 / "judg" / POOL
    have = {j: ev.read_valid(d / f"{j}.tsv") for j in "AB"}
    left = sum(p[0] not in have[j] for p in pairs for j in "AB")
    proj = ev.spent_usd() + left * 0.0042
    print(f"{len(pairs)} pairs, {left} judgments left, projected {proj:.2f} (cap {CAP})", flush=True)
    if proj > CAP:
        sys.exit("projected judging cost above the cap: stop and report")
    ev.judge_pairs(ev.client(), pairs, POOL, ev.load_all()["text"])
    print("judged; spent", round(ev.spent_usd(), 3), flush=True)


def open_batches() -> list[str]:
    """Batches submitted but not collected, from the durable journal."""
    f = EVAL10 / "batch_requests.jsonl"
    if not f.exists():
        return []
    rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    done = {r["batch"] for r in rows if r["state"] == "collected"}
    return [r["batch"] for r in rows if r["state"] == "submitted" and r["batch"] not in done]


def stage_recover() -> None:
    """Collects a batch already submitted and paid for, without sending anything new. Same writing rules as ev.judge_pairs."""
    setup_io()
    cl = ev.client()
    d = EVAL10 / "judg" / POOL
    d.mkdir(parents=True, exist_ok=True)
    for bid in open_batches():
        while (s := cl.messages.batches.retrieve(bid)).processing_status != "ended":
            time.sleep(ev.POLL_S)
        print("batch", bid, s.request_counts.to_dict(), flush=True)
        kept = bad = 0
        with ev.USAGE.open("a", encoding="utf-8") as use:
            for r in cl.messages.batches.results(bid):
                if r.result.type != "succeeded":
                    print(r.custom_id, r.result.type, flush=True)
                    continue
                m = r.result.message
                j, pid = r.custom_id.split("__")
                pi, po = ev.PRICE[m.model]
                use.write(json.dumps({"id": r.custom_id, "kind": j, "stage": "pool-judge-recover", "model": m.model, "batch": bid, "in": m.usage.input_tokens,
                                      "out": m.usage.output_tokens, "stop": m.stop_reason, "usd": round((m.usage.input_tokens * pi + m.usage.output_tokens * po) / 1e6, 5)}) + "\n")
                text = "".join(x.text for x in m.content if x.type == "text")
                line = ev.check_line(text, pid) if m.stop_reason != "max_tokens" else None
                if line is None:
                    bad += 1
                    with (d / "invalid.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"id": r.custom_id, "stop": m.stop_reason, "text": text[:1500]}, ensure_ascii=False) + "\n")
                    continue
                with (d / f"{j}.tsv").open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
                kept += 1
        ev.record_batch_event(EVAL10 / "batch_requests.jsonl", {"state": "collected", "stage": "recover", "batch": bid})
        print("kept", kept, "invalid", bad, "spent", round(ev.spent_usd(), 3), flush=True)


def stage_report() -> dict:
    setup_io()
    qs = load_queries()
    lists = json.loads((EVAL10 / "rankings.json").read_text(encoding="utf-8"))
    pairs = ev.pairs_of({"P": lists["P"]})
    J = judged_lookup(pairs, [EVAL10 / "judg" / POOL])
    assert len(J) == len(pairs), f"unjudged pairs: {len(pairs) - len(J)}"
    sem = ev.load_all()["sem"]
    S, O = {}, {}
    both, only = [], []
    for q in qs:
        a, b = tiers(lists["P"][q], lists["DT"][q])
        both += [(q, c) for c in a]
        only += [(q, c) for c in b]
        S[q] = (sum(category(J[(q, c)]["final"], J[(q, c)]["y_or"]) == "good" for c in a), len(a))
        O[q] = (sum(category(J[(q, c)]["final"], J[(q, c)]["y_or"]) == "good" for c in b), len(b))

    def tier(rows: list[tuple[str, str]]) -> dict:
        cats = [category(J[k]["final"], J[k]["y_or"]) for k in rows]
        n = len(cats)
        return {"n": n, "good": cats.count("good") / n if n else None, "template": cats.count("template") / n if n else None, "wrong": cats.count("wrong") / n if n else None,
                "good_both_must_flag": sum(J[k]["final"] >= 2 and not J[k]["y_and"] for k in rows) / n if n else None}

    d = diff_ci(S, O, qs)
    good = tier(both)["good"]
    cover = sum(S[q][1] > 0 for q in qs) / len(qs)
    rule = {"good_at_least_075": good is not None and good >= 0.75, "difference_ci_above_0": d["ci_lo"] > 0, "coverage_at_least_50pct": cover >= 0.5}
    rule["TIER_holds"] = all(rule.values())
    reordered = {q: shared_first(lists["P"][q], lists["DT"][q]) for q in qs}
    frame = ev.judgment_frame([POOL], pairs)
    summ = ev.summarise(frame, {"P": lists["P"], "S": reordered}, qs, star="S", base="P")
    top1 = lambda ls: tier([(q, ls[q][0]) for q in qs if ls[q]])
    geo = [q for q in qs if sem[q] in ev.GEOMETRY]
    oth = [q for q in qs if sem[q] not in ev.GEOMETRY]
    out = {"note": "deviation 204, 80 new queries, LLM judges", "shared": tier(both), "P_only": tier(only), "all_P": tier(both + only), "shared_minus_P_only_good": d, "queries_with_shared": cover,
           "shared_per_query": len(both) / len(qs), "rule": rule, "top1_P": top1(lists["P"]), "top1_shared_first": top1(reordered), "ndcg_shared_first_vs_P": summ["delta"],
           "by_group": {name: {"shared_good": pooled(S, g), "P_only_good": pooled(O, g), "n_queries": len(g)} for name, g in (("geometry_heavy", geo), ("others", oth))},
           "usd": round(ev.spent_usd(), 3)}
    RES.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return out


if __name__ == "__main__":
    {"queries": stage_queries, "judge": stage_judge, "recover": stage_recover, "report": stage_report}[sys.argv[1]]()
