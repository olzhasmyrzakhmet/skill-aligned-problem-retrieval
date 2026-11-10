"""C1: does Haiku without thinking give the same output for less? Development only, cap CAP_USD.

python -m bank.idea_a_v2.c1 --yes     data/bank/idea_a_v2/c1/, results/idea_a_v2/c1_cost.json

Baseline: the labels of Z_txt pools from M6 on eval19_v2_dev, with thinking as in production. A repeat of the same request shows how far the baseline differs from itself; a cheaper variant cannot be expected to agree more closely.
Reserve pairs against blind Opus guard quality: agreeing with the baseline does not show the labels are good.
"""
import json
import sys
import time

from bank import idea_a as I
from bank import idea_a_bank as B
from bank import idea_a_eval as E
from bank import idea_a_h1_confirm as H
from bank.fetch import BANK
from bank.idea_a_adjudicate import load_answers
from pilot import config as C

SET = "eval19_v2_dev"
BASE = BANK / "idea_a_v2" / "m6" / "z"
OUT = BANK / "idea_a_v2" / "c1"
REPORT = C.ROOT / "results" / "idea_a_v2" / "c1_cost.json"
CAP_USD = 0.30
YES = {"exact", "ok"}
SHOW = 5
LIVE = 5
LIVE_PRICE = (0.10, 0.50)
KRW = 1400  # assumed rate, stated in every report


def off(params: dict) -> dict:
    return {**params, "max_tokens": 6000, "thinking": {"type": "disabled"}}


def kappa(a: list[bool], b: list[bool]) -> float | None:
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else round((po - pe) / (1 - pe), 4)


def shown(rows: list[dict], fam: dict[str, str]) -> list[str]:
    """The product's list: exact only, by search rank, one problem per family, at most five."""
    return E.first_per_family([r["cid"] for r in sorted(rows, key=lambda r: r["z_rank"]) if r["verdict"] == "exact"], fam)[:SHOW]


def compare(base: dict[str, list[dict]], other: dict[str, list[dict]], fam: dict[str, str]) -> dict:
    a, b, ea, eb, jac, same = [], [], [], [], [], 0
    hit = kept = lost = 0
    qs = [q for q in base if q in other]
    for q in qs:
        x, y = {r["cid"]: r["verdict"] for r in base[q]}, {r["cid"]: r["verdict"] for r in other[q]}
        for c in x:
            a.append(x[c] in YES)
            b.append(y[c] in YES)
            ea.append(x[c] == "exact")
            eb.append(y[c] == "exact")
        s, t = set(shown(base[q], fam)), set(shown(other[q], fam))
        jac.append(len(s & t) / len(s | t) if s | t else 1.0)
        same += s == t
        hit += len(s & t)
        kept += len(t)
        lost += len(s - t)
    n = len(a)
    return {"queries": len(qs), "pairs": n, "yes_no_agreement": round(sum(p == r for p, r in zip(a, b)) / max(1, n), 4), "exact_agreement": round(sum(p == r for p, r in zip(ea, eb)) / max(1, n), 4),
            "kappa_yes": kappa(a, b), "kappa_exact": kappa(ea, eb), "shown_jaccard": round(sum(jac) / max(1, len(jac)), 4), "shown_identical_queries": same,
            "shown_kept_by_baseline_share": round(hit / max(1, kept), 4), "baseline_shown_lost": lost, "baseline_shown_total": hit + lost,
            "queries_with_list_baseline": sum(bool(shown(base[q], fam)) for q in qs), "queries_with_list_other": sum(bool(shown(other[q], fam)) for q in qs),
            "exact_share_baseline": round(sum(ea) / max(1, n), 4), "exact_share_other": round(sum(eb) / max(1, n), 4)}


def rows_of(got: dict, pool: dict[str, list[str]]) -> dict[str, list[dict]]:
    return {q: [{"qid": q, "cid": c, "z_rank": k, **got[q]["rows"][k]} for k, c in enumerate(pool[q], 1)] for q in got}


def usd_per_query() -> float:
    total: dict[str, float] = {}
    for x in (H.OUT / "rerank_raw.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(x)
        total[r["id"]] = total.get(r["id"], 0.0) + r.get("usd", 0.0)
    return round(sum(total.values()) / max(1, len(total)), 6)


def live(cl, ctx, pool, qs: list[str]) -> list[dict]:
    """Calls a teacher's new problem would make: normal price, measured time."""
    f = OUT / "live.jsonl"
    if f.exists():
        return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    out = []
    with f.open("a", encoding="utf-8") as o:
        for arm, make in (("thinking", lambda p: p), ("off", off)):
            for q in qs[:LIVE]:
                t = time.time()
                m = cl.messages.create(**make(B.params(B.prompt_for(ctx, q, pool[q]))))
                text = I.text_of(m)
                r = {"arm": arm, "qid": q, "seconds": round(time.time() - t, 2), "in": m.usage.input_tokens, "out": m.usage.output_tokens, "stop": m.stop_reason, "parsed": I.parse_reply(text, len(pool[q])) is not None,
                     "usd": (m.usage.input_tokens * LIVE_PRICE[0] + m.usage.output_tokens * LIVE_PRICE[1]) / 1e6}
                o.write(json.dumps(r) + "\n")
                o.flush()
                out.append(r)
                print(r, flush=True)
    return out


def main() -> None:
    if "--yes" not in sys.argv:
        sys.exit("refusing without --yes: announce the cap in COORDINATION.md first")
    OUT.mkdir(parents=True, exist_ok=True)
    qs = json.loads((BANK / SET / "queries.json").read_text(encoding="utf-8"))
    pool = {q: c for q, c in B.pool_dict().items() if q in set(qs)}
    assert len(pool) == len(qs)
    ctx, cl, fam = I.load_ctx(), I.client(), E.families()
    n_of = {q: len(pool[q]) for q in pool}
    H.CAP_USD = CAP_USD
    lv = live(cl, ctx, pool, sorted(pool))
    if not any(r["arm"] == "off" and r["parsed"] for r in lv):
        sys.exit("no parsable reply without thinking: stopping before the batch")
    spent = sum(r["usd"] for r in lv)
    H.OUT = BASE
    got, _ = H.run(cl, {}, n_of, "rerank", B.BATCH_PRICE, 0.0)
    base = rows_of(got, pool)
    base_cost = usd_per_query()
    H.OUT = OUT / "off"
    H.OUT.mkdir(parents=True, exist_ok=True)
    got, spent = H.run(cl, {q: off(B.params(B.prompt_for(ctx, q, pool[q]))) for q in pool}, n_of, "rerank", B.BATCH_PRICE, spent)
    no_think = rows_of(got, pool)
    off_cost = usd_per_query()
    # guard: reserve pairs, whose answers the prompt's author never saw
    pairs = json.loads((I.OUT / "reserve_pairs.json").read_text(encoding="utf-8"))
    H.OUT = OUT / "reserve"
    H.OUT.mkdir(parents=True, exist_ok=True)

    def one(p: dict) -> dict:
        body = f"CANDIDATE 1 (semester {ctx['sem'][p['cid']]}):\n{I.problem(ctx, p['cid'])}"
        return off(B.params(I.PROMPT.format(qs=ctx["sem"][p["qid"]], q=I.problem(ctx, p["qid"]), c=body)))

    got, spent = H.run(cl, {p["pid"]: one(p) for p in pairs}, {p["pid"]: 1 for p in pairs}, "rerank", B.BATCH_PRICE, spent)
    adj = load_answers()
    old = {r["pid"]: r["verdict"] for r in map(json.loads, filter(str.strip, (I.OUT / "reserve_label_haiku_low.jsonl").read_text(encoding="utf-8").splitlines()))}
    keep = [p for p in pairs if adj[(p["qid"], p["cid"])]["verdict"] != "review" and p["pid"] in got and p["pid"] in old]
    truth = [adj[(p["qid"], p["cid"])]["verdict"] in YES for p in keep]
    guard = {"pairs": len(keep), "note": "Against blind Opus, a model, small sample.", "kappa_thinking": kappa([old[p["pid"]] in YES for p in keep], truth), "kappa_off": kappa([got[p["pid"]]["rows"][1]["verdict"] in YES for p in keep], truth)}
    for name, v in (("thinking", lambda p: old[p["pid"]]), ("off", lambda p: got[p["pid"]]["rows"][1]["verdict"])):
        ex = [t for p, t in zip(keep, truth) if v(p) == "exact"]
        guard[f"exact_{name}"] = {"kept": len(ex), "yes": sum(ex)}

    def live_summary(arm: str) -> dict:
        s = [r for r in lv if r["arm"] == arm]
        mid = lambda k: sorted(r[k] for r in s)[len(s) // 2]
        mean = sum(r["usd"] for r in s) / max(1, len(s))
        return {"calls": len(s), "parsed": sum(r["parsed"] for r in s), "median_seconds": mid("seconds"), "median_in": mid("in"), "median_out": mid("out"), "mean_usd": round(mean, 6), "mean_krw": round(mean * KRW, 2)}

    rep = {"kind": "Development only. Agreement with the baseline, which is a working reference chosen by the company, not a proven standard.", "set": SET, "krw_per_usd_assumed": KRW,
           "off_vs_baseline": compare(base, no_think, fam), "guard_reserve": guard,
           "batch_cost": {"baseline_usd_per_query": base_cost, "off_usd_per_query": off_cost, "baseline_krw": round(base_cost * KRW, 2), "off_krw": round(off_cost * KRW, 2)},
           "live": {arm: live_summary(arm) for arm in ("thinking", "off")}}
    # the ceiling, only if money remains
    H.OUT = OUT / "repeat"
    H.OUT.mkdir(parents=True, exist_ok=True)
    room = CAP_USD - spent
    if room > base_cost * len(pool) * 1.3 or (H.OUT / "rerank_raw.jsonl").exists():
        got, spent = H.run(cl, {q: B.params(B.prompt_for(ctx, q, pool[q])) for q in pool}, n_of, "rerank", B.BATCH_PRICE, spent)
        rep["repeat_vs_baseline"] = compare(base, rows_of(got, pool), fam)
    else:
        rep["repeat_vs_baseline"] = f"not run: {room:.3f} left of the cap"
    rep["usd_this_run"] = round(spent, 3)
    REPORT.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
