"""Z_fig (deviation 88 e): pull the Kaggle embedding job, build Z_fig neighbours with the Z_txt eligibility, compare with Z_txt.

python -m bank.zfig_finish [--wait]

--wait polls the kernel (every 5 min, up to 3 h), then waits for results/pilot/bank_eval_extra.json (the judged analogs of the
extra pool), then runs everything. Steps: pull + ledger row (job bankzfig), Z_fig = Z_txt rows with the figure-item rows replaced,
top-20 for the 40 evaluation queries (eligible: other sib_cluster / dup_group, 5-gram Jaccard < 0.90, OCR >= 20 chars),
judge the Z_fig top-5 pairs not yet judged (A/B/C, pool zfig), report to results/pilot/bank_eval_zfig.json and the key
e_zfig of results/pilot/bank_eval_extra.json.
"""
import argparse
import json
import subprocess
import sys
import time

import numpy as np
import polars as pl

from bank import eval as E
from bank.fetch import BANK
from bank.kjob_bank import ZFIG_PATH
from bank.neighbours import NEAR_COPY_J, eligible_block, ngram_matrix
from pilot import kjob as K
from pilot.eval_gold import evaluate

TOP = 20


def analog_recall(analogs: dict[str, set[str]], tops: dict[str, list[str]], k: int) -> dict:
    """Pooled share of judged analogs found in the first k of each query's list, and the mean of per-query shares."""
    tot = hit = 0
    per = []
    for q, a in analogs.items():
        if not a:
            continue
        h = len(a & set(tops.get(q, [])[:k]))
        tot += len(a)
        hit += h
        per.append(h / len(a))
    return {"k": k, "analogs": tot, "pooled": hit / tot if tot else None, "per_query_mean": float(np.mean(per)) if per else None, "queries": len(per)}


def build_zfig() -> tuple[np.ndarray, np.ndarray, list[str], int]:
    ids = (BANK / "emb" / "ids.txt").read_text(encoding="utf-8").split("\n")
    D, Q = np.load(BANK / "emb" / "Z_txt.npy").copy(), np.load(BANK / "emb" / "Z_txt.q.npy").copy()
    sub = (ZFIG_PATH / "ids.txt").read_text(encoding="utf-8").split("\n")
    row = {i: k for k, i in enumerate(ids)}
    dn, qn = np.load(ZFIG_PATH / "Z_txt.npy"), np.load(ZFIG_PATH / "Z_txt.q.npy")
    assert len(sub) == dn.shape[0] == qn.shape[0] and not np.isnan(dn).any() and not np.isnan(qn).any()
    for k, i in enumerate(sub):
        D[row[i]], Q[row[i]] = dn[k], qn[k]
    return D, Q, ids, len(sub)


def zfig_top(qs: list[str], D: np.ndarray, Q: np.ndarray, ids: list[str]) -> dict[str, list[str]]:
    items = pl.read_parquet(BANK / "items.parquet").select("id", "sib_cluster", "dup_group")
    ocr = pl.read_parquet(BANK / "ocr_prob.parquet").select("id", "text")
    df = pl.DataFrame({"id": ids}).join(items, on="id", how="left").join(ocr, on="id", how="left").with_columns(pl.col("text").fill_null(""))
    sib, dup = df["sib_cluster"].to_numpy(), df["dup_group"].to_numpy()
    usable = np.array([len(t) >= E.MIN_CHARS for t in df["text"].to_list()])
    X = ngram_matrix(df["text"].to_list())
    n_gram = np.asarray(X.sum(1)).ravel()
    row = {i: k for k, i in enumerate(ids)}
    out = {}
    for q in qs:
        r = row[q]
        s = Q[r] @ D.T
        ok = eligible_block(slice(r, r + 1), X, n_gram, sib, dup)[0] & usable
        s[~ok] = -np.inf
        top = np.argsort(-s)[:TOP]
        out[q] = [ids[c] for c in top if np.isfinite(s[c])]
    return out


def wait_for_kernel(limit_h: float = 3.0) -> None:
    t = time.time()
    while time.time() - t < limit_h * 3600:
        s = K.status("bankzfig").lower()
        if "complete" in s:
            return
        if "error" in s or "cancel" in s:
            raise SystemExit(f"bankzfig ended badly: {s[-200:]}")
        time.sleep(300)
    raise SystemExit("bankzfig timed out after 3 h")


def wait_for_extra(limit_h: float = 6.0) -> None:
    t = time.time()
    while not (E.RES / "bank_eval_extra.json").exists():
        if time.time() - t > limit_h * 3600:
            raise SystemExit("bank_eval_extra.json never appeared")
        time.sleep(120)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", action="store_true")
    a = ap.parse_args()
    if a.wait:
        wait_for_kernel()
        wait_for_extra()
    r = subprocess.run([sys.executable, "-m", "bank.kjob_bank", "pull", "bankzfig"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(r.stdout[-800:], r.stderr[-400:], flush=True)
    if r.returncode:
        raise SystemExit("pull failed")
    ledger = [json.loads(x) for x in K.LEDGER.read_text(encoding="utf-8").splitlines() if x.strip()]
    wall = sum(x["wall_h"] for x in ledger if x["job"] == "bankzfig")
    print("bankzfig T4 hours (ledger)", wall, "cap 0.5", flush=True)
    d = E.load_all()
    qs = E.load_queries()
    geo = [q for q in qs if d["sem"][q] in E.GEOMETRY]
    D, Q, ids, n_fig = build_zfig()
    top_fig = zfig_top(qs, D, Q, ids)
    rule = json.loads((E.EVAL / "rankings_rule.json").read_text(encoding="utf-8"))
    extra = json.loads((E.EVAL / "rankings_extra.json").read_text(encoding="utf-8"))
    z20 = {q: g.sort("z_rank")["cid"].to_list()[:TOP] for (q,), g in d["rr"].filter(pl.col("qid").is_in(qs)).group_by("qid")}
    lists = {**extra, "Z_fig": {q: top_fig[q][:5] for q in qs}}
    known = E.pairs_of({k: v for k, v in extra.items()})
    new = [p for p in E.pairs_of({"Z_fig": lists["Z_fig"]}) if p[0] not in {x[0] for x in known}]
    print("Z_fig top-5 pairs not yet judged:", len(new), flush=True)
    E.judge_pairs(E.client(), new, "zfig", d["text"])
    allp = E.pairs_of(lists)
    j = E.judgment_frame(["rule", "extra", "zfig"], allp)
    assert j.height == len(allp)
    flag = {(q, c) for q, c, i, cp in j.select("qid", "cid", "isomorph", "copy").iter_rows() if i or cp}
    def analogs(sub: list[str], pools: list[str]) -> dict[str, set[str]]:
        jj = E.judgment_frame(pools, allp)
        return {q: {c for qq, c, f in jj.select("qid", "cid", "final").iter_rows() if qq == q and f >= 2 and (q, c) not in flag} for q in sub}
    out: dict = {"z_fig_items_re_embedded": n_fig, "t4_hours_ledger": wall, "cap_t4_hours": 0.5,
                 "top20_overlap_with_Z_txt_mean": float(np.mean([len(set(top_fig[q]) & set(z20[q])) / TOP for q in qs])),
                 "top5_overlap_with_Z_txt_mean": E.overlap5({q: top_fig[q] for q in qs}, {q: z20[q] for q in qs}),
                 "note_recall": "judged analogs = final>=2 and not flagged by a judge, from the rule, extra and Z_fig pools. Rule/extra pairs all come from the Z_txt "
                                "top-20, so Z_txt recall on those is 100% by construction; the Z_fig-only top-5 pairs are the only candidates outside it."}
    for name, sub in (("all", qs), ("geometry_heavy", geo), ("others", [q for q in qs if q not in set(geo)])):
        an_old = analogs(sub, ["rule", "extra"])
        an_all = analogs(sub, ["rule", "extra", "zfig"])
        out[name] = {"analogs_rule_extra": sum(map(len, an_old.values())), "analogs_incl_zfig_pool": sum(map(len, an_all.values())),
                     "recall_top20_rule_extra_analogs": {"Z_txt": analog_recall(an_old, z20, TOP), "Z_fig": analog_recall(an_old, top_fig, TOP)},
                     "recall_top5_rule_extra_analogs": {"Z_txt": analog_recall(an_old, z20, 5), "Z_fig": analog_recall(an_old, top_fig, 5)},
                     "recall_top20_all_judged_analogs": {"Z_txt": analog_recall(an_all, z20, TOP), "Z_fig": analog_recall(an_all, top_fig, TOP)},
                     "new_analogs_found_only_by_Z_fig_top5": sum(len({c for c in lists["Z_fig"][q] if c in an_all[q]} - set(z20[q])) for q in sub),
                     "ndcg_top5_union_pool": E.summarise(j, {k: lists[k] for k in ("Z_txt", "R20", "Z_fig")}, sub, "Z_fig", "Z_txt")}
    out["usd_anthropic_all_stages_so_far"] = round(E.spent_usd(), 2)
    (E.RES / "bank_eval_zfig.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    ex = E.RES / "bank_eval_extra.json"
    if ex.exists():
        cur = json.loads(ex.read_text(encoding="utf-8"))
        cur["e_zfig"] = out
        ex.write_text(json.dumps(cur, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()
