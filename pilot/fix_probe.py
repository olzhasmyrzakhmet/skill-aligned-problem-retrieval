"""Post-hoc probes for fixing the isomorph problem (deviation 81). Exploratory: never touches gate.json or gold_eval.json."""
import json
import re
from concurrent.futures import ThreadPoolExecutor

import anthropic
import numpy as np
import polars as pl

from pilot import config as C
from pilot.check_judgments import GOLD
from pilot.eval_gold import evaluate, final_grades, top_lists
from pilot.gold_sensitivity import tsvs
from pilot.judge_api import load_key
from pilot.pools import nbrs_path

DEPTH = 50
SYS = ("Z_txt", "L_txt", "C_co24", "C_co", "M_gate")
PROMPT = """You rank practice problems for a Korean maths teacher. For the QUERY and each numbered CANDIDATE, grade 0-3: 3 = same intention AND same decisive technique; 2 = same intention, different technique, or same technique with a closely related intention; 1 = same topic only; 0 = different topic or unusable. Same story alone never raises the grade; a different story with the same idea is 3. Also set template=1 if the candidate is the same template as the query with only numbers or names changed, or a copy.
Return one line per candidate and nothing else: number<TAB>grade<TAB>template

QUERY:
{q}

{c}"""


def mask(t: str) -> str:
    t = re.sub(r"\d+(\.\d+)?", "0", t or "")
    t = re.sub(r"[A-Za-z]+", "a", t)
    return re.sub(r"[\s\W_]+", "", t)


def grams(t: str, n: int = 4) -> set[str]:
    m = mask(t)
    return {m[i:i + n] for i in range(max(len(m) - n + 1, 1))}


def jac(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(len(a | b), 1)


def auc(y, s) -> float:
    y, s = np.asarray(y, bool), np.asarray(s, float)
    r = s.argsort().argsort() + 1
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def best_thr(y, s) -> float:
    y, s = np.asarray(y, bool), np.asarray(s, float)
    best, thr = -1.0, 1.0
    for t in np.quantile(s, np.linspace(0.3, 0.99, 70)):
        p = s >= t
        tp = (p & y).sum()
        f1 = 2 * tp / max(p.sum() + y.sum(), 1)
        if f1 > best:
            best, thr = f1, float(t)
    return thr


def rerank_one(client, q: str, cids: list[str], txt: dict[str, str], zr: dict[str, int]) -> tuple[str, list[str], float]:
    body = "\n\n".join(f"CANDIDATE {i + 1}:\n{txt.get(c, '')[:1200]}" for i, c in enumerate(cids))
    m = client.messages.create(model="claude-haiku-5-5", max_tokens=4000, output_config={"effort": "medium"},
                               messages=[{"role": "user", "content": PROMPT.format(q=txt.get(q, "")[:1200], c=body)}])
    t = "".join(b.text for b in m.content if b.type == "text")
    got = {}
    for ln in t.splitlines():
        p = re.match(r"\s*(\d+)\s+([0-3])\s+([01])\s*$", ln)
        if p and 1 <= int(p[1]) <= len(cids):
            got[cids[int(p[1]) - 1]] = (int(p[2]), int(p[3]))
    order = sorted(cids, key=lambda c: (got.get(c, (0, 1))[1], -got.get(c, (0, 1))[0], zr.get(c, 999)))
    return q, order, (m.usage.input_tokens * 0.10 + m.usage.output_tokens * 0.50) / 1e6


def main() -> None:
    cands = json.loads(C.GOLD_CANDS.read_text(encoding="utf-8"))["primary_36"]
    txt = dict(pl.read_parquet(C.PILOT_DIR / "ocr_prob.parquet").select("id", "text").iter_rows())
    j = final_grades(pl.read_parquet(GOLD / "gold_judgments.parquet"))
    lists = {s: top_lists(pl.read_parquet(nbrs_path(s)), depth=DEPTH) for s in SYS}
    G = {t: grams(txt.get(t, "")) for t in txt}
    pairs = j.select("qid", "cid", (pl.col("isomorph") | pl.col("copy")).alias("y")).rows()
    sc = np.array([jac(G[q], G[c]) for q, c, _ in pairs])
    y = np.array([p[2] for p in pairs])
    qs = np.array([p[0] for p in pairs])
    res: dict = {"detector_auc": auc(y, sc), "share_flagged": float(y.mean())}
    thr = {q: best_thr(y[qs != q], sc[qs != q]) for q in cands}
    pred = np.array([sc[i] >= thr.get(qs[i], np.inf) for i in range(len(sc))])
    inq = np.isin(qs, cands)
    tp = (pred & y & inq).sum()
    res |= {"precision": float(tp / max((pred & inq).sum(), 1)), "recall": float(tp / max((y & inq).sum(), 1)), "thr_median": float(np.median(list(thr.values())))}
    filt = {}
    for s in SYS:
        filt[f"{s}+filter"] = {q: [c for c in lists[s].get(q, []) if jac(G[q], G.get(c, set())) < thr[q]][:5] for q in cands}
    load_key()
    client = anthropic.Anthropic()
    pool = {q: j.filter(pl.col("qid") == q)["cid"].to_list() for q in cands}
    with ThreadPoolExecutor(4) as ex:
        out = list(ex.map(lambda q: rerank_one(client, q, pool[q], txt, {c: i for i, c in enumerate(lists["Z_txt"].get(q, []))}), cands))
    res["haiku_usd_per_query"] = round(sum(o[2] for o in out) / len(out), 5)
    every = {s: {q: lists[s].get(q, [])[:5] for q in cands} for s in SYS} | filt | {"Haiku_pool": {o[0]: o[1] for o in out}}
    g = tsvs("G")
    jg = j.with_columns(pl.col("pair_id").map_elements(lambda p: float(g[p][1]), return_dtype=pl.Float64).alias("final"),
                        pl.col("pair_id").map_elements(lambda p: g[p][2] == "1", return_dtype=pl.Boolean).alias("isomorph"),
                        pl.col("pair_id").map_elements(lambda p: g[p][3] == "1", return_dtype=pl.Boolean).alias("copy"))
    for name, jj in (("claude", j), ("gpt", jg)):
        r, _ = evaluate(jj, every, cands, star="Z_txt")
        res[name] = {s: {k: round(r["systems"][s][k], 3) for k in ("ndcg_primary", "ndcg_with_iso", "p5_primary", "judged_at5", "isomorph_rate_top5")} for s in every}
        res[name + "_delta_vs_Z_txt"] = {s: {k: round(v["primary"][k], 3) for k in ("delta", "ci_lo", "ci_hi", "p_gt0")} for s, v in r["delta"].items()}
    (C.RES_DIR / "fix_probe.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print({k: res[k] for k in ("detector_auc", "share_flagged", "precision", "recall", "thr_median", "haiku_usd_per_query")})
    for n in ("claude", "gpt"):
        print(n)
        for s, v in res[n].items():
            print(" ", s, v)
        print(" delta (minus: Z_txt better)", {s: res[n + "_delta_vs_Z_txt"][s] for s in ("Z_txt+filter", "Haiku_pool", "L_txt+filter", "C_co24")})


if __name__ == "__main__":
    main()
