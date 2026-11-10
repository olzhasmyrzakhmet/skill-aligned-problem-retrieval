"""Precision fix R20+D (deviation 95). Reuses bank/eval.py (judging, ids, statistics), bank/improve.py (T2 prompt and parser),
pilot/fix_probe.py (mask, grams, jac) and bank/precision_why.py (the good / template / wrong reading).

python -m bank.precision_fix dev_t2      T2 on the displayed candidates of the three development sets (raw kept)
python -m bank.precision_fix dev         features, detector tables, leave-one-set-out, wrong grade-2 signals -> results/pilot/precision_fix_dev.json
python -m bank.precision_fix freeze      write results/pilot/precision_fix_frozen.txt (timestamp) BEFORE any fresh query is touched
python -m bank.precision_fix queries     40 fresh queries (prefix bank-eval4) -> data/bank/eval4/queries.json
python -m bank.precision_fix rank        R20 and R20+D displayed top-5 for the fresh queries (T2 calls) -> data/bank/eval4/rankings.json
python -m bank.precision_fix judge       judges A, B (+C) blind with crops on the union pool
python -m bank.precision_fix report      four adoption conditions -> results/pilot/bank_precision_fix.json
python -m bank.precision_fix full        detector over the whole bank (resumable) -> data/bank/rerank_final.parquet  (only if ADOPTED)

Anthropic spend of this task is logged in data/bank/eval4/usage.jsonl and capped at CAP_USD.
"""
import argparse
import concurrent.futures as cf
import datetime as dt
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

from bank import eval as ev
from bank import improve as imp
from bank import rerank
from bank.fetch import BANK
from pilot import config as C
from pilot.fix_probe import grams, jac
from pilot.gold_packets import pair_id

EVAL4 = BANK / "eval4"
RES = C.RES_DIR
FROZEN = RES / "precision_fix_frozen.txt"
PREFIX = "bank-eval4"
N_QUERIES = 40
CAP_USD = 9.0
KRW_PER_USD = 1450
SHOW = 5          # displayed list length (top-5 of the similar section)
BLOCK = 5         # T2 is called on blocks of this many similar candidates
MAX_BLOCKS = 4
DEV_SETS = {"eval": ["rule", "extra", "disp", "zfig"], "eval2": ["nt"], "eval3": ["co"]}

# Adoption conditions of deviation 95
MIN_GOOD = 0.70
MIN_GAIN = 0.05
MAX_NO_ANALOG = 0.15
MAX_NDCG_DROP = 0.02

# Judging and spend accounting of bank/eval.py write into this task's own folder and obey this task's cap.
ev.EVAL = EVAL4
ev.USAGE = EVAL4 / "usage.jsonl"
ev.CAP_USD = CAP_USD
ev.EST_USD.update({"t2": 0.0006})


# ----------------------------------------------------------------------------- pure parts
def category(final: float, flagged: bool) -> str:
    """precision_why reading: template (judge flag) / good (final >= 2) / wrong."""
    return "template" if flagged else ("good" if final >= 2 else "wrong")


def prf(pred: list[bool], truth: list[bool]) -> dict:
    tp = sum(p and t for p, t in zip(pred, truth))
    np_, nt = sum(pred), sum(truth)
    return {"n": len(pred), "flagged": np_, "truth": nt, "both": tp, "precision": tp / np_ if np_ else None, "recall": tp / nt if nt else None}


def f1(m: dict) -> float:
    p, r = m["precision"], m["recall"]
    return 0.0 if not p or not r else 2 * p * r / (p + r)


def rule_flags(rows: list[dict], jac_thr: float | None, use_t2: bool, grade3_only: bool = True) -> list[bool]:
    """Chosen family: Haiku flag OR (grade 3 AND (T2 OR jaccard >= thr)). jac_thr None = jaccard unused; use_t2 False = T2 unused."""
    out = []
    for r in rows:
        sig = (use_t2 and bool(r["t2"])) or (jac_thr is not None and r["jac"] >= jac_thr)
        out.append(bool(r["haiku"]) or ((r["grade"] == 3 or not grade3_only) and sig))
    return out


def best_jac_thr(rows: list[dict], truth_key: str = "y_or", use_t2: bool = True, grid: list[float] | None = None) -> float | None:
    """Jaccard threshold maximising F1 of rule_flags against the truth on `rows`; None if no threshold beats the rule without jaccard."""
    ys = [r[truth_key] for r in rows]
    best, thr = f1(prf(rule_flags(rows, None, use_t2), ys)), None
    for t in (grid if grid is not None else [x / 100 for x in range(30, 96, 5)]):
        v = f1(prf(rule_flags(rows, t, use_t2), ys))
        if v > best + 1e-9:
            best, thr = v, t
    return thr


def display_list(similar: list[str], flagged: set[str], n: int = SHOW) -> list[str]:
    """First n similar candidates the detector did not flag (flagged ones go to the same-template section)."""
    return [c for c in similar if c not in flagged][:n]


def good_share(lists: dict[str, list[str]], good: dict[tuple[str, str], bool], qids: list[str]) -> float:
    n = h = 0
    for q in qids:
        for c in lists.get(q, []):
            n += 1
            h += good[(q, c)]
    return h / n if n else float("nan")


def paired_diff_ci(a: dict[str, list[str]], b: dict[str, list[str]], good: dict[tuple[str, str], bool], qids: list[str],
                   n_boot: int = 10000, seed: int = 0) -> dict:
    """Pooled displayed good share of a minus b; bootstrap over queries (the same resampled queries for both systems)."""
    ga = np.array([[sum(good[(q, c)] for c in a.get(q, [])), len(a.get(q, []))] for q in qids], float)
    gb = np.array([[sum(good[(q, c)] for c in b.get(q, [])), len(b.get(q, []))] for q in qids], float)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        ix = rng.integers(0, len(qids), len(qids))
        sa, sb = ga[ix].sum(0), gb[ix].sum(0)
        if sa[1] and sb[1]:
            d.append(sa[0] / sa[1] - sb[0] / sb[1])
    pt = ga[:, 0].sum() / ga[:, 1].sum() - gb[:, 0].sum() / gb[:, 1].sum()
    return {"delta": float(pt), "ci_lo": float(np.quantile(d, 0.025)), "ci_hi": float(np.quantile(d, 0.975))}


def adopt_rule(good_d: float, gain: float, gain_ci_lo: float, no_analog: float, ndcg_diff: float) -> dict:
    r = {"c1_good_share": good_d >= MIN_GOOD, "c2_gain": gain >= MIN_GAIN and gain_ci_lo > 0, "c3_no_analog": no_analog <= MAX_NO_ANALOG,
         "c4_ndcg": ndcg_diff >= -MAX_NDCG_DROP}
    r["adopt"] = all(r.values())
    return r


# ----------------------------------------------------------------------------- data
def load_sets() -> dict[str, list[str]]:
    return {"eval": json.loads((BANK / "eval" / "queries.json").read_text(encoding="utf-8"))["queries"],
            "eval2": json.loads((BANK / "eval2" / "queries.json").read_text(encoding="utf-8"))["fresh"],
            "eval3": json.loads((BANK / "eval3" / "queries.json").read_text(encoding="utf-8"))["queries"]}


def similar_lists(rr: pl.DataFrame, qids: list[str]) -> dict[str, list[dict]]:
    """Per query the rows of the 'similar' section (grade >= 2, Haiku template 0) in new_rank order (bank/answer.display)."""
    out = {}
    for q, g in rr.filter(pl.col("qid").is_in(qids)).group_by("qid"):
        out[q[0]] = g.sort("new_rank").filter((pl.col("grade") >= 2) & (pl.col("template") == 0)).to_dicts()
    return out


def read_judged(setname: str, pairs: list[tuple[str, str, str]]) -> pl.DataFrame:
    """Like ev.judgment_frame but also keeps the flags of A and B separately (for the AND version)."""
    folder = BANK / setname
    rows = []
    for pid, q, c in pairs:
        got = {}
        for pool in DEV_SETS.get(setname, ["pool"]):
            for j in "ABC":
                v = ev.read_valid(folder / "judg" / pool / f"{j}.tsv").get(pid)
                if v and j not in got:
                    got[j] = v
        if "A" not in got or "B" not in got:
            continue
        a, b = int(got["A"][1]), int(got["B"][1])
        cg = int(got["C"][1]) if "C" in got else None
        fa, fb = got["A"][2] == "1" or got["A"][3] == "1", got["B"][2] == "1" or got["B"][3] == "1"
        rows.append({"qid": q, "cid": c, "a": a, "b": b, "final": ev.final_grade(a, b, cg), "y_or": fa or fb, "y_and": fa and fb})
    return pl.DataFrame(rows)


def z_scores(pairs: list[tuple[str, str]]) -> dict[tuple[str, str], float]:
    ids = (BANK / "emb" / "ids.txt").read_text(encoding="utf-8").split()
    pos = {i: k for k, i in enumerate(ids)}
    Z = np.load(BANK / "emb" / "Z_txt.npy", mmap_mode="r")
    Q = np.load(BANK / "emb" / "Z_txt.q.npy", mmap_mode="r")
    return {(q, c): float(np.dot(Q[pos[q]], Z[pos[c]])) for q, c in pairs}


def t2_calls(items: dict[str, tuple[str, list[str]]], text: dict[str, str], stage: str, template: str | None = None) -> dict[str, dict]:
    """One T2 call per item {key: (qid, candidate ids)} (frozen prompt of results/pilot/t2_prompt.txt), up to 3 tries."""
    template = template or imp.load_frozen_t2()
    cl = ev.client()
    if ev.spent_usd() + 0.0006 * len(items) > CAP_USD:
        raise SystemExit("T2 would pass the cap")

    def one(q: str, cids: list[str]) -> dict:
        prompt = imp.t2_prompt(text[q], [text[c] for c in cids], template)
        tin = tout = 0
        flags = None
        last = ""
        for _ in range(imp.T2_TRIES):
            m = cl.messages.create(model=rerank.MODEL, max_tokens=imp.T2_MAX_TOKENS, thinking={"type": "disabled"}, output_config={"effort": "low"},
                                   messages=[{"role": "user", "content": prompt}])
            tin, tout = tin + m.usage.input_tokens, tout + m.usage.output_tokens
            usd = (m.usage.input_tokens * imp.LIST_PRICE[0] + m.usage.output_tokens * imp.LIST_PRICE[1]) / 1e6
            EVAL4.mkdir(parents=True, exist_ok=True)
            with ev.USAGE.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"id": q, "kind": "t2", "stage": stage, "model": rerank.MODEL, "in": m.usage.input_tokens,
                                    "out": m.usage.output_tokens, "usd": round(usd, 5)}) + "\n")
            last = "".join(b.text for b in m.content if b.type == "text")
            flags = imp.parse_t2(last, len(cids)) if m.stop_reason != "max_tokens" else None
            if flags:
                break
        return {"cids": cids, "flags": flags, "in": tin, "out": tout, "reply": last[:600]}

    with cf.ThreadPoolExecutor(8) as ex:
        futs = {k: ex.submit(one, q, c) for k, (q, c) in items.items()}
        return {k: f.result() for k, f in futs.items()}


# ----------------------------------------------------------------------------- stage dev_t2
def stage_dev_t2() -> None:
    rr = pl.read_parquet(BANK / "rerank.parquet")
    text, _ = rerank.load_inputs(None)
    path = EVAL4 / "dev_t2_raw.json"
    raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for s, qs in load_sets().items():
        sim = similar_lists(rr, qs)
        todo = {q: (q, [r["cid"] for r in sim[q][:SHOW]]) for q in qs if sim.get(q) and q not in raw}
        if todo:
            print(s, "T2 calls", len(todo), flush=True)
            raw |= t2_calls(todo, text, "dev_t2")
            EVAL4.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    print("done", len(raw), "queries; invalid replies", sum(r["flags"] is None for r in raw.values()), "spent", round(ev.spent_usd(), 3))


def dev_frame() -> pl.DataFrame:
    """One row per displayed result of the three development sets with judged grade/flags and all features."""
    rr = pl.read_parquet(BANK / "rerank.parquet")
    ocr = dict(pl.read_parquet(BANK / "ocr_prob.parquet").select("id", "text").iter_rows())
    raw = json.loads((EVAL4 / "dev_t2_raw.json").read_text(encoding="utf-8"))
    rows = []
    for s, qs in load_sets().items():
        sim = similar_lists(rr, qs)
        pairs = [(pair_id(q, r["cid"]), q, r["cid"]) for q in qs for r in sim.get(q, [])[:SHOW]]
        j = {(r["qid"], r["cid"]): r for r in read_judged(s, pairs).iter_rows(named=True)}
        for q in qs:
            for pos, r in enumerate(sim.get(q, [])[:SHOW], 1):
                x = j[(q, r["cid"])]
                t2 = raw[q]["flags"]
                rows.append({"set": s, "qid": q, "cid": r["cid"], "pos": pos, "grade": r["grade"], "haiku": int(r["template"]), "z_rank": r["z_rank"],
                             "n_sim": len(sim[q]), "final": x["final"], "a": x["a"], "b": x["b"], "y_or": x["y_or"], "y_and": x["y_and"],
                             "t2": None if t2 is None else t2[pos - 1],
                             "jac": jac(grams(ocr.get(q, "")), grams(ocr.get(r["cid"], "")))})
    d = pl.DataFrame(rows)
    z = z_scores(list(zip(d["qid"], d["cid"])))
    return d.with_columns(pl.Series("z", [z[(q, c)] for q, c in zip(d["qid"], d["cid"])]),
                          pl.struct("final", "y_or").map_elements(lambda s: category(s["final"], s["y_or"]), return_dtype=pl.String).alias("cat"))


# ----------------------------------------------------------------------------- effort-low second reading (signal for wrong grade-2 results)
def low_grades(raw_path: Path, nbrs: dict) -> dict[tuple[str, str], tuple[int, int]]:
    """{(qid, cid): (grade, template)} from valid effort-low replies of a raw jsonl (the same frozen prompt, bank/rerank.py)."""
    out = {}
    for ln in (raw_path.read_text(encoding="utf-8").splitlines() if raw_path.exists() else []):
        r = json.loads(ln)
        if r.get("ok") and r["qid"] in nbrs:
            _, got = rerank.parse_response(r["text"], len(nbrs[r["qid"]]))
            for i, (c, _) in enumerate(nbrs[r["qid"]]):
                out[(r["qid"], c)] = got[i + 1]
    return out


PROMPT_V2_HEAD = (
    "You rank practice problems for a Korean maths teacher. The product looks for TRANSFER: a genuinely different problem in which the same idea "
    "and technique apply. For the QUERY and each numbered CANDIDATE, grade 0-3: 3 = a different problem (other setting, structure or quantity asked) "
    "where the same intention AND the same decisive technique transfer; 2 = same intention, different technique, or same technique with a closely "
    "related intention; 1 = same topic only; 0 = different topic or unusable, OR the same template. Same template = the same solution steps with only "
    "numbers, names, labels or wording changed (a re-numbered or re-worded copy): grade 0 and template=1. Same story alone never raises the grade; "
    "a different story with the same idea is 3.\n")
PROMPT_V2 = PROMPT_V2_HEAD + rerank.PROMPT[rerank.PROMPT.index("Return exactly these lines"):]


def run_low(qids: list[str], raw_path: Path, stage: str, rounds: int = 3, v2: bool = False) -> None:
    """The rerank prompt (v1 frozen, or v2 with `v2`) through Message Batches for `qids`: effort low for v1, medium for v2;
    invalid replies are retried (up to `rounds`)."""
    text, nbrs = rerank.load_inputs(None)
    cl = ev.client()
    done = {q for q, _ in low_grades(raw_path, nbrs)}
    for rnd in range(rounds):
        todo = [q for q in qids if q not in done and q in nbrs]
        if not todo:
            break
        ev.guard("low", len(todo))
        reqs = {}
        for q in todo:
            body = "\n\n".join(f"CANDIDATE {i + 1}:\n{text.get(c, '')}" for i, (c, _) in enumerate(nbrs[q]))
            prompt = PROMPT_V2.format(q=text.get(q, ""), c=body) if v2 else rerank.prompt_for(q, text, nbrs)
            p = rerank.request(q, prompt)["params"]
            if not v2:
                p["output_config"] = {"effort": "low"}
            reqs[q] = ("low", p)
        res = ev.run_batch(cl, reqs, f"{stage}-r{rnd + 1}")
        with raw_path.open("a", encoding="utf-8") as f:
            for q in todo:
                r = res.get(q)
                rec = {"qid": q, "effort": "low", "ok": False, "text": "", "in": 0, "out": 0}
                if r:
                    rec |= {"text": r["text"], "in": r["in"], "out": r["out"], "stop": r["stop"],
                            "ok": r["stop"] != "max_tokens" and rerank.parse_response(r["text"], len(nbrs[q])) is not None}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if rec["ok"]:
                    done.add(q)
    print("low valid", len(done & set(qids)), "of", len(qids), "spent", round(ev.spent_usd(), 3), flush=True)


def stage_dev_low() -> None:
    """Effort-low rerank of the development queries of eval2 and eval3 (eval has it already in data/bank/eval/low_raw.jsonl)."""
    sets = load_sets()
    run_low(sets["eval2"] + sets["eval3"], EVAL4 / "dev_low_raw.jsonl", "dev_low")


def stage_dev_v2() -> None:
    """Prompt v2 (same-template problems get grade 0, template 1; deviation 96) at effort medium on the development queries only."""
    qs = [q for v in load_sets().values() for q in v]
    run_low(qs, EVAL4 / "dev_v2_raw.jsonl", "dev_v2", v2=True)


def dev_low_map() -> dict[tuple[str, str], tuple[int, int]]:
    _, nbrs = rerank.load_inputs(None)
    return low_grades(BANK / "eval" / "low_raw.jsonl", nbrs) | low_grades(EVAL4 / "dev_low_raw.jsonl", nbrs)


# ----------------------------------------------------------------------------- systems: R20, R20+D, rerank v2 (development and test)
POOLS = [BANK / "eval" / "judg" / x for x in DEV_SETS["eval"]] + [BANK / "eval2" / "judg" / "nt", BANK / "eval3" / "judg" / "co"]
T2_CACHE = EVAL4 / "t2_cache.json"


def judged_lookup(pairs: list[tuple[str, str, str]], pools: list[Path]) -> dict[tuple[str, str], dict]:
    """{(qid, cid): {final, y_or, y_and}} for the pairs judged by A and B in any of the pool folders (first hit wins)."""
    cache = {p: {j: ev.read_valid(p / f"{j}.tsv") for j in "ABC"} for p in pools}
    out = {}
    for pid, q, c in pairs:
        got = {}
        for p in pools:
            for j in "ABC":
                v = cache[p][j].get(pid)
                if v and j not in got:
                    got[j] = v
        if "A" in got and "B" in got:
            a, b = int(got["A"][1]), int(got["B"][1])
            fa, fb = got["A"][2] == "1" or got["A"][3] == "1", got["B"][2] == "1" or got["B"][3] == "1"
            out[(q, c)] = {"final": ev.final_grade(a, b, int(got["C"][1]) if "C" in got else None), "y_or": fa or fb, "y_and": fa and fb}
    return out


def order_rows(rows: list[dict]) -> list[dict]:
    """The bank's order (bank/rerank.order_candidates): template last, grade descending, z_rank."""
    return rerank.order_candidates(rows)


def similar_of(rows: list[dict]) -> list[dict]:
    return [r for r in order_rows(rows) if r["grade"] >= 2 and not r["template"]]


def t2_cache() -> dict[str, int]:
    return json.loads(T2_CACHE.read_text(encoding="utf-8")) if T2_CACHE.exists() else {}


def seed_t2_cache() -> None:
    """Flags already measured on the development sets (first block per query and the later blocks)."""
    cache = t2_cache()
    for name in ("dev_t2_raw.json", "dev_t2_full_raw.json"):
        for k, r in json.loads((EVAL4 / name).read_text(encoding="utf-8")).items():
            if r["flags"]:
                for c, f in zip(r["cids"], r["flags"]):
                    cache[f"{k.split('|')[0]}|{c}"] = f
    T2_CACHE.write_text(json.dumps(cache), encoding="utf-8")


def ensure_t2(wanted: dict[str, list[str]], text: dict[str, str], stage: str) -> dict[str, int]:
    """T2 flags for the wanted candidates (blocks of BLOCK), calling the API only for those missing from the cache."""
    cache = t2_cache()
    items = {}
    for q, cs in wanted.items():
        miss = [c for c in cs if f"{q}|{c}" not in cache]
        for b in range(0, len(miss), BLOCK):
            items[f"{q}|{b}"] = (q, miss[b:b + BLOCK])
    if items:
        for k, r in t2_calls(items, text, stage).items():
            for c, f in zip(r["cids"], r["flags"] or [0] * len(r["cids"])):  # an invalid reply after 3 tries counts as not flagged
                cache[f"{k.split('|')[0]}|{c}"] = f
        T2_CACHE.write_text(json.dumps(cache), encoding="utf-8")
    return cache


def query_rows(rr: pl.DataFrame, qids: list[str]) -> dict[str, list[dict]]:
    """Per query its 20 neighbours with the v1 (frozen R20) grade/template: cid, z_rank, grade, template."""
    out = {}
    for q, g in rr.filter(pl.col("qid").is_in(qids)).group_by("qid"):
        out[q[0]] = g.select("cid", "z_rank", "grade", "template").to_dicts()
    return out


def v2_rows(qids: list[str], v2: dict[tuple[str, str], tuple[int, int]], nbrs: dict) -> dict[str, list[dict]]:
    return {q: [{"cid": c, "z_rank": z, "grade": v2[(q, c)][0], "template": v2[(q, c)][1]} for c, z in nbrs[q]] for q in qids if (q, nbrs[q][0][0]) in v2}


def displays(rows1: list[dict], rows2: list[dict] | None, t2: dict[str, int], q: str, low: dict[tuple[str, str], tuple[int, int]]) -> dict[str, list[str]]:
    """Displayed lists (first SHOW of the similar section) of every development system for one query."""
    sim1 = similar_of(rows1)
    t2_g3 = lambda rs: {r["cid"] for r in rs if r["grade"] == 3 and t2.get(f"{q}|{r['cid']}")}
    low_bad = {r["cid"] for r in sim1 if r["grade"] == 2 and low.get((q, r["cid"]), (2, 0))[0] <= 1}
    ids = lambda rs: [r["cid"] for r in rs]
    out = {"R20": ids(sim1)[:SHOW], "R20+T2": display_list(ids(sim1), t2_g3(sim1)), "R20+L": display_list(ids(sim1), low_bad),
           "R20+T2+L": display_list(ids(sim1), t2_g3(sim1) | low_bad)}
    if rows2 is not None:
        sim2 = similar_of(rows2)
        out |= {"v2": ids(sim2)[:SHOW], "v2+T2": display_list(ids(sim2), t2_g3(sim2))}
    return out


def system_stats(lists: dict[str, list[str]], J: dict[tuple[str, str], dict], qids: list[str], base: dict[str, list[str]] | None = None) -> dict:
    """Displayed good / template / wrong shares (OR flags and AND flags), empty-list share, mean list length, and template recall
    against the judged templates of `base` (the R20 displayed lists)."""
    cats = Counter()
    cats_and = Counter()
    unj = 0
    for q in qids:
        for c in lists.get(q, []):
            x = J.get((q, c))
            if x is None:
                unj += 1
                continue
            cats[category(x["final"], x["y_or"])] += 1
            cats_and[category(x["final"], x["y_and"])] += 1
    n = sum(cats.values())
    out = {"displayed": n, "unjudged": unj, "good": cats["good"], "template": cats["template"], "wrong": cats["wrong"],
           "good_share": cats["good"] / n if n else None, "good_share_and_flags": cats_and["good"] / n if n else None,
           "template_share": cats["template"] / n if n else None, "wrong_share": cats["wrong"] / n if n else None,
           "empty_share": sum(1 for q in qids if not lists.get(q)) / len(qids), "mean_len": float(np.mean([len(lists.get(q, [])) for q in qids]))}
    if base is not None:
        tpl = [(q, c) for q in qids for c in base.get(q, []) if J.get((q, c), {}).get("y_or")]
        shown = {(q, c) for q in qids for c in lists.get(q, [])}
        out["template_recall_vs_R20"] = sum(k not in shown for k in tpl) / len(tpl) if tpl else None
        good = [(q, c) for q in qids for c in base.get(q, []) if J.get((q, c)) and category(J[(q, c)]["final"], J[(q, c)]["y_or"]) == "good"]
        out["good_kept_vs_R20"] = sum(k in shown for k in good) / len(good) if good else None
    return out


def stage_dev_systems() -> dict:
    """Development comparison of detectors and prompt v2 on real displayed lists: refills are judged too (judges A, B blind, crops)."""
    rr = pl.read_parquet(BANK / "rerank.parquet")
    d = ev.load_all()
    text, nbrs = rerank.load_inputs(None)
    qids = [q for v in load_sets().values() for q in v]
    rows1 = query_rows(rr, qids)
    v2 = low_grades(EVAL4 / "dev_v2_raw.jsonl", nbrs)
    rows2 = v2_rows(qids, v2, nbrs)
    low = dev_low_map()
    seed_t2_cache()
    wanted = {q: [r["cid"] for r in similar_of(rows1[q]) + similar_of(rows2.get(q, []))] for q in qids if q in rows1}
    cache = ensure_t2({q: list(dict.fromkeys(c)) for q, c in wanted.items()}, text, "dev_systems")
    lists = {}
    for q in qids:
        for name, l in displays(rows1.get(q, []), rows2.get(q), cache, q, low).items():
            lists.setdefault(name, {})[q] = l
    pairs = ev.pairs_of({k: v for k, v in lists.items()})
    J = judged_lookup(pairs, POOLS + [EVAL4 / "judg" / "dev"])
    todo = [p for p in pairs if (p[1], p[2]) not in J]
    print("displayed pairs", len(pairs), "to judge", len(todo), flush=True)
    if todo:
        ev.judge_pairs(ev.client(), todo, "dev", d["text"])
        J = judged_lookup(pairs, POOLS + [EVAL4 / "judg" / "dev"])
    sets = load_sets()
    res = {"queries": len(qids), "v2_valid_queries": len(rows2), "spent_usd_so_far": round(ev.spent_usd(), 3), "systems": {}, "by_set": {}}
    for name, l in lists.items():
        res["systems"][name] = system_stats(l, J, [q for q in qids if q in rows2 or not name.startswith("v2")], lists["R20"])
        res["by_set"][name] = {s: system_stats(l, J, qs, lists["R20"])["good_share"] for s, qs in sets.items()}
    (RES / "precision_fix_dev_systems.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    for name, v in res["systems"].items():
        print(name, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items()}, "by set", {s: round(x, 3) for s, x in res["by_set"][name].items() if x})
    return res


def auc(y: list[bool], x: list[float]) -> float:
    from pilot.fix_probe import auc as _auc
    return float(_auc(np.array(y, bool), np.array(x, float)))


def stage_dev() -> dict:
    """Stage 1 (a)-(c): detector tables, leave-one-set-out, signals for wrong grade-2 results -> results/pilot/precision_fix_dev.json."""
    d = dev_frame()
    rows = d.to_dicts()
    sets = list(load_sets())
    res: dict = {"n_displayed": len(rows), "category": dict(Counter(r["cat"] for r in rows)),
                 "by_grade": {str(g): dict(Counter(r["cat"] for r in rows if r["grade"] == g)) for g in (2, 3)},
                 "haiku_flag_among_displayed": int(sum(r["haiku"] for r in rows)),
                 "note_haiku_flag": "displayed results never carry the Haiku template flag (those are already in the same-template section), so the flag is constant 0 here",
                 "t2_invalid": sum(r["t2"] is None for r in rows)}
    # (a) tables
    tab = {}
    for sub, sel in (("grade3", lambda r: r["grade"] == 3), ("all", lambda r: True)):
        rs = [r for r in rows if sel(r)]
        for truth in ("y_or", "y_and"):
            for name, (thr, use_t2) in {"T2": (None, True), "jac>=0.5": (0.5, False), "jac>=0.6": (0.6, False), "T2|jac>=0.5": (0.5, True),
                                        "T2|jac>=0.6": (0.6, True)}.items():
                tab[f"{sub}/{truth}/{name}"] = prf(rule_flags(rs, thr, use_t2, grade3_only=False), [r[truth] for r in rs])
    res["detectors"] = tab
    res["auc_template_vs_feature"] = {f: round(auc([r["y_or"] for r in rows if r[f] is not None], [r[f] for r in rows if r[f] is not None]), 3) for f in ("t2", "jac", "z", "z_rank")}
    # (b) leave-one-set-out: Jaccard threshold per fold chosen on the other two sets (grade-3 rows), T2 always used
    folds, pooled_pred, pooled_or, pooled_and = {}, [], [], []
    for held in sets:
        tr = [r for r in rows if r["set"] != held and r["grade"] == 3]
        te = [r for r in rows if r["set"] == held]
        thr = best_jac_thr(tr, "y_or", True)
        folds[held] = {"jac_thr_chosen_on_other_sets": thr,
                       "T2_only": prf(rule_flags(te, None, True), [r["y_or"] for r in te]),
                       "T2_or_jac": prf(rule_flags(te, thr, True), [r["y_or"] for r in te])}
        pooled_pred += rule_flags(te, thr, True)
        pooled_or += [r["y_or"] for r in te]
        pooled_and += [r["y_and"] for r in te]
    res["loso"] = {"folds": folds, "pooled_T2_or_jac_vs_or": prf(pooled_pred, pooled_or), "pooled_T2_or_jac_vs_and": prf(pooled_pred, pooled_and),
                   "pooled_T2_only_vs_or": prf(rule_flags(rows, None, True), [r["y_or"] for r in rows]),
                   "pooled_T2_only_vs_and": prf(rule_flags(rows, None, True), [r["y_and"] for r in rows])}
    # (c) signals for wrong grade-2 results
    g2 = [r for r in rows if r["grade"] == 2]
    low = dev_low_map()
    for r in g2:
        r["lowg"] = low[(r["qid"], r["cid"])][0]
    sig: dict = {"base_wrong_share": sum(r["cat"] == "wrong" for r in g2) / len(g2), "n_grade2": len(g2),
                 "auc_wrong_vs": {f: round(auc([r["cat"] == "wrong" for r in g2], [r[f] for r in g2]), 3) for f in ("z", "z_rank", "n_sim")}}
    for s in sets + ["all"]:
        gs = [r for r in g2 if s == "all" or r["set"] == s]
        m = prf([r["lowg"] <= 1 for r in gs], [r["cat"] == "wrong" for r in gs])
        sig.setdefault("effort_low_disagrees (low grade<=1 where medium said 2)", {})[s] = m | {"good_lost": sum(r["lowg"] <= 1 and r["cat"] == "good" for r in gs)}
        zz = prf([r["z"] < 0.7 for r in gs], [r["cat"] == "wrong" for r in gs])
        sig.setdefault("z<0.70", {})[s] = zz
    idea_path = EVAL4 / "dev_idea_raw.json"
    if idea_path.exists():
        raw = json.loads(idea_path.read_text(encoding="utf-8"))
        fl = {(q, c): f for q, r in raw.items() if r["flags"] for c, f in zip(r["cids"], r["flags"])}
        gi = [r for r in g2 if (r["qid"], r["cid"]) in fl]
        sig["idea_second_opinion_haiku (flag 0 = different idea)"] = {
            "n": len(gi), "wrong_share_if_0": float(np.mean([r["cat"] == "wrong" for r in gi if not fl[(r["qid"], r["cid"])]])),
            "wrong_share_if_1": float(np.mean([r["cat"] == "wrong" for r in gi if fl[(r["qid"], r["cid"])]]))}
    sig["decision"] = ("z score and IDEA second opinion rejected (z threshold unstable across sets, IDEA opinion 0.31 vs 0.22 wrong); "
                       "effort-low disagreement adopted: no fitted parameter, held-out precision >= 0.5 and about twice the base rate in each of the three sets")
    res["wrong_grade2_signals"] = sig
    out = RES / "precision_fix_dev.json"
    sysf = RES / "precision_fix_dev_systems.json"
    if sysf.exists():
        res["systems"] = json.loads(sysf.read_text(encoding="utf-8"))
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("category", "by_grade", "auc_template_vs_feature")}, ensure_ascii=False))
    print(json.dumps(res["loso"], ensure_ascii=False)[:1800])
    print(json.dumps(res["wrong_grade2_signals"], ensure_ascii=False)[:1800])
    return res


# ----------------------------------------------------------------------------- freeze and fresh queries
FROZEN_TEXT = """R20+D, the frozen pipeline (deviation 95; rerank prompt v2 of deviation 96 was tried in development and rejected)

BASE R20 (unchanged): data/bank/rerank.parquet, claude-haiku-5-5 effort medium, frozen prompt of bank/rerank.py (grade 0-3, template flag, IDEA line).
  'similar' section = grade >= 2 and Haiku template = 0, in new_rank order (template last, grade descending, z_rank).

DETECTOR D, two parts, both applied to the 'similar' section of R20 only:
  D1 template check: T2 (results/pilot/t2_prompt.txt, sha256 2af7b849cd310d73, claude-haiku-5-5, thinking disabled, effort low, max_tokens 1000,
     3 tries; unchanged since 2026-11-03 03:07). Called on consecutive blocks of 5 candidates of the similar section in order, at most 4 blocks.
     Rule: a GRADE-3 candidate with T2 flag 1 is a template -> moves to the 'same template' section. An invalid reply after 3 tries counts as not flagged.
  D2 weak-match check: the frozen R20 prompt re-run at effort low (batch), same 20 neighbours. Rule: a GRADE-2 candidate whose effort-low grade is <= 1
     is demoted out of the displayed list (kept in the data as 'weak', not shown as a template). A missing or invalid low reply (3 tries) means not demoted.
  No fitted model and no threshold: the Jaccard threshold (unstable across folds, 0.40-0.65), the z score and the IDEA second opinion were rejected in development.

DISPLAY: the first 5 candidates of the similar section that neither D1 nor D2 removed (refill from deeper candidates). Template section = Haiku templates + D1 flags.
NO-ANALOG for R20+D (strict): the displayed similar list is empty. (answer.display's own definition, no candidate with grade >= 2, is reported too.)

DEVELOPMENT EVIDENCE (120 queries of data/bank/eval, eval2, eval3; displayed lists incl. refills judged by A and B; results/pilot/precision_fix_dev*.json)
  displayed good share: R20 0.676, R20+T2 0.733, R20+D2only 0.727, R20+D (T2+low) 0.794 (by set 0.813 / 0.813 / 0.754); strict empty share 0.083 -> 0.125.
  prompt v2 (same-template = grade 0): good share 0.631, wrong 0.246, template recall 0.29; with T2 on top 0.651 -> loses to R20 itself, rejected.

TEST (deviation 95, unchanged): 40 fresh queries, prefix bank-eval4, excluding all earlier sets and the teacher-review queries, even across semesters.
  Judges A and B blind with crops, third pass C if |A-B| >= 2, flags OR(A,B). Pool = displayed top-5 of R20 and of R20+D.
  ADOPT only if all hold: (1) displayed good share of R20+D >= 0.70 (good = final >= 2 and not flagged; pooled over displayed results);
  (2) R20+D minus R20 good share >= +0.05 with the lower bound of the 95% bootstrap CI over queries (paired) > 0;
  (3) strict no-analog share <= 0.15; (4) primary nDCG@5 of R20+D not lower than R20 by more than 0.02.
  Also reported: AND-flag version, geometry-heavy (semesters 1-2, 2-2, 3-2) vs others, cost per problem in KRW at 1450 per USD.
"""


def stage_freeze() -> None:
    if FROZEN.exists():
        sys.exit("frozen file exists: the pipeline is frozen")
    stamp = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    FROZEN.write_text(f"# frozen {stamp} BEFORE any fresh query (prefix bank-eval4) was chosen or touched\n" + FROZEN_TEXT +
                      "\nT2 PROMPT (verbatim):\n" + imp.load_frozen_t2() + "\n\nRERANK PROMPT v1 (verbatim, used for R20 at effort medium and for D2 at effort low):\n" + rerank.PROMPT +
                      "\n\nREJECTED RERANK PROMPT v2 (verbatim, deviation 96):\n" + PROMPT_V2 + "\n", encoding="utf-8")
    print("frozen", stamp)


def teacher_ids() -> set[str]:
    p = BANK / "teacher_key.json"
    if not p.exists():
        return set()
    return {v["qid"] for v in json.loads(p.read_text(encoding="utf-8"))["queries"].values()}


def stage_queries() -> None:
    from bank.build_teacher import excluded_ids
    if not FROZEN.exists():
        sys.exit("freeze first")
    d = ev.load_all()
    rq = set(d["rr"]["qid"].unique().to_list())
    usable = {i for i in rq if len(d["text"].get(i) or "") >= ev.MIN_CHARS and (BANK / "crops" / f"{i}.webp").exists()}
    old = excluded_ids() | teacher_ids() | {q for v in load_sets().values() for q in v}
    qs = ev.choose_queries(d["sem"], usable - old, N_QUERIES, PREFIX)
    f = EVAL4 / "queries.json"
    if f.exists():
        sys.exit("queries.json exists: the list is fixed")
    per = {s: sum(d["sem"][q] == s for q in qs) for s in ev.SEMESTERS}
    f.write_text(json.dumps({"rule": "deviation 95: bank/eval.choose_queries, prefix bank-eval4, even across the six semesters; excludes every uuid of "
                             "data/bank/eval, eval2, eval3 queries.json and the teacher-review queries; ocr >= 20 chars, crop present, present in rerank.parquet. "
                             "Saved after precision_fix_frozen.txt, before any system output.", "per_semester": per, "n_excluded": len(old),
                             "overlap_with_excluded": sorted(set(qs) & old), "queries": qs}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(len(qs), per)


def load_queries() -> list[str]:
    return json.loads((EVAL4 / "queries.json").read_text(encoding="utf-8"))["queries"]


# ----------------------------------------------------------------------------- the frozen pipeline on fresh queries
def apply_pipeline(q: str, rows1: list[dict], t2: dict[str, int], low: dict[tuple[str, str], tuple[int, int]]) -> dict:
    """R20 and R20+D displayed lists of one query with what each detector part removed (frozen rules, see FROZEN_TEXT)."""
    sim = similar_of(rows1)
    d1 = [r["cid"] for r in sim if r["grade"] == 3 and t2.get(f"{q}|{r['cid']}")]
    d2 = [r["cid"] for r in sim if r["grade"] == 2 and low.get((q, r["cid"]), (2, 0))[0] <= 1]
    ids = [r["cid"] for r in sim]
    return {"R20": ids[:SHOW], "R20+D": display_list(ids, set(d1) | set(d2)), "D1_template": d1, "D2_weak": d2, "n_similar": len(ids),
            "any_grade2plus": any(r["grade"] >= 2 for r in rows1)}


def stage_rank() -> None:
    """Fresh queries: effort-low rerank (batch), T2 on the similar section in blocks (direct calls), then the two displayed lists."""
    if not (EVAL4 / "queries.json").exists():
        sys.exit("run queries first")
    qs = load_queries()
    rr = pl.read_parquet(BANK / "rerank.parquet")
    text, nbrs = rerank.load_inputs(None)
    rows1 = query_rows(rr, qs)
    run_low(qs, EVAL4 / "low_raw.jsonl", "fresh_low")
    low = low_grades(EVAL4 / "low_raw.jsonl", nbrs)
    wanted = {q: [r["cid"] for r in similar_of(rows1[q])][:BLOCK * MAX_BLOCKS] for q in qs if q in rows1}
    cache = ensure_t2(wanted, text, "fresh_t2")
    out = {q: apply_pipeline(q, rows1[q], cache, low) for q in qs if q in rows1}
    (EVAL4 / "rankings.json").write_text(json.dumps({"R20": {q: v["R20"] for q, v in out.items()}, "R20+D": {q: v["R20+D"] for q, v in out.items()}},
                                                    ensure_ascii=False), encoding="utf-8")
    (EVAL4 / "pipeline_detail.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("queries", len(out), "spent", round(ev.spent_usd(), 3))


def stage_judge() -> None:
    lists = json.loads((EVAL4 / "rankings.json").read_text(encoding="utf-8"))
    pairs = ev.pairs_of(lists)
    print("pairs", len(pairs), flush=True)
    ev.judge_pairs(ev.client(), pairs, "test", ev.load_all()["text"])


def usd_by(stage_prefix: str) -> float:
    rows = [json.loads(x) for x in ev.USAGE.read_text(encoding="utf-8").splitlines() if x.strip()]
    return sum(r["usd"] for r in rows if r.get("stage", "").startswith(stage_prefix))


def stage_report() -> dict:
    d = ev.load_all()
    qs = load_queries()
    lists = json.loads((EVAL4 / "rankings.json").read_text(encoding="utf-8"))
    detail = json.loads((EVAL4 / "pipeline_detail.json").read_text(encoding="utf-8"))
    pairs = ev.pairs_of(lists)
    J = judged_lookup(pairs, [EVAL4 / "judg" / "test"])
    assert len(J) == len(pairs), "unjudged pairs left"
    jf = ev.judgment_frame(["test"], pairs)
    qd = [q for q in qs if q in detail]
    geo = [q for q in qd if d["sem"][q] in ev.GEOMETRY]
    oth = [q for q in qd if d["sem"][q] not in ev.GEOMETRY]
    good_or = {k: v["final"] >= 2 and not v["y_or"] for k, v in J.items()}
    good_and = {k: v["final"] >= 2 and not v["y_and"] for k, v in J.items()}
    strict_empty = sum(1 for q in qd if not lists["R20+D"][q]) / len(qd)
    strict_empty_r20 = sum(1 for q in qd if not lists["R20"][q]) / len(qd)
    answer_def = sum(1 for q in qd if not detail[q]["any_grade2plus"]) / len(qd)
    summ = ev.summarise(jf, lists, qd, star="R20+D", base="R20")
    ndcg_diff = summ["delta"]["delta"]
    out: dict = {"n_queries": len(qd), "pairs_judged": len(J), "usd_anthropic_this_task_total": round(ev.spent_usd(), 2)}
    for tag, good in (("OR_flags_declared", good_or), ("AND_flags_report_only", good_and)):
        gd = paired_diff_ci(lists["R20+D"], lists["R20"], good, qd)
        r = {"good_share_R20": good_share(lists["R20"], good, qd), "good_share_R20+D": good_share(lists["R20+D"], good, qd), "diff_R20+D_minus_R20": gd,
             "displayed_R20": sum(len(lists["R20"][q]) for q in qd), "displayed_R20+D": sum(len(lists["R20+D"][q]) for q in qd)}
        for name, grp in (("geometry_heavy", geo), ("others", oth)):
            r[name] = {"n_queries": len(grp), "good_R20": good_share(lists["R20"], good, grp), "good_R20+D": good_share(lists["R20+D"], good, grp),
                       "diff": paired_diff_ci(lists["R20+D"], lists["R20"], good, grp)}
        out[tag] = r
    out["no_analog"] = {"strict_displayed_similar_empty_R20+D": strict_empty, "strict_R20": strict_empty_r20, "answer_display_definition_no_grade2plus": answer_def}
    out["ndcg_primary"] = summ
    out["rule_outcome"] = adopt_rule(out["OR_flags_declared"]["good_share_R20+D"], out["OR_flags_declared"]["diff_R20+D_minus_R20"]["delta"],
                                     out["OR_flags_declared"]["diff_R20+D_minus_R20"]["ci_lo"], strict_empty, ndcg_diff)
    cats = {s: Counter(category(J[(q, c)]["final"], J[(q, c)]["y_or"]) for q in qd for c in lists[s][q]) for s in ("R20", "R20+D")}
    out["categories_displayed"] = {s: dict(c) for s, c in cats.items()}
    det = Counter()
    for q in qd:
        for c in lists["R20"][q]:
            if c in detail[q]["D1_template"]:
                det["D1_removed_" + category(J[(q, c)]["final"], J[(q, c)]["y_or"])] += 1
            if c in detail[q]["D2_weak"]:
                det["D2_removed_" + category(J[(q, c)]["final"], J[(q, c)]["y_or"])] += 1
    out["detector_on_R20_displayed"] = dict(det)
    n = len(qd)
    low_usd, t2_usd = usd_by("fresh_low") / n, usd_by("fresh_t2") / n
    base_usd = 0.00103  # bank_improve_t2.json: current rerank, batch, per problem
    out["cost_per_problem"] = {"rerank_medium_batch_usd": base_usd, "d2_low_batch_usd_measured": low_usd, "d1_t2_list_price_usd_measured": t2_usd,
                               "d1_t2_batch_usd_projected": t2_usd / 2, "total_usd_with_t2_batch": base_usd + low_usd + t2_usd / 2,
                               "total_krw_with_t2_batch": (base_usd + low_usd + t2_usd / 2) * KRW_PER_USD, "total_krw_with_t2_list": (base_usd + low_usd + t2_usd) * KRW_PER_USD,
                               "krw_per_usd": KRW_PER_USD, "extra_krw_over_current": (low_usd + t2_usd / 2) * KRW_PER_USD,
                               "extra_usd_whole_bank_10107_batch": (low_usd + t2_usd / 2) * 10107}
    out["limits"] = "LLM judges (Claude family), no teacher validation; the rule was designed on the three development sets and the fresh set is used once."
    (RES / "bank_precision_fix.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("OR_flags_declared", "no_analog", "rule_outcome", "categories_displayed", "detector_on_R20_displayed", "cost_per_problem")},
                     ensure_ascii=False, default=float)[:3500])
    print("ndcg", json.dumps(summ["systems"]), summ["delta"])
    return out


# ----------------------------------------------------------------------------- stage 3: the detector over the whole bank (only if ADOPTED)
FINAL = BANK / "rerank_final.parquet"
FINAL_LOW = BANK / "final_low_raw.jsonl"
FINAL_T2 = BANK / "final_t2_raw.jsonl"
FULL_CAP_USD = 14.0
CHUNK = 2000


def final_rows(rows: list[dict], t2: dict[str, int], low: dict[tuple[str, str], tuple[int, int]], q: str) -> list[dict]:
    """The bank rows of one query with the new flags: template = Haiku template OR T2 on a grade-3 similar candidate (D1), weak = grade-2
    similar candidate with effort-low grade <= 1 (D2). Order: template last, weak next to last, then grade descending, z_rank."""
    sim = {r["cid"] for r in similar_of(rows)}
    out = []
    for r in rows:
        d1 = int(r["cid"] in sim and r["grade"] == 3 and bool(t2.get(f"{q}|{r['cid']}")))
        weak = int(r["cid"] in sim and r["grade"] == 2 and low.get((q, r["cid"]), (2, 0))[0] <= 1)
        out.append(r | {"template": int(r["template"] or d1), "t2": d1, "weak": weak})
    out.sort(key=lambda r: (r["template"], r["weak"], -r["grade"], r["z_rank"]))
    return [r | {"new_rank": i + 1} for i, r in enumerate(out)]


def run_jsonl_batches(reqs: dict[str, tuple[str, dict]], raw_path: Path, valid, stage: str, rounds: int = 3) -> None:
    """Resumable batches: `reqs` {key: (kind, params)}; a key is done when a valid reply is in raw_path. Chunks of CHUNK requests."""
    cl = ev.client()
    for rnd in range(rounds):
        done = set()
        if raw_path.exists():
            done = {r["key"] for r in map(json.loads, filter(str.strip, raw_path.read_text(encoding="utf-8").splitlines())) if r["ok"]}
        todo = [k for k in reqs if k not in done]
        print(f"[{stage}] round {rnd + 1}: {len(todo)} to do", flush=True)
        if not todo:
            return
        for i in range(0, len(todo), CHUNK):
            part = todo[i:i + CHUNK]
            ev.guard("low", len(part))
            res = ev.run_batch(cl, {k: reqs[k] for k in part}, f"{stage}-r{rnd + 1}-{i // CHUNK}")
            with raw_path.open("a", encoding="utf-8") as f:
                for k in part:
                    r = res.get(k)
                    rec = {"key": k, "ok": bool(r and r["stop"] != "max_tokens" and valid(k, r["text"])), "text": r["text"] if r else "",
                           "in": r["in"] if r else 0, "out": r["out"] if r else 0}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def low_grades_from(raw_path: Path, nbrs: dict) -> dict[tuple[str, str], tuple[int, int]]:
    """Like low_grades for the stage-3 raw file, whose records are keyed `key` with `ok` set by run_jsonl_batches."""
    out = {}
    for ln in raw_path.read_text(encoding="utf-8").splitlines():
        r = json.loads(ln)
        if r["ok"]:
            _, got = rerank.parse_response(r["text"], len(nbrs[r["key"]]))
            for i, (c, _) in enumerate(nbrs[r["key"]]):
                out[(r["key"], c)] = got[i + 1]
    return out


def stage_full() -> None:
    adopted = json.loads((RES / "bank_precision_fix.json").read_text(encoding="utf-8"))["rule_outcome"]["adopt"]
    if not adopted:
        sys.exit("not ADOPTED: stage 3 does not run")
    ev.CAP_USD = ev.spent_usd() + FULL_CAP_USD
    rr = pl.read_parquet(BANK / "rerank.parquet")
    text, nbrs = rerank.load_inputs(None)
    template = imp.load_frozen_t2()
    by_q = {q[0]: g.sort("new_rank").to_dicts() for q, g in rr.group_by("qid")}
    # D2: effort low, only for queries that have a grade-2 similar candidate
    reqs = {}
    for q, rows in by_q.items():
        if q in nbrs and any(r["grade"] == 2 for r in similar_of(rows)):
            body = "\n\n".join(f"CANDIDATE {i + 1}:\n{text.get(c, '')}" for i, (c, _) in enumerate(nbrs[q]))
            p = rerank.request(q, rerank.PROMPT.format(q=text.get(q, ""), c=body))["params"]
            p["output_config"] = {"effort": "low"}
            reqs[q] = ("low", p)
    run_jsonl_batches(reqs, FINAL_LOW, lambda k, t: rerank.parse_response(t, len(nbrs[k])) is not None, "full_low")
    # D1: T2 on consecutive blocks of 5 of the similar section (max 4), only blocks that contain a grade-3 candidate
    reqs2, blocks = {}, {}
    for q, rows in by_q.items():
        sim = similar_of(rows)[:BLOCK * MAX_BLOCKS]
        for b in range(0, len(sim), BLOCK):
            blk = sim[b:b + BLOCK]
            if any(r["grade"] == 3 for r in blk):
                k = f"{q}_{b // BLOCK}"  # batch custom_id allows only [a-zA-Z0-9_-]
                blocks[k] = (q, [r["cid"] for r in blk])
                prompt = imp.t2_prompt(text[q], [text[r["cid"]] for r in blk], template)
                reqs2[k] = ("t2", {"model": rerank.MODEL, "max_tokens": imp.T2_MAX_TOKENS, "thinking": {"type": "disabled"}, "output_config": {"effort": "low"},
                                   "messages": [{"role": "user", "content": prompt}]})
    run_jsonl_batches(reqs2, FINAL_T2, lambda k, t: imp.parse_t2(t, len(blocks[k][1])) is not None, "full_t2")
    low = low_grades_from(FINAL_LOW, nbrs)
    t2: dict[str, int] = {}
    for ln in FINAL_T2.read_text(encoding="utf-8").splitlines():
        r = json.loads(ln)
        if r["ok"]:
            q, cids = blocks[r["key"]]
            for c, f in zip(cids, imp.parse_t2(r["text"], len(cids))):
                t2[f"{q}|{c}"] = f
    out = []
    for q, rs in by_q.items():
        base = [{k: v for k, v in r.items() if k not in ("qid", "idea", "new_rank")} for r in rs]
        out += [x | {"qid": q, "idea": rs[0]["idea"]} for x in final_rows(base, t2, low, q)]
    df = pl.DataFrame(out).select("qid", "idea", "cid", "z_rank", "grade", "template", "new_rank", "t2", "weak").with_columns(
        pl.col("t2").cast(pl.Int8), pl.col("weak").cast(pl.Int8), pl.col("template").cast(pl.Int8), pl.col("grade").cast(pl.Int8),
        pl.col("z_rank").cast(pl.Int32), pl.col("new_rank").cast(pl.Int32))
    df.write_parquet(FINAL)
    print("rerank_final.parquet", df.height, "rows", df["qid"].n_unique(), "queries; T2-flagged", int(df["t2"].sum()), "weak", int(df["weak"].sum()),
          "spent", round(ev.spent_usd(), 2))


STAGES = {"dev_t2": stage_dev_t2, "dev_low": stage_dev_low, "dev_v2": stage_dev_v2, "dev_systems": stage_dev_systems, "dev": stage_dev, "freeze": stage_freeze,
          "queries": stage_queries, "rank": stage_rank, "judge": stage_judge, "report": stage_report, "full": stage_full}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=sorted(STAGES))
    STAGES[ap.parse_args().stage]()


if __name__ == "__main__":
    main()
