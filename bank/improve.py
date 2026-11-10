"""Overnight improvement test (deviation 90). Reuses bank/eval.py (judging, statistics, id handling) and bank/rerank.py (frozen prompt).

python -m bank.improve queries      40 fresh queries (prefix bank-eval2) + 160 hash-chosen others; saved before any API call
python -m bank.improve probe        one NT request first (thinking disabled, effort low); prints the real answer or the 400
python -m bank.improve nt_run       NT on the 200 queries (Message Batches), separate raw file
python -m bank.improve t2_tune      T2 on the earlier judged pairs (data/bank/eval) only; never on the fresh set
python -m bank.improve t2_freeze    save the T2 prompt with a timestamp to results/pilot/t2_prompt.txt
python -m bank.improve judge        R20 and NT top-5 pool of the 40 fresh queries: judges A, B (+C), blind, with crops
python -m bank.improve report       NT rule, T2 on the fresh judged pairs, projected bank cost -> results/pilot/bank_improve_nt.json / _t2.json
python -m bank.improve gpt          judge G text only, partial, only while OpenRouter stays under its stop
python -m bank.improve final        results/pilot/bank_improve.json (both outcomes)

Everything goes to data/bank/eval2; Anthropic spend of this task is logged in data/bank/eval2/usage.jsonl and capped at CAP_USD.
"""
import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import re
import sys
import time

import numpy as np
import polars as pl

from bank import eval as ev
from bank import rerank
from bank.fetch import BANK
from pilot import config as C

EVAL2 = BANK / "eval2"
RES = C.RES_DIR
PREFIX = "bank-eval2"
N_FRESH = 40
N_ALL = 200
CAP_USD = 8.0
KRW_PER_USD = 1450
NT_MAX_TOKENS = 2000
NT_ADOPT_DELTA = -0.02  # NT - R20 primary nDCG@5, point estimate
NT_ADOPT_CI_LO = -0.08
NT_KRW_LIMIT = 1.0
T2_MIN_RECALL = 0.60
T2_MIN_PRECISION = 0.70
LIST_PRICE = (0.10, 0.50)  # $/1M input, output, no batch (twice rerank.BATCH_PRICE)
T2_PROMPT_FILE = RES / "t2_prompt.txt"
T2_TUNE_LOG = EVAL2 / "t2_tune_log.jsonl"
T2_MAX_TOKENS = 1000
T2_TRIES = 3

# Judging and spend accounting of bank/eval.py write into this task's own folder and obey this task's cap.
ev.EVAL = EVAL2
ev.USAGE = EVAL2 / "usage.jsonl"
ev.CAP_USD = CAP_USD
ev.EST_USD.update({"nt": 0.0005, "t2": 0.0004, "probe": 0.001})
ev.PRICE["claude-haiku-5-5"] = rerank.BATCH_PRICE

# --------------------------------------------------------------------------------------------- T2 prompt (written before any fresh result)
T2_PROMPT = """You check practice problems for a Korean middle-school maths teacher (texts are OCR; "[그림]" starts a description of the figure).
For the QUERY and each numbered CANDIDATE decide: does the candidate have the SAME SOLUTION STEPS as the query, with only numbers, names, labels or wording changed? Such a candidate is a template copy: the same problem re-numbered or re-worded, solved by exactly the same sequence of steps.
Answer 1 for a template copy. Answer 0 whenever any step differs: another technique, an extra or missing step, a different quantity asked for, a different relation between the given facts, or only the topic or formula family in common.
A different story or different objects around the same calculation count as 1 only if every solution step is still the same.
Small variations that leave the chain of steps unchanged still count as 1: a different given value or unit (for example diameters instead of radii, another angle given), a different leading coefficient or sign, the unknown named by another letter, extra guiding sub-questions, or a nearly identical problem.
Return one line per candidate and nothing else: number<TAB>flag   (flag is 1 or 0)

QUERY:
{q}

{c}"""


def t2_prompt(q_text: str, cand_texts: list[str], template: str = T2_PROMPT) -> str:
    body = "\n\n".join(f"CANDIDATE {i + 1}:\n{t}" for i, t in enumerate(cand_texts))
    return template.format(q=q_text, c=body)


def parse_t2(text: str, n: int) -> list[int] | None:
    """Flags for candidates 1..n when the reply has exactly one valid line for each, else None."""
    got: dict[int, int] = {}
    for ln in text.splitlines():
        m = re.match(r"\s*(\d+)\s+([01])\s*$", ln)
        if m and 1 <= int(m[1]) <= n and int(m[1]) not in got:
            got[int(m[1])] = int(m[2])
    return [got[i] for i in range(1, n + 1)] if len(got) == n else None


# --------------------------------------------------------------------------------------------- pure rules and metrics
def pick_fresh(sem_of: dict[str, str], usable: set[str], old: set[str], n: int = N_FRESH) -> list[str]:
    """Deviation 90: bank/eval's even-by-semester choice with prefix bank-eval2, never a query of the earlier evaluation."""
    return ev.choose_queries(sem_of, usable - old, n, PREFIX)


def pick_extra(pool: set[str], taken: set[str], n: int = N_ALL - N_FRESH) -> list[str]:
    """`n` hash-chosen further queries from `pool`, none of them in `taken`."""
    return sorted(pool - taken, key=lambda i: ev.hkey(PREFIX + "-extra", i))[:n]


def nt_params(prompt: str) -> dict:
    """NT = the frozen prompt, claude-haiku-5-5, thinking disabled, effort low, max_tokens 2000."""
    return {"model": rerank.MODEL, "max_tokens": NT_MAX_TOKENS, "thinking": {"type": "disabled"}, "output_config": {"effort": "low"},
            "messages": [{"role": "user", "content": prompt}]}


def usd_of(rows: list[dict], price: tuple[float, float]) -> float:
    return sum(r["in"] * price[0] + r["out"] * price[1] for r in rows) / 1e6


def nt_rule(delta: float, ci_lo: float, usd_per_problem: float, krw_per_usd: float = KRW_PER_USD) -> dict:
    krw = usd_per_problem * krw_per_usd
    r = {"delta_ok": delta >= NT_ADOPT_DELTA, "ci_ok": ci_lo >= NT_ADOPT_CI_LO, "cost_ok": krw < NT_KRW_LIMIT, "krw_per_problem": krw}
    r["adopt"] = bool(r["delta_ok"] and r["ci_ok"] and r["cost_ok"])
    return r


def t2_rule(recall: float | None, precision: float | None) -> dict:
    ok = recall is not None and precision is not None and recall >= T2_MIN_RECALL and precision >= T2_MIN_PRECISION
    return {"recall_ok": recall is not None and recall >= T2_MIN_RECALL, "precision_ok": precision is not None and precision >= T2_MIN_PRECISION, "adopt": bool(ok)}


def project_t2_cost(n_cands: list[int], in_tok: list[int], out_tok: list[int], bank_queries: int, mean_len: float) -> dict:
    """Linear fit of tokens per call on the number of candidates, evaluated at the mean displayed-list length of the bank."""
    ai = np.polyfit(n_cands, in_tok, 1) if len(set(n_cands)) > 1 else (0.0, float(np.mean(in_tok)))
    ao = np.polyfit(n_cands, out_tok, 1) if len(set(n_cands)) > 1 else (0.0, float(np.mean(out_tok)))
    i, o = float(np.polyval(ai, mean_len)), float(np.polyval(ao, mean_len))
    per_list = (i * LIST_PRICE[0] + o * LIST_PRICE[1]) / 1e6
    per_batch = (i * rerank.BATCH_PRICE[0] + o * rerank.BATCH_PRICE[1]) / 1e6
    return {"tokens_in_per_query_at_mean_len": i, "tokens_out_per_query_at_mean_len": o, "mean_displayed_len": mean_len,
            "usd_per_query_batch": per_batch, "usd_per_query_list": per_list, "bank_queries": bank_queries,
            "usd_bank_batch": per_batch * bank_queries, "usd_bank_list": per_list * bank_queries,
            "krw_per_query_batch": per_batch * KRW_PER_USD}


def flags_vs_judges(rows: list[tuple[bool | None, bool]]) -> dict:
    """rows = (T2 flag or None when the reply stayed invalid, judge flag OR(A,B)). Invalid replies count as not flagged."""
    m = ev.flag_metrics([(bool(h), j) for h, j in rows])
    m["invalid_replies"] = sum(h is None for h, _ in rows)
    return m


# --------------------------------------------------------------------------------------------- shared data
def load_queries() -> dict:
    return json.loads((EVAL2 / "queries.json").read_text(encoding="utf-8"))


def stage_queries() -> None:
    d = ev.load_all()
    rq = set(d["rr"]["qid"].unique().to_list())
    old = set(json.loads((BANK / "eval" / "queries.json").read_text(encoding="utf-8"))["queries"])
    usable = {i for i in rq if len(d["text"].get(i) or "") >= rerank.MIN_CHARS and (BANK / "crops" / f"{i}.webp").exists()}
    fresh = pick_fresh(d["sem"], usable, old)
    _, nbrs = rerank.load_inputs(None)
    extra = pick_extra(set(nbrs) & rq, old | set(fresh))
    EVAL2.mkdir(parents=True, exist_ok=True)
    if (EVAL2 / "queries.json").exists():
        sys.exit("eval2/queries.json already exists: the list is fixed")
    per = {s: sum(d["sem"][q] == s for q in fresh) for s in ev.SEMESTERS}
    (EVAL2 / "queries.json").write_text(json.dumps({
        "rule": "deviation 90: 40 fresh queries by bank/eval.choose_queries with prefix bank-eval2 excluding the 40 of data/bank/eval; "
                "extra = hash order 'bank-eval2-extra|id' over the other rerank queries (also not in data/bank/eval), up to 200 in all",
        "per_semester_fresh": per, "fresh": fresh, "extra": extra, "overlap_with_eval": sorted((set(fresh) | set(extra)) & old)}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(len(fresh), per, "extra", len(extra))


def log_usage(kind: str, key: str, model: str, i: int, o: int, usd: float, stage: str) -> None:
    EVAL2.mkdir(parents=True, exist_ok=True)
    with ev.USAGE.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"id": key, "kind": kind, "stage": stage, "model": model, "in": i, "out": o, "usd": round(usd, 5)}) + "\n")


def all_nt_queries() -> list[str]:
    q = load_queries()
    return q["fresh"] + q["extra"]


# --------------------------------------------------------------------------------------------- Part A
def stage_probe() -> None:
    q0 = load_queries()["fresh"][0]
    text, nbrs = rerank.load_inputs(None)
    p = nt_params(rerank.prompt_for(q0, text, nbrs))
    cl = ev.client()
    try:
        m = cl.messages.create(**p)
    except Exception as e:  # report the real API answer, whatever it is
        print("PROBE FAILED", type(e).__name__, str(e)[:600])
        raise SystemExit(1)
    t = "".join(b.text for b in m.content if b.type == "text")
    usd = (m.usage.input_tokens * LIST_PRICE[0] + m.usage.output_tokens * LIST_PRICE[1]) / 1e6
    log_usage("probe", q0, p["model"], m.usage.input_tokens, m.usage.output_tokens, usd, "probe")
    ok = rerank.parse_response(t, len(nbrs[q0])) is not None
    print(f"PROBE ok={ok} stop={m.stop_reason} in={m.usage.input_tokens} out={m.usage.output_tokens} usd_list={usd:.5f} blocks={[b.type for b in m.content]}")
    print(t[:600])


def normalise_tabs(text: str) -> str:
    """Without thinking Haiku often writes the two characters "<TAB>" instead of a tab (deviation 91); only that token is replaced."""
    return text.replace("<TAB>", "	")


def reply_valid(text: str, stop: str | None, n: int, normalise: bool) -> bool:
    """The frozen rerank.parse_response on the reply (optionally after normalise_tabs); a max_tokens stop is never valid."""
    return bool(text) and stop != "max_tokens" and rerank.parse_response(normalise_tabs(text) if normalise else text, n) is not None


def read_nt_raw(nbrs: dict | None = None) -> list[dict]:
    """Raw NT records; with `nbrs` the fields strict_ok (frozen parser as is) and ok (after normalise_tabs) are recomputed from the text."""
    path = EVAL2 / "nt_raw.jsonl"
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []
    if nbrs is not None:
        for r in rows:
            n = len(nbrs[r["qid"]])
            r["strict_ok"] = reply_valid(r["text"], r.get("stop"), n, False)
            r["ok"] = reply_valid(r["text"], r.get("stop"), n, True)
    return rows


def stage_nt_run() -> None:
    sel = all_nt_queries()
    text, nbrs = rerank.load_inputs(None)
    cl = ev.client()
    raw_path = EVAL2 / "nt_raw.jsonl"
    done = {r["qid"] for r in read_nt_raw(nbrs) if r["ok"]}
    attempts: dict[str, int] = {}
    for r in read_nt_raw(nbrs):
        attempts[r["qid"]] = attempts.get(r["qid"], 0) + 1
    for rnd in range(3):
        todo = [q for q in sel if q not in done and attempts.get(q, 0) < 3]
        if not todo:
            break
        ev.guard("nt", len(todo))
        reqs = {q: ("nt", nt_params(rerank.prompt_for(q, text, nbrs))) for q in todo}
        res = ev.run_batch(cl, reqs, f"nt-r{rnd + 1}")
        with raw_path.open("a", encoding="utf-8") as f:
            for q in todo:
                r = res.get(q)
                rec = {"qid": q, "effort": "low", "thinking": "disabled", "ok": False, "text": "", "in": 0, "out": 0}
                if r:
                    ok = r["stop"] != "max_tokens" and rerank.parse_response(r["text"], len(nbrs[q])) is not None
                    rec |= {"text": r["text"], "in": r["in"], "out": r["out"], "stop": r["stop"], "ok": ok}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                attempts[q] = attempts.get(q, 0) + 1
                if rec["ok"]:
                    done.add(q)
    print("NT valid", len(done & set(sel)), "of", len(sel), flush=True)


def nt_rankings(nbrs: dict) -> tuple[dict[str, list[str]], dict[str, dict]]:
    """(qid -> {top5 cids, new_rank list}, per-query rows) from valid replies; the first valid reply of a query wins."""
    out, ideas = {}, {}
    for r in read_nt_raw(nbrs):
        q = r["qid"]
        if not r["ok"] or q in out:
            continue
        idea, got = rerank.parse_response(normalise_tabs(r["text"]), len(nbrs[q]))
        cands = [{"cid": c, "z_rank": z, "grade": got[i + 1][0], "template": got[i + 1][1]} for i, (c, z) in enumerate(nbrs[q])]
        order = rerank.order_candidates(cands)
        out[q] = [c["cid"] for c in order]
        ideas[q] = {"idea": idea, "template_flags": int(sum(c["template"] for c in cands))}
    return out, ideas


def nt_cost_stats(sel: list[str], nbrs: dict) -> dict:
    rows = [r for r in read_nt_raw(nbrs) if r["qid"] in set(sel)]
    first: dict[str, dict] = {}
    for r in rows:
        first.setdefault(r["qid"], r)
    ok = {r["qid"] for r in rows if r["ok"]}
    batch, lst = usd_of(rows, rerank.BATCH_PRICE) / len(sel), usd_of(rows, LIST_PRICE) / len(sel)
    first_usd = usd_of(list(first.values()), rerank.BATCH_PRICE) / len(sel)
    return {"queries": len(sel), "requests": len(rows), "valid_first_attempt_strict": sum(first[q]["strict_ok"] for q in sel if q in first) / len(sel),
            "valid_first_attempt_after_tab_normalisation": sum(first[q]["ok"] for q in sel if q in first) / len(sel),
            "valid_final_after_normalisation_3_tries": sum(q in ok for q in sel) / len(sel),
            "usd_per_problem_batch_first_attempt_only": first_usd, "krw_per_problem_batch_first_attempt_only": first_usd * KRW_PER_USD, "out_tokens_mean_all_attempts": float(np.mean([r["out"] for r in rows])),
            "in_tokens_mean_all_attempts": float(np.mean([r["in"] for r in rows])), "usd_per_problem_batch": batch, "usd_per_problem_list": lst,
            "krw_per_problem_batch": batch * KRW_PER_USD, "krw_per_problem_list": lst * KRW_PER_USD,
            "stop_reasons": {s: sum(1 for r in rows if r.get("stop") == s) for s in {r.get("stop") for r in rows}}}


# --------------------------------------------------------------------------------------------- Part B (T2)
def t2_call(cl, q: str, cids: list[str], text: dict[str, str], template: str, stage: str) -> dict:
    """One direct request per query (thinking disabled, effort low), up to T2_TRIES tries; returns {cid: flag or None, tokens}."""
    prompt = t2_prompt(text[q], [text[c] for c in cids], template)
    tin = tout = 0
    flags = None
    for _ in range(T2_TRIES):
        m = cl.messages.create(model=rerank.MODEL, max_tokens=T2_MAX_TOKENS, thinking={"type": "disabled"}, output_config={"effort": "low"},
                               messages=[{"role": "user", "content": prompt}])
        tin, tout = tin + m.usage.input_tokens, tout + m.usage.output_tokens
        usd = (m.usage.input_tokens * LIST_PRICE[0] + m.usage.output_tokens * LIST_PRICE[1]) / 1e6
        log_usage("t2", q, rerank.MODEL, m.usage.input_tokens, m.usage.output_tokens, usd, stage)
        flags = parse_t2("".join(b.text for b in m.content if b.type == "text"), len(cids)) if m.stop_reason != "max_tokens" else None
        if flags:
            break
    return {"qid": q, "cids": cids, "flags": flags, "n": len(cids), "in": tin, "out": tout}


def run_t2(items: dict[str, list[str]], text: dict[str, str], template: str, stage: str) -> list[dict]:
    cl = ev.client()
    spent0 = ev.spent_usd()
    if spent0 + 0.0004 * len(items) > CAP_USD:
        raise SystemExit("T2 would pass the cap")
    with cf.ThreadPoolExecutor(8) as ex:
        return list(ex.map(lambda kv: t2_call(cl, kv[0], kv[1], text, template, stage), items.items()))


def judged_old_pairs() -> tuple[dict[str, list[str]], dict[tuple[str, str], bool]]:
    """Earlier judged pairs (data/bank/eval: rule + extra + displayed-list pools) per query and their OR(A,B) flag."""
    old_dir = BANK / "eval"
    qs = json.loads((old_dir / "queries.json").read_text(encoding="utf-8"))["queries"]
    lists = {}
    for name in ("rankings_rule.json", "rankings_extra.json"):
        for sysl in json.loads((old_dir / name).read_text(encoding="utf-8")).values():
            for q, cs in sysl.items():
                lists.setdefault(q, set()).update(cs)
    flag, per = {}, {}
    for pool in ("rule", "extra", "disp"):
        a = ev.read_valid(old_dir / "judg" / pool / "A.tsv")
        b = ev.read_valid(old_dir / "judg" / pool / "B.tsv")
        for pid in set(a) & set(b):
            flag[pid] = (a[pid][2] == "1" or b[pid][2] == "1" or a[pid][3] == "1" or b[pid][3] == "1")
    from pilot.gold_packets import pair_id
    pairs = {}
    for q in qs:
        cs = sorted((c for c in lists.get(q, ()) if pair_id(q, c) in flag), key=lambda c: ev.hkey("t2-order", q + c))
        if cs:
            per[q] = cs
    for q, cs in per.items():
        for c in cs:
            pairs[(q, c)] = flag[pair_id(q, c)]
    return per, pairs


def t2_metrics(results: list[dict], flag_of: dict[tuple[str, str], bool]) -> dict:
    rows = []
    for r in results:
        for i, c in enumerate(r["cids"]):
            rows.append((None if r["flags"] is None else bool(r["flags"][i]), flag_of[(r["qid"], c)]))
    return flags_vs_judges(rows)


def stage_t2_tune() -> None:
    """Run the current T2_PROMPT on the earlier judged pairs only. Each run is appended to the tuning log."""
    per, flag_of = judged_old_pairs()
    text, _ = rerank.load_inputs(None)
    res = run_t2(per, text, T2_PROMPT, "t2_tune")
    m = t2_metrics(res, flag_of)
    ok_med = rerank_template_metrics(flag_of)
    rec = {"time": dt.datetime.now().isoformat(timespec="seconds"), "prompt_sha256": hashlib.sha256(T2_PROMPT.encode()).hexdigest()[:12], "n_pairs": len(flag_of),
           "queries": len(per), "t2": m, "rerank_template_flag_same_pairs": ok_med}
    with T2_TUNE_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps(rec, ensure_ascii=False, indent=1))


def rerank_template_metrics(flag_of: dict[tuple[str, str], bool]) -> dict:
    rr = pl.read_parquet(BANK / "rerank.parquet").select("qid", "cid", "template")
    t = {(q, c): bool(x) for q, c, x in rr.iter_rows()}
    return ev.flag_metrics([(t[k], v) for k, v in flag_of.items() if k in t])


def stage_t2_freeze() -> None:
    if T2_PROMPT_FILE.exists():
        sys.exit("t2_prompt.txt already exists: the prompt is frozen")
    n_runs = len(T2_TUNE_LOG.read_text(encoding="utf-8").splitlines()) if T2_TUNE_LOG.exists() else 0
    stamp = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    head = (f"# T2 template-check prompt, frozen {stamp} (deviation 90), sha256 {hashlib.sha256(T2_PROMPT.encode()).hexdigest()[:16]}\n"
            f"# tuned on {n_runs} run(s) over the earlier judged pairs of data/bank/eval only (log: data/bank/eval2/t2_tune_log.jsonl); no fresh pair was judged yet\n"
            f"# call: claude-haiku-5-5, thinking disabled, effort low, max_tokens {T2_MAX_TOKENS}; the lines below are the exact prompt, {{q}} and {{c}} are filled in\n")
    T2_PROMPT_FILE.write_text(head + T2_PROMPT, encoding="utf-8")
    print("frozen", T2_PROMPT_FILE)


def load_frozen_t2() -> str:
    txt = T2_PROMPT_FILE.read_text(encoding="utf-8")
    body = "\n".join(ln for ln in txt.split("\n") if not ln.startswith("# "))
    assert body == T2_PROMPT, "t2_prompt.txt differs from T2_PROMPT in improve.py"
    return body


# --------------------------------------------------------------------------------------------- judging
def fresh_lists(d: dict) -> dict[str, dict[str, list[str]]]:
    fresh = load_queries()["fresh"]
    nbrs = rerank.load_inputs(None)[1]
    nt_all, _ = nt_rankings(nbrs)
    r20 = ev.system_lists(d["rr"], fresh)["R20"]
    missing = [q for q in fresh if q not in nt_all]
    if missing:
        raise SystemExit(f"{len(missing)} fresh queries without a valid NT reply: {missing[:5]}")
    return {"R20": r20, "NT": {q: nt_all[q][:5] for q in fresh}}


def stage_judge() -> None:
    load_frozen_t2()  # judging of fresh pairs starts only after T2 is frozen
    d = ev.load_all()
    lists = fresh_lists(d)
    (EVAL2 / "rankings.json").write_text(json.dumps(lists, ensure_ascii=False), encoding="utf-8")
    pairs = ev.pairs_of(lists)
    print("fresh queries", len(lists["R20"]), "pairs", len(pairs), flush=True)
    ev.judge_pairs(ev.client(), pairs, "nt", d["text"])


def fresh_frame(d: dict) -> tuple[pl.DataFrame, dict, list[tuple[str, str, str]]]:
    lists = json.loads((EVAL2 / "rankings.json").read_text(encoding="utf-8"))
    pairs = ev.pairs_of(lists)
    j = ev.judgment_frame(["nt"], pairs)
    assert j.height == len(pairs), "unjudged pairs left"
    return j, lists, pairs


def stage_report() -> None:
    d = ev.load_all()
    j, lists, pairs = fresh_frame(d)
    qs = load_queries()["fresh"]
    nbrs = rerank.load_inputs(None)[1]
    # ---- Part A
    s = ev.summarise(j, lists, qs, star="NT", base="R20")
    cost = nt_cost_stats(all_nt_queries(), nbrs)
    rule_a = nt_rule(s["delta"]["delta"], s["delta"]["ci_lo"], cost["usd_per_problem_batch"])
    nt_all, _ = nt_rankings(nbrs)
    med_top5 = {q: g.sort("new_rank")["cid"].to_list()[:5] for (q,), g in d["rr"].filter(pl.col("qid").is_in(all_nt_queries())).group_by("qid")}
    a = j["a"].to_numpy()
    b = j["b"].to_numpy()
    geo = [q for q in qs if d["sem"][q] in ev.GEOMETRY]
    oth = [q for q in qs if d["sem"][q] not in ev.GEOMETRY]
    part_a = {"candidate": "NT = claude-haiku-5-5, thinking disabled, effort low, max_tokens 2000, frozen prompt",
              "rule": f"adopt only if NT - R20 primary nDCG@5 >= {NT_ADOPT_DELTA} AND CI lower >= {NT_ADOPT_CI_LO} AND real cost < {NT_KRW_LIMIT} KRW at {KRW_PER_USD} KRW/USD (deviation 90)",
              "judged": s, "rule_outcome": rule_a,
              "geometry_heavy": ev.summarise(j, lists, geo, "NT", "R20")["delta"], "others": ev.summarise(j, lists, oth, "NT", "R20")["delta"],
              "top5_overlap_NT_vs_R20_fresh40": ev.overlap5({q: nt_all[q] for q in qs}, med_top5),
              "top5_overlap_NT_vs_R20_all200": ev.overlap5(nt_all, med_top5),
              "cost_and_validity_200": cost,
              "judging": {"pairs": j.height, "third_pass": int((abs(a - b) >= 2).sum()), "exact_agreement_AB": float((a == b).mean())},
              "medium_cost_same_queries": ev.medium_cost(all_nt_queries()),
              "usd_anthropic_this_task_so_far": round(ev.spent_usd(), 2)}
    (RES / "bank_improve_nt.json").write_text(json.dumps(part_a, indent=1, ensure_ascii=False), encoding="utf-8")
    print("NT", json.dumps({k: part_a[k] for k in ("judged", "rule_outcome", "top5_overlap_NT_vs_R20_fresh40")}, ensure_ascii=False)[:1500], flush=True)
    # ---- Part B on the fresh judged pairs
    template = load_frozen_t2()
    per: dict[str, list[str]] = {}
    for _, q, c in pairs:
        per.setdefault(q, []).append(c)
    flag_of = {(q, c): bool(i or cp) for q, c, i, cp in j.select("qid", "cid", "isomorph", "copy").iter_rows()}
    res = run_t2(per, d["text"], template, "t2_fresh")
    raw_t2 = EVAL2 / "t2_fresh_raw.json"
    raw_t2.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    m = t2_metrics(res, flag_of)
    m_med = rerank_template_metrics(flag_of)
    rule_b = t2_rule(m["recall"], m["precision"])
    bank_q = d["rr"]["qid"].n_unique()
    from bank import answer
    idx = answer.build_index(d["rr"])
    mean_len = float(np.mean([len(answer.display(rows)["similar"]) for rows in idx.values()]))
    proj = project_t2_cost([r["n"] for r in res], [r["in"] for r in res], [r["out"] for r in res], bank_q, mean_len)
    first_try = [r for r in res]
    per_q = {sem: flags_vs_judges([(None if r["flags"] is None else bool(r["flags"][i]), flag_of[(r["qid"], c)])
                                    for r in res if d["sem"][r["qid"]] in grp for i, c in enumerate(r["cids"])])
             for sem, grp in (("geometry_heavy", ev.GEOMETRY), ("others", set(ev.SEMESTERS) - ev.GEOMETRY))}
    part_b = {"candidate": "T2 = dedicated template check by claude-haiku-5-5 (thinking disabled, effort low), prompt frozen in results/pilot/t2_prompt.txt",
              "rule": f"adopt for display only if recall >= {T2_MIN_RECALL} and precision >= {T2_MIN_PRECISION} against OR(A,B) isomorph/copy flags on the fresh judged pairs (deviation 90)",
              "definition": "precision = P(judge flag | T2 flag), recall = P(T2 flag | judge flag); pairs = R20 and NT top-5 pool of the 40 fresh queries; an invalid T2 reply counts as not flagged",
              "t2": m, "rule_outcome": rule_b, "by_group": per_q, "rerank_template_flag_same_pairs": m_med,
              "tokens": {"calls": len(res), "in_mean": float(np.mean([r["in"] for r in first_try])), "out_mean": float(np.mean([r["out"] for r in first_try])),
                         "candidates_mean": float(np.mean([r["n"] for r in first_try]))},
              "projected_full_bank_cost": proj | {"note": "T2 on each bank item's displayed 'similar' list (mean length above), one call per item; list price measured, batch = 50%. Added to the current rerank cost."},
              "current_rerank_cost_usd_per_problem_batch": 0.00103,
              "usd_anthropic_this_task_so_far": round(ev.spent_usd(), 2)}
    (RES / "bank_improve_t2.json").write_text(json.dumps(part_b, indent=1, ensure_ascii=False), encoding="utf-8")
    print("T2", json.dumps({k: part_b[k] for k in ("t2", "rule_outcome", "rerank_template_flag_same_pairs", "projected_full_bank_cost")}, ensure_ascii=False)[:2000])


# --------------------------------------------------------------------------------------------- judge G (partial, text only)
def stage_gpt() -> None:
    from openai import OpenAI
    import pilot.judge_openai as jo
    from pilot.check_judgments import check, packet_ids
    from pilot.env_keys import env_vars
    from pilot.eval_gold import evaluate
    from pilot.gold_packets import HEADER, assert_blind
    d = ev.load_all()
    j, lists, pairs = fresh_frame(d)
    qs = load_queries()["fresh"]
    by_q: dict[str, list] = {}
    for p in pairs:
        by_q.setdefault(p[1], []).append(p)
    gdir = EVAL2 / "judg" / "nt" / "G"
    pdir = EVAL2 / "packets_G"
    gdir.mkdir(parents=True, exist_ok=True)
    pdir.mkdir(exist_ok=True)
    groups, cur = [], []
    for q in sorted(qs, key=lambda i: ev.hkey("bank-eval2-g", i)):
        if cur and sum(len(by_q[x]) for x in cur) + len(by_q[q]) > 24:
            groups.append(cur)
            cur = []
        cur.append(q)
    groups.append(cur)
    jo.OUT = gdir
    cl = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=env_vars("OPENROUTER_APY_KEY")["OPENROUTER_APY_KEY"], max_retries=5, timeout=900)
    worst = 0.0
    for k, g in enumerate(groups):
        ps = sorted((p for q in g for p in by_q[q]), key=lambda p: ev.hkey("bank-eval2-gorder", p[0]))
        name = f"p{k + 1:02d}"
        pk = pdir / f"{name}.md"
        pk.write_text(HEADER.format(name=name, n=len(ps)) + "\n" + "\n".join(ev.section(pid, d["text"][q], d["text"][c]) for pid, q, c in ps), encoding="utf-8")
        assert_blind(pk.read_text(encoding="utf-8"))
        if not check(gdir / f"{name}.tsv", packet_ids(pk)):
            continue
        if jo.spent() + max(worst, 0.12) > jo.SPEND_STOP:
            print(f"stop before {name}: spent {jo.spent():.2f}, worst packet {worst:.2f}", flush=True)
            break
        before = jo.spent()
        _, errs = jo.run_packet(cl, pk)
        worst = max(worst, jo.spent() - before)
        print(name, "ok" if not errs else errs, f"spent {jo.spent():.2f}", flush=True)
    done_q, g_lines = [], {}
    for k, g in enumerate(groups):
        if (pdir / f"p{k + 1:02d}.md").exists() and not check(gdir / f"p{k + 1:02d}.tsv", packet_ids(pdir / f"p{k + 1:02d}.md")):
            done_q += g
    for f in gdir.glob("p*.tsv"):
        g_lines.update(ev.read_valid(f))
    rows = [{"qid": q, "cid": c, "final": float(g_lines[pid][1]), "isomorph": g_lines[pid][2] == "1", "copy": g_lines[pid][3] == "1"}
            for pid, q, c in pairs if pid in g_lines and q in done_q]
    res = {"PARTIAL": len(done_q) < len(qs), "judge": "openai/gpt-6.1-sol via OpenRouter, text only, blind packets of ~24 pairs", "queries_fully_judged": len(done_q),
           "of": len(qs), "openrouter_spent_total": round(jo.spent(), 2), "spend_stop": jo.SPEND_STOP}
    if len(done_q) >= 3:
        sub = {k: {q: v for q, v in lists[k].items() if q in done_q} for k in ("R20", "NT")}
        r, _ = evaluate(pl.DataFrame(rows), sub, done_q, star="NT")
        res["G_text_only"] = {"systems": {s_: {k: round(v, 3) for k, v in x.items()} for s_, x in r["systems"].items()},
                              "NT_minus_R20": {k: round(v, 4) for k, v in r["delta"]["R20"]["primary"].items()}}
        rc, _ = evaluate(ev.judgment_frame(["nt"], [p for p in pairs if p[1] in done_q]), sub, done_q, star="NT")
        res["Claude_same_queries"] = {"NT_minus_R20": {k: round(v, 4) for k, v in rc["delta"]["R20"]["primary"].items()}}
    (RES / "bank_improve_gpt_partial.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False))


# --------------------------------------------------------------------------------------------- Part C
def stage_final() -> None:
    a = json.loads((RES / "bank_improve_nt.json").read_text(encoding="utf-8"))
    b = json.loads((RES / "bank_improve_t2.json").read_text(encoding="utf-8"))
    out = {"deviation": 90, "NT": {"adopt": a["rule_outcome"]["adopt"], "rule_outcome": a["rule_outcome"], "delta_vs_R20": a["judged"]["delta"],
                                   "R20_ndcg": a["judged"]["systems"]["R20"], "NT_ndcg": a["judged"]["systems"]["NT"],
                                   "cost_and_validity_200": a["cost_and_validity_200"], "top5_overlap_fresh40": a["top5_overlap_NT_vs_R20_fresh40"]},
           "T2": {"adopt": b["rule_outcome"]["adopt"], "rule_outcome": b["rule_outcome"], "metrics": b["t2"], "projected_full_bank_cost": b["projected_full_bank_cost"]},
           "usd_anthropic_this_task": round(ev.spent_usd(), 2), "note": "The full bank was not re-run and the demo not rebuilt: the lead decides."}
    (RES / "bank_improve.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False)[:2500])


def main() -> None:
    ap = argparse.ArgumentParser()
    stages = {"queries": stage_queries, "probe": stage_probe, "nt_run": stage_nt_run, "t2_tune": stage_t2_tune, "t2_freeze": stage_t2_freeze,
              "judge": stage_judge, "report": stage_report, "gpt": stage_gpt, "final": stage_final}
    ap.add_argument("stage", choices=list(stages))
    a = ap.parse_args()
    EVAL2.mkdir(parents=True, exist_ok=True)
    stages[a.stage]()


if __name__ == "__main__":
    main()
