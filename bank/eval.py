"""Bank evaluation (deviations 86 and 88).

python -m bank.eval queries            40 queries, saved before any judging
python -m bank.eval rule [--limit N]   rule pool: Z_txt top-5 and R20 top-5, judges A/B (+C), result -> results/pilot/bank_eval.json
python -m bank.eval low_run            effort=low rerun of the frozen prompt on 200 queries (separate raw files)
python -m bank.eval extra              report-only pool (a) (b) (c-quality) (d) -> results/pilot/bank_eval_extra.json
python -m bank.eval gpt                judge G (OpenRouter), text only, rule pool, partial if the budget runs out

Everything that goes to the API is logged to data/bank/eval/usage.jsonl; a stage stops when the projected total
Anthropic spend of this task would pass CAP_USD. Judgments are validated and never edited by hand.
"""
import argparse
import base64
import hashlib
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from bank import answer, rerank
from bank.fetch import BANK
from pilot import config as C
from pilot.check_judgments import LINE, PID
from pilot.eval_gold import evaluate
from pilot.gold_packets import HEADER, assert_blind, pair_id
from pilot.judge_api import MODELS, SUFFIX, parse_output
from pilot.metrics import paired_bootstrap

EVAL = BANK / "eval"
RES = C.RES_DIR
PREFIX = "bank-eval"
N_QUERIES = 40
SEMESTERS = ["중1-1", "중1-2", "중2-1", "중2-2", "중3-1", "중3-2"]
GEOMETRY = {"중1-2", "중2-2", "중3-2"}
MIN_CHARS = rerank.MIN_CHARS
CAP_USD = 12.0
HOLDS_DELTA = 0.05
# batch $/1M input, output
PRICE = {"claude-sonnet-5-5": (1.0, 5.0), "claude-opus-5-5": (2.0, 10.0), "claude-haiku-5-5": rerank.BATCH_PRICE}
EST_USD = {"A": 0.012, "B": 0.025, "C": 0.025, "idea": 0.012, "low": 0.0015}  # per request until real numbers exist
POLL_S = 30
USAGE = EVAL / "usage.jsonl"
NOTE = "\nThe original problem images follow; use them, including any figure, together with the text above."


# ----------------------------------------------------------------------------- pure parts
def hkey(tag: str, x: str) -> str:
    return hashlib.sha256(f"{tag}|{x}".encode()).hexdigest()


def choose_queries(sem_of: dict[str, str], usable: set[str], n: int = N_QUERIES, prefix: str = PREFIX) -> list[str]:
    """As even as possible over the semesters: the semesters that get the extra problem are the first (n % 6) in sha256 order of
    their name; inside a semester the usable items in sha256 order of 'prefix|id'. Returned in global hash order."""
    sems = sorted(set(sem_of.values()), key=lambda s: hkey(prefix + "-sem", s))
    base, extra = divmod(n, len(sems))
    quota = {s: base + (k < extra) for k, s in enumerate(sems)}
    picked: list[str] = []
    for s in sems:
        ids = sorted((i for i in usable if sem_of.get(i) == s), key=lambda i: hkey(prefix, i))
        picked += ids[:quota[s]]
    return sorted(picked, key=lambda i: hkey(prefix, i))


def final_grade(a: int, b: int, c: int | None) -> float:
    """mean(A, B); median(A, B, C) when |A-B| >= 2 (C is then required)."""
    if abs(a - b) >= 2:
        if c is None:
            raise ValueError("third pass required")
        return float(statistics.median([a, b, c]))
    return (a + b) / 2


def section(pid: str, q_text: str, c_text: str) -> str:
    return f"## {pid}\n**Query problem:**\n{q_text.strip()}\n\n**Candidate problem:**\n{c_text.strip()}\n\n---\n"


def single_packet(pid: str, q_text: str, c_text: str) -> str:
    return HEADER.format(name=pid, n=1) + "\n" + section(pid, q_text, c_text)


def system_lists(rr: pl.DataFrame, qids: list[str]) -> dict[str, dict[str, list[str]]]:
    """Z_txt top-5 (z_rank), R20 top-5 (new_rank, template last) and R20 ordered by grade then z_rank without demotion."""
    d = rr.filter(pl.col("qid").is_in(qids))
    out: dict[str, dict[str, list[str]]] = {"Z_txt": {}, "R20": {}, "R20_nodemote": {}}
    for q, g in d.group_by("qid"):
        q = q[0]
        out["Z_txt"][q] = g.sort("z_rank")["cid"].to_list()[:5]
        out["R20"][q] = g.sort("new_rank")["cid"].to_list()[:5]
        out["R20_nodemote"][q] = g.sort(["grade", "z_rank"], descending=[True, False])["cid"].to_list()[:5]
    return out


def pairs_of(lists: dict[str, dict[str, list[str]]]) -> list[tuple[str, str, str]]:
    """Union of the (query, candidate) pairs of the given systems as (pair_id, qid, cid), in hash order."""
    s = {(q, c) for ls in lists.values() for q, l in ls.items() for c in l}
    return sorted(((pair_id(q, c), q, c) for q, c in s), key=lambda p: hkey("bank-eval-order", p[0]))


def returned_set(rows: list[dict], cap: int = 5) -> list[str]:
    """Candidates of the displayed 'similar' list (bank/answer.py: grade >= 2, not template), first `cap` in new_rank order."""
    return [x["cid"] for x in answer.display(rows)["similar"]][:cap]


def precision(returned: dict[str, list[str]], final: dict[tuple[str, str], float], thr: float = 2.0) -> dict:
    """Pooled and per-query-mean share of returned candidates whose judged final grade is >= thr; queries with an empty set
    are counted in the 'empty' field and left out of the means."""
    tot = hit = 0
    per = []
    for q, cs in returned.items():
        g = [final[(q, c)] >= thr for c in cs]
        tot += len(g)
        hit += sum(g)
        if g:
            per.append(sum(g) / len(g))
    return {"pooled": hit / tot if tot else None, "per_query_mean": float(np.mean(per)) if per else None,
            "n_returned": tot, "empty": sum(1 for cs in returned.values() if not cs)}


def flag_metrics(pairs: list[tuple[bool, bool]]) -> dict:
    """pairs = (haiku_template, judge_flag). Precision = P(judge | haiku), recall = P(haiku | judge)."""
    tp = sum(h and j for h, j in pairs)
    ph, pj = sum(h for h, _ in pairs), sum(j for _, j in pairs)
    return {"n": len(pairs), "haiku_flagged": ph, "judge_flagged": pj, "both": tp,
            "precision": tp / ph if ph else None, "recall": tp / pj if pj else None}


def overlap5(a: dict[str, list[str]], b: dict[str, list[str]]) -> float:
    qs = [q for q in a if q in b]
    return float(np.mean([len(set(a[q][:5]) & set(b[q][:5])) / 5 for q in qs])) if qs else float("nan")


def check_line(text: str, pid: str) -> str | None:
    """The single valid judgment line for pid in a reply, else None."""
    lines = parse_output(text)
    return lines[0] if len(lines) == 1 and lines[0].startswith(pid + "\t") else None


IDEA_RE = re.compile(r"^(yes|partly|no)\t\S.*$")


def check_idea(text: str) -> str | None:
    lines = [ln.strip() for ln in text.splitlines() if IDEA_RE.match(ln.strip())]
    return lines[0] if len(lines) == 1 else None


# ----------------------------------------------------------------------------- data
def load_all() -> dict:
    items = pl.read_parquet(BANK / "items.parquet").select("id", "majorUnit")
    ocr = pl.read_parquet(BANK / "ocr_prob.parquet").select("id", "text")
    rr = pl.read_parquet(BANK / "rerank.parquet")
    return {"sem": dict(items.iter_rows()), "text": dict(ocr.iter_rows()), "rr": rr}


def crop_block(i: str) -> dict:
    data = base64.standard_b64encode((BANK / "crops" / f"{i}.webp").read_bytes()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/webp", "data": data}}


# ----------------------------------------------------------------------------- API plumbing
def client():
    from pilot.judge_api import load_key
    import anthropic
    load_key()
    return anthropic.Anthropic()


def spent_usd() -> float:
    if not USAGE.exists():
        return 0.0
    return sum(json.loads(x)["usd"] for x in USAGE.read_text(encoding="utf-8").splitlines() if x.strip())


def mean_cost(kind: str) -> float:
    rows = [json.loads(x) for x in USAGE.read_text(encoding="utf-8").splitlines() if x.strip()] if USAGE.exists() else []
    c = [r["usd"] for r in rows if r["kind"] == kind]
    return float(np.mean(c)) if len(c) >= 5 else EST_USD[kind]


def guard(kind: str, n: int) -> None:
    proj = spent_usd() + n * mean_cost(kind)
    print(f"[budget] spent {spent_usd():.2f}, +{n} x {kind} at {mean_cost(kind):.4f} -> projected {proj:.2f} (cap {CAP_USD})", flush=True)
    if proj > CAP_USD:
        raise SystemExit(f"projected Anthropic spend {proj:.2f} above cap {CAP_USD}: stop")


def record_batch_event(path: Path, record: dict) -> None:
    """Durable submission receipt; keeps the existing batch recoverable after a polling failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + chr(10))
        f.flush()
        os.fsync(f.fileno())


def run_batch(cl, reqs: dict[str, tuple[str, dict]], stage: str) -> dict[str, dict]:
    """reqs = {custom_id: (kind, params)}; submit one batch, wait, log usage. Returns {custom_id: {text, stop, in, out}}
    (a request that did not succeed is missing). Resubmitting is not automatic: a crash leaves the batch id in the log."""
    if not reqs:
        return {}
    journal = EVAL / "batch_requests.jsonl"
    record_batch_event(journal, {"state": "intent", "stage": stage, "ids": sorted(reqs), "models": sorted({p["model"] for _, p in reqs.values()})})
    b = cl.messages.batches.create(requests=[{"custom_id": k, "params": p} for k, (_, p) in reqs.items()])
    record_batch_event(journal, {"state": "submitted", "stage": stage, "batch": b.id, "ids": sorted(reqs)})
    print(f"[{stage}] batch {b.id} {len(reqs)} requests", flush=True)
    while (s := cl.messages.batches.retrieve(b.id)).processing_status != "ended":
        time.sleep(POLL_S)
    print(f"[{stage}] ended", s.request_counts.to_dict(), flush=True)
    out = {}
    EVAL.mkdir(parents=True, exist_ok=True)
    with USAGE.open("a", encoding="utf-8") as f:
        for r in cl.messages.batches.results(b.id):
            if r.result.type != "succeeded":
                print(f"[{stage}] {r.custom_id}: {r.result.type}", flush=True)
                continue
            m = r.result.message
            kind, p = reqs[r.custom_id]
            pi, po = PRICE[p["model"]]
            usd = (m.usage.input_tokens * pi + m.usage.output_tokens * po) / 1e6
            f.write(json.dumps({"id": r.custom_id, "kind": kind, "stage": stage, "model": p["model"], "batch": b.id, "in": m.usage.input_tokens,
                                "out": m.usage.output_tokens, "stop": m.stop_reason, "usd": round(usd, 5)}) + "\n")
            out[r.custom_id] = {"text": "".join(x.text for x in m.content if x.type == "text"), "stop": m.stop_reason,
                                "in": m.usage.input_tokens, "out": m.usage.output_tokens}
    record_batch_event(journal, {"state": "collected", "stage": stage, "batch": b.id})
    return out


def read_valid(path: Path) -> dict[str, list[str]]:
    if not path.exists():
        return {}
    return {ln.split("\t")[0]: ln.split("\t") for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()}


RETRY_NOTE = "\nCopy the pair_id exactly as written above, including the capital letter P; reply with the one line only."


def judge_request(judge: str, pid: str, q: str, c: str, text: dict[str, str], retry: bool = False) -> tuple[str, dict]:
    body = single_packet(pid, text[q], text[c])
    assert_blind(body)
    content = [{"type": "text", "text": body + SUFFIX + NOTE + (RETRY_NOTE if retry else "")}, {"type": "text", "text": "QUERY image:"}, crop_block(q),
               {"type": "text", "text": "CANDIDATE image:"}, crop_block(c)]
    return judge, {"model": MODELS["A" if judge == "A" else "B"], "max_tokens": 16000, "output_config": {"effort": "high"},
                   "messages": [{"role": "user", "content": content}]}


LENIENT = re.compile(r"^\S*	([0-3])	([01])	([01])	(\S.*)$")


def lenient_line(text: str, pid: str) -> str | None:
    """Last line of a reply that has the judgment shape but a mangled pair_id (case, truncation); the id is replaced by the
    known one. Used only after 3 strict tries failed, only because a request holds a single pair; logged in lenient.json."""
    for ln in reversed([x.strip() for x in text.splitlines() if x.strip()]):
        m = LENIENT.match(ln)
        if m:
            return f"{pid}	{m[1]}	{m[2]}	{m[3]}	{m[4]}"
    return None


def lenient_fill(d: Path, miss: list[tuple[str, str]]) -> int:
    inv = d / "invalid.jsonl"
    last = {}
    for ln in (inv.read_text(encoding="utf-8").splitlines() if inv.exists() else []):
        r = json.loads(ln)
        last[r["id"]] = r
    n = 0
    log = d / "lenient.json"
    done = json.loads(log.read_text(encoding="utf-8")) if log.exists() else []
    for j, pid in miss:
        r = last.get(f"{j}__{pid}")
        line = lenient_line(r["text"], pid) if r and r["stop"] != "max_tokens" else None
        if line:
            with (d / f"{j}.tsv").open("a", encoding="utf-8") as f:
                f.write(line + "\n")
            done.append(f"{j}__{pid}")
            n += 1
    log.write_text(json.dumps(done), encoding="utf-8")
    return n


def judge_pairs(cl, pairs: list[tuple[str, str, str]], pool: str, text: dict[str, str], tries: int = 3) -> None:
    """Judges A (Sonnet) and B (Opus), one pair per request, both crops attached; invalid replies retried (3 tries in all);
    third pass C (Opus) where |A-B| >= 2. Valid lines are appended to data/bank/eval/judg/<pool>/{A,B,C}.tsv."""
    d = EVAL / "judg" / pool
    d.mkdir(parents=True, exist_ok=True)
    for attempt in range(tries):
        have = {j: read_valid(d / f"{j}.tsv") for j in "ABC"}
        todo = {j: [p for p in pairs if p[0] not in have[j]] for j in "AB"}
        both = {p[0] for p in pairs if p[0] in have["A"] and p[0] in have["B"]}
        todo["C"] = [p for p in pairs if p[0] in both and abs(int(have["A"][p[0]][1]) - int(have["B"][p[0]][1])) >= 2 and p[0] not in have["C"]]
        n = sum(len(v) for v in todo.values())
        if not n:
            return
        print(f"[{pool}] round {attempt + 1}: A {len(todo['A'])} B {len(todo['B'])} C {len(todo['C'])}", flush=True)
        for j in "ABC":
            guard("A" if j == "A" else "B", len(todo[j]))
        reqs = {}
        for j in "ABC":
            for pid, q, c in todo[j]:
                judge, params = judge_request(j, pid, q, c, text, retry=attempt > 0)
                reqs[f"{j}__{pid}"] = ("A" if j == "A" else ("B" if j == "B" else "C"), params)
        res = run_batch(cl, reqs, f"{pool}-judge-r{attempt + 1}")
        bad = 0
        for cid, r in res.items():
            j, pid = cid.split("__")
            line = check_line(r["text"], pid) if r["stop"] != "max_tokens" else None
            if line is None:
                bad += 1
                with (d / "invalid.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"id": cid, "stop": r["stop"], "text": r["text"][:1500]}, ensure_ascii=False) + "\n")
                continue
            with (d / f"{j}.tsv").open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        print(f"[{pool}] round {attempt + 1}: {len(res)} replies, {bad} invalid, {len(reqs) - len(res)} not returned", flush=True)
    have = {j: read_valid(d / f"{j}.tsv") for j in "ABC"}
    miss = [(j, p[0]) for p in pairs for j in "AB" if p[0] not in have[j]]
    if miss and tries > 1:
        filled = lenient_fill(d, miss)
        print(f"[{pool}] {len(miss)} judgments still invalid after {tries} tries; lenient id fallback filled {filled}", flush=True)
        if filled:
            return judge_pairs(cl, pairs, pool, text, tries=1)
    if miss:
        raise SystemExit(f"{len(miss)} pairs still without A/B after {tries} tries: {miss[:5]}")


def judgment_frame(pool_dirs: list[str], pairs: list[tuple[str, str, str]], judge_set: str = "claude") -> pl.DataFrame:
    """qid, cid, a, b, c, final, isomorph, copy (flags OR(A,B)) for the pairs, reading the given pool folders (first hit wins)."""
    rows = []
    for pid, q, c in pairs:
        got = {}
        for pool in pool_dirs:
            for j in "ABC":
                v = read_valid(EVAL / "judg" / pool / f"{j}.tsv").get(pid)
                if v and j not in got:
                    got[j] = v
        if "A" not in got or "B" not in got:
            continue
        a, b = int(got["A"][1]), int(got["B"][1])
        cg = int(got["C"][1]) if "C" in got else None
        rows.append({"qid": q, "cid": c, "a": a, "b": b, "c": cg, "final": final_grade(a, b, cg),
                     "isomorph": got["A"][2] == "1" or got["B"][2] == "1", "copy": got["A"][3] == "1" or got["B"][3] == "1"})
    return pl.DataFrame(rows, schema={"qid": pl.String, "cid": pl.String, "a": pl.Int64, "b": pl.Int64, "c": pl.Int64, "final": pl.Float64,
                                      "isomorph": pl.Boolean, "copy": pl.Boolean})


def summarise(j: pl.DataFrame, lists: dict, qids: list[str], star: str, base: str) -> dict:
    """Per-system primary and with-isomorph nDCG@5, P@5, and the paired bootstrap star - base on `qids`."""
    res, pq = evaluate(j, lists, qids, star=star)
    out = {"n_queries": len(qids), "systems": {s: {k: round(v, 3) for k, v in d.items()} for s, d in res["systems"].items()}}
    out["delta_vs"] = {s: {v: {k: round(x, 4) for k, x in dd[v].items()} for v in ("primary", "with_iso")} for s, dd in res["delta"].items()}
    return out | {"delta": out["delta_vs"][base]["primary"]}


# ----------------------------------------------------------------------------- stages
def stage_queries() -> None:
    d = load_all()
    rq = set(d["rr"]["qid"].unique().to_list())
    usable = {i for i in rq if len(d["text"].get(i) or "") >= MIN_CHARS and (BANK / "crops" / f"{i}.webp").exists()}
    qs = choose_queries(d["sem"], usable)
    EVAL.mkdir(parents=True, exist_ok=True)
    if (EVAL / "queries.json").exists():
        sys.exit("queries.json already exists: the list is fixed")
    per = {s: sum(d["sem"][q] == s for q in qs) for s in SEMESTERS}
    (EVAL / "queries.json").write_text(json.dumps({"rule": "deviation 86: quotas by semester (first 40%6 semesters in sha256 order get +1), "
                                                   "items by sha256('bank-eval|'+id), ocr>=20 chars, crop present, present in rerank.parquet",
                                                   "per_semester": per, "queries": qs}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(len(qs), per)


def load_queries() -> list[str]:
    return json.loads((EVAL / "queries.json").read_text(encoding="utf-8"))["queries"]


def stage_rule(limit: int | None) -> None:
    d = load_all()
    qs = load_queries()
    lists_all = system_lists(d["rr"], qs)
    lists = {k: lists_all[k] for k in ("Z_txt", "R20")}
    (EVAL / "rankings_rule.json").write_text(json.dumps(lists, ensure_ascii=False), encoding="utf-8")
    pairs = pairs_of(lists)
    print("queries", len(qs), "pairs", len(pairs), flush=True)
    cl = client()
    judge_pairs(cl, pairs[:limit] if limit else pairs, "rule", d["text"])
    if limit:
        return
    j = judgment_frame(["rule"], pairs)
    assert j.height == len(pairs), "unjudged pairs left"
    res = summarise(j, lists, qs, star="R20", base="Z_txt")
    geo = [q for q in qs if d["sem"][q] in GEOMETRY]
    oth = [q for q in qs if d["sem"][q] not in GEOMETRY]
    res["holds"] = bool(res["delta"]["delta"] >= HOLDS_DELTA and res["delta"]["ci_lo"] > 0)
    res["rule"] = f"HOLDS only if R20 - Z_txt primary nDCG@5 >= {HOLDS_DELTA} with CI lower bound > 0 over all {len(qs)} queries (deviation 86)"
    res["geometry_heavy"] = summarise(j, lists, geo, "R20", "Z_txt")
    res["others"] = summarise(j, lists, oth, "R20", "Z_txt")
    res["per_semester_delta"] = {s: summarise(j, lists, [q for q in qs if d["sem"][q] == s], "R20", "Z_txt")["delta"]["delta"] for s in SEMESTERS}
    final = {(q, c): f for q, c, f in j.select("qid", "cid", "final").iter_rows()}
    flagged = {(q, c) for q, c, i, cp in j.select("qid", "cid", "isomorph", "copy").iter_rows() if i or cp}
    by_q = {q: g.to_dicts() for (q,), g in d["rr"].filter(pl.col("qid").is_in(qs)).group_by("qid")}
    ret = {q: returned_set(by_q[q]) for q in qs}
    res["returned_set"] = {"definition": "bank/answer.py display()['similar'] (Haiku grade>=2, not template), first 5 in new_rank order; precision = judged final>=2",
                           "all": precision(ret, final), "geometry_heavy": precision({q: ret[q] for q in geo}, final),
                           "others": precision({q: ret[q] for q in oth}, final),
                           "final_ge2_and_not_judge_flagged": precision({q: [c for c in ret[q] if (q, c) not in flagged] for q in qs}, final),
                           "plan_target": 0.70}
    disp = {q: answer.display(by_q[q]) for q in qs}
    na = {q: disp[q]["no_analog"] for q in qs}
    res["no_analog"] = {"share_all": float(np.mean(list(na.values()))), "share_geometry_heavy": float(np.mean([na[q] for q in geo])),
                        "share_others": float(np.mean([na[q] for q in oth])), "n": int(sum(na.values())),
                        "of_which_a_judged_analog_exists_in_pool": int(sum(na[q] and any(final[(q, c)] >= 2 for (qq, c) in final if qq == q) for q in qs)),
                        "queries_with_no_judged_final_ge2_in_pool": int(sum(not any(f >= 2 for (qq, _), f in final.items() if qq == q) for q in qs))}
    a, b = j["a"].to_numpy(), j["b"].to_numpy()
    res["judging"] = {"pairs": j.height, "third_pass": int((abs(a - b) >= 2).sum()), "flagged_pairs": len(flagged),
                      "exact_agreement_AB": float((a == b).mean()), "mean_abs_gap": float(abs(a - b).mean()),
                      "usd_anthropic_all_stages_so_far": round(spent_usd(), 2)}
    res["limits"] = "LLM rubric, no teacher validation; compares two systems over shared candidates (cannot see analogs missing from the top-20)."
    j.write_parquet(EVAL / "rule_judgments.parquet")
    (RES / "bank_eval.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("holds", "delta", "geometry_heavy", "others", "returned_set", "no_analog")}, ensure_ascii=False)[:3000])


# ---- effort low
def low_queries(d: dict, qs: list[str]) -> list[str]:
    usable = sorted(set(d["rr"]["qid"].unique().to_list()) - set(qs), key=lambda i: hkey("bank-eval-low", i))
    return qs + usable[:200 - len(qs)]


def stage_low_run() -> None:
    d = load_all()
    qs = load_queries()
    sel = low_queries(d, qs)
    text, nbrs = rerank.load_inputs(None)
    raw_path = EVAL / "low_raw.jsonl"
    cl = client()
    done = {}
    attempts: dict[str, int] = {}
    first_ok: dict[str, bool] = {}
    for line in (raw_path.read_text(encoding="utf-8").splitlines() if raw_path.exists() else []):
        r = json.loads(line)
        attempts[r["qid"]] = attempts.get(r["qid"], 0) + 1
        first_ok.setdefault(r["qid"], r["ok"])
        if r["ok"]:
            done[r["qid"]] = r
    for rnd in range(3):
        todo = [q for q in sel if q not in done and attempts.get(q, 0) < 3 and q in nbrs]
        if not todo:
            break
        guard("low", len(todo))
        reqs = {}
        for q in todo:
            p = rerank.request(q, rerank.prompt_for(q, text, nbrs))
            p["params"]["output_config"] = {"effort": "low"}
            reqs[q] = ("low", p["params"])
        res = run_batch(cl, reqs, f"low-r{rnd + 1}")
        with raw_path.open("a", encoding="utf-8") as f:
            for q in todo:
                r = res.get(q)
                rec = {"qid": q, "effort": "low", "ok": False, "text": "", "in": 0, "out": 0}
                if r:
                    ok = r["stop"] != "max_tokens" and rerank.parse_response(r["text"], len(nbrs[q])) is not None
                    rec |= {"text": r["text"], "in": r["in"], "out": r["out"], "stop": r["stop"], "ok": ok}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                attempts[q] = attempts.get(q, 0) + 1
                first_ok.setdefault(q, rec["ok"])
                if rec["ok"]:
                    done[q] = rec
    print("low valid", len(done), "of", len(sel), flush=True)


def low_rankings(sel: list[str]) -> tuple[dict[str, list[str]], dict]:
    """(qid -> top-5 cids by new_rank under effort low, raw stats) from low_raw.jsonl; only valid replies."""
    text, nbrs = rerank.load_inputs(None)
    rows = [json.loads(x) for x in (EVAL / "low_raw.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    ok = {r["qid"]: r for r in rows if r["ok"]}
    first = {}
    for r in rows:
        first.setdefault(r["qid"], r)
    out = {}
    for q, r in ok.items():
        idea, got = rerank.parse_response(r["text"], len(nbrs[q]))
        cands = [{"cid": c, "z_rank": z, "grade": got[i + 1][0], "template": got[i + 1][1]} for i, (c, z) in enumerate(nbrs[q])]
        out[q] = [c["cid"] for c in rerank.order_candidates(cands)][:5]
    pin, pout = rerank.BATCH_PRICE
    usd = lambda rs: sum(r["in"] * pin + r["out"] * pout for r in rs) / 1e6
    stats = {"queries": len(sel), "valid_first_attempt": sum(first[q]["ok"] for q in sel if q in first) / len(sel),
             "valid_final": sum(q in ok for q in sel) / len(sel), "requests": len(rows),
             "usd_total_batch": round(usd(rows), 4), "usd_per_problem_batch": round(usd(rows) / len(sel), 5),
             "out_tokens_mean_first_attempt": float(np.mean([first[q]["out"] for q in sel if q in first]))}
    return out, stats


def medium_cost(sel: list[str]) -> dict:
    """Real batch cost per problem at effort medium, same queries, from rerank_raw.jsonl (all attempts counted)."""
    pin, pout = rerank.BATCH_PRICE
    rows = [r for r in rerank.load_raw() if r["qid"] in set(sel)]
    return {"usd_per_problem_batch": round(sum(r["in"] * pin + r["out"] * pout for r in rows) / 1e6 / len(sel), 5),
            "out_tokens_mean_all_attempts": float(np.mean([r["out"] for r in rows])), "requests": len(rows),
            "valid_first_attempt": float(np.mean([next(r for r in rows if r["qid"] == q)["ok"] for q in sel]))}


# ---- IDEA truth
IDEA_PROMPT = """You check a one-line summary of a Korean middle-school maths problem.
IDEA line: {idea}

Problem (OCR text; the original image is attached and may show a figure):
{text}

Question: does the IDEA line correctly name what this problem is meant to practise, including its decisive step?
yes = correct and specific; partly = right topic but the decisive step is wrong, missing or too vague, or only part of a multi-part problem is covered; no = wrong or unrelated.
Return exactly one line and nothing else: verdict<TAB>short reason in English (max 15 words, no tabs), where verdict is yes, partly or no."""


def idea_requests(items: list[tuple[str, str, str]], text: dict[str, str]) -> dict[str, tuple[str, dict]]:
    """items = (request key, problem id, idea). One request per item, Opus, crop attached."""
    return {k: ("idea", {"model": MODELS["B"], "max_tokens": 16000, "output_config": {"effort": "high"},
                         "messages": [{"role": "user", "content": [{"type": "text", "text": IDEA_PROMPT.format(idea=idea, text=text[i].strip())},
                                                                     crop_block(i)]}]}) for k, i, idea in items}


def stage_idea(d: dict, qs: list[str], cl) -> dict:
    idea_of = dict(d["rr"].select("qid", "idea").unique(subset="qid").iter_rows())
    top3 = {q: g.sort("new_rank")["cid"].to_list()[:3] for (q,), g in d["rr"].filter(pl.col("qid").is_in(qs)).group_by("qid")}
    items = [(f"Q__{q}", q, idea_of[q]) for q in qs]
    skipped = 0
    for q in qs:
        for k, c in enumerate(top3[q]):
            if c in idea_of:
                items.append((f"C{k + 1}__{q}__{c}", c, idea_of[c]))
            else:
                skipped += 1
    path = EVAL / "idea_truth.tsv"
    have = read_valid(path)
    for attempt in range(3):
        todo = [it for it in items if it[0] not in have]
        if not todo:
            break
        guard("idea", len(todo))
        reqs = idea_requests(todo, d["text"])
        hid = {"i" + hashlib.sha1(k.encode()).hexdigest()[:24]: k for k in reqs}  # custom_id is limited to 64 characters
        res = run_batch(cl, {h: reqs[k] for h, k in hid.items()}, f"idea-r{attempt + 1}")
        with path.open("a", encoding="utf-8") as f:
            for h, r in res.items():
                k = hid[h]
                line = check_idea(r["text"]) if r["stop"] != "max_tokens" else None
                if line:
                    f.write(k + "\t" + line + "\n")
                    have[k] = [k] + line.split("\t")
    cnt = lambda pre: {v: sum(1 for k, x in have.items() if k.startswith(pre) and x[1] == v) for v in ("yes", "partly", "no")}
    q_c, c_c = cnt("Q__"), {v: sum(cnt(f"C{k}__")[v] for k in (1, 2, 3)) for v in ("yes", "partly", "no")}
    geo = lambda q: d["sem"][q] in GEOMETRY
    def split(g: bool) -> dict:
        ks = [k for k in have if (geo(k.split("__")[1]) == g)]
        return {v: sum(1 for k in ks if have[k][1] == v) for v in ("yes", "partly", "no")}
    return {"judge": "claude-opus-5-5, one request per problem with crop; IDEA line of the problem judged against that problem",
            "query_idea": q_c, "candidate_idea_top3": c_c, "candidates_without_idea_line": skipped,
            "geometry_heavy": split(True), "others": split(False), "n_items": len(items), "n_judged": len(have)}


# ---- extra pool
def stage_extra() -> None:
    d = load_all()
    qs = load_queries()
    cl = client()
    rule_lists = json.loads((EVAL / "rankings_rule.json").read_text(encoding="utf-8"))
    sel = low_queries(d, qs)
    low_top, low_stats = low_rankings(sel)
    all_lists = system_lists(d["rr"], qs)
    lists = {"Z_txt": rule_lists["Z_txt"], "R20": rule_lists["R20"], "R20_nodemote": all_lists["R20_nodemote"],
             "R20_low": {q: low_top[q] for q in qs if q in low_top}}
    (EVAL / "rankings_extra.json").write_text(json.dumps(lists, ensure_ascii=False), encoding="utf-8")
    rule_pairs = pairs_of({k: lists[k] for k in ("Z_txt", "R20")})
    new = [p for p in pairs_of(lists) if p[0] not in {x[0] for x in rule_pairs}]
    print("extra pool: new pairs", len(new), flush=True)
    judge_pairs(cl, new, "extra", d["text"])
    allp = pairs_of(lists)
    j = judgment_frame(["rule", "extra"], allp)
    assert j.height == len(allp)
    out: dict = {"pool": "rule + extra judgments (report only; the rule pool result in bank_eval.json is untouched); nDCG recomputed on this union pool",
                 "new_pairs_in_extra": len(new)}
    # (a) decomposition
    qa = [q for q in qs]
    out["a_decomposition"] = {"all": summarise(j, {k: lists[k] for k in ("Z_txt", "R20", "R20_nodemote")}, qa, "R20", "Z_txt"),
                              "note": "R20_nodemote = Haiku grade then z_rank, templates not moved last; delta_vs shows R20 - R20_nodemote and R20 - Z_txt"}
    out["a_decomposition"]["nodemote_vs_Z_txt"] = summarise(j, {k: lists[k] for k in ("Z_txt", "R20_nodemote")}, qa, "R20_nodemote", "Z_txt")["delta"]
    # (b) template flag
    fl = {(q, c): (bool(t)) for q, c, t in d["rr"].select("qid", "cid", "template").iter_rows()}
    jf = [(fl[(q, c)], bool(i or cp)) for q, c, i, cp in j.select("qid", "cid", "isomorph", "copy").iter_rows() if (q, c) in fl]
    rule_only = [(fl[(q, c)], bool(i or cp)) for q, c, i, cp in judgment_frame(["rule"], rule_pairs).select("qid", "cid", "isomorph", "copy").iter_rows()]
    rr = d["rr"]
    out["b_template_flag"] = {"judged_pairs_rule_pool": flag_metrics(rule_only), "judged_pairs_rule_plus_extra": flag_metrics(jf),
                              "haiku_template_rate_all_candidates": float(rr["template"].mean()),
                              "haiku_template_rate_top5_new_rank": float(rr.filter(pl.col("new_rank") <= 5)["template"].mean()),
                              "haiku_template_rate_z_top5": float(rr.filter(pl.col("z_rank") <= 5)["template"].mean()),
                              "queries_with_any_template_flag": float(rr.group_by("qid").agg(pl.col("template").max())["template"].mean()),
                              "judge_flag_rate_in_R20_top5_rule_pool": float(np.mean([bool(i or cp) for q, c, i, cp in j.select("qid", "cid", "isomorph", "copy").iter_rows()
                                                                                        if c in set(lists["R20"][q])]))}
    # (c) effort low
    med_tops = {q: g.sort("new_rank")["cid"].to_list()[:5] for (q,), g in rr.filter(pl.col("qid").is_in(sel)).group_by("qid")}
    ov_all, ov_40 = overlap5(low_top, med_tops), overlap5({q: low_top[q] for q in qs if q in low_top}, med_tops)
    lq = [q for q in qs if q in low_top]
    out["c_effort_low"] = {"low": low_stats, "medium_same_queries": medium_cost(sel), "mean_top5_overlap_low_vs_medium_200": ov_all,
                           "mean_top5_overlap_low_vs_medium_40": ov_40,
                           "judged_quality_40": summarise(j, {k: lists[k] for k in ("Z_txt", "R20", "R20_low")}, lq, "R20_low", "Z_txt") if lq else None,
                           "low_minus_medium_40": None}
    if lq:
        r_, pq = evaluate(j, {k: lists[k] for k in ("R20", "R20_low")}, lq, star="R20_low")
        out["c_effort_low"]["low_minus_medium_40"] = {k: round(v, 4) for k, v in r_["delta"]["R20"]["primary"].items()}
    out["d_idea_truth"] = stage_idea(d, qs, cl)
    # full displayed-list precision: the 'similar' items beyond the first 5 are judged in their own pool (not part of the nDCG pools)
    by_q = {q: g.to_dicts() for (q,), g in rr.filter(pl.col("qid").is_in(qs)).group_by("qid")}
    disp = {q: [x["cid"] for x in answer.display(by_q[q])["similar"]] for q in qs}
    seen_ids = {p[0] for p in allp}
    extra_disp = [p for p in pairs_of({"disp": disp}) if p[0] not in seen_ids]
    print("displayed-list pairs beyond the pools:", len(extra_disp), flush=True)
    judge_pairs(cl, extra_disp, "disp", d["text"])
    jd = judgment_frame(["rule", "extra", "disp"], pairs_of({"disp": disp}))
    fin = {(q, c): f for q, c, f in jd.select("qid", "cid", "final").iter_rows()}
    geo = [q for q in qs if d["sem"][q] in GEOMETRY]
    out["displayed_list"] = {"definition": "all of display()['similar'] (Haiku grade>=2, not template); precision = judged final>=2",
                             "mean_similar_len": float(np.mean([len(v) for v in disp.values()])),
                             "mean_same_template_len": float(np.mean([len(answer.display(by_q[q])["same_template"]) for q in qs])),
                             "precision_all": precision(disp, fin), "precision_geometry_heavy": precision({q: disp[q] for q in geo}, fin),
                             "precision_others": precision({q: disp[q] for q in qs if q not in set(geo)}, fin), "plan_target": 0.70,
                             "extra_pairs_judged": len(extra_disp)}
    out["usd_anthropic_all_stages_so_far"] = round(spent_usd(), 2)
    (RES / "bank_eval_extra.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False)[:3500])


# ---- judge G (partial)
def stage_gpt() -> None:
    from openai import OpenAI
    import pilot.judge_openai as jo
    from pilot.check_judgments import check, packet_ids
    from pilot.env_keys import env_vars
    d = load_all()
    qs = load_queries()
    lists = json.loads((EVAL / "rankings_rule.json").read_text(encoding="utf-8"))
    pairs = pairs_of(lists)
    by_q: dict[str, list] = {}
    for p in pairs:
        by_q.setdefault(p[1], []).append(p)
    gdir = EVAL / "judg" / "rule" / "G"
    gdir.mkdir(parents=True, exist_ok=True)
    pdir = EVAL / "packets_G"
    pdir.mkdir(exist_ok=True)
    groups, cur = [], []
    for q in sorted(qs, key=lambda i: hkey("bank-eval-g", i)):
        if cur and sum(len(by_q[x]) for x in cur) + len(by_q[q]) > 24:
            groups.append(cur)
            cur = []
        cur.append(q)
    groups.append(cur)
    jo.OUT = gdir
    cl = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=env_vars("OPENROUTER_APY_KEY")["OPENROUTER_APY_KEY"], max_retries=5, timeout=900)
    worst, stopped = 0.0, False
    for k, g in enumerate(groups):
        ps = sorted((p for q in g for p in by_q[q]), key=lambda p: hkey("bank-eval-gorder", p[0]))
        name = f"p{k + 1:02d}"
        pk = pdir / f"{name}.md"
        pk.write_text(HEADER.format(name=name, n=len(ps)) + "\n" + "\n".join(section(pid, d["text"][q], d["text"][c]) for pid, q, c in ps), encoding="utf-8")
        assert_blind(pk.read_text(encoding="utf-8"))
        if not check(gdir / f"{name}.tsv", packet_ids(pk)):
            continue
        if jo.spent() + max(worst, 0.12) > jo.SPEND_STOP:
            stopped = True
            print(f"stop before {name}: spent {jo.spent():.2f}, worst packet {worst:.2f}", flush=True)
            break
        before = jo.spent()
        _, errs = jo.run_packet(cl, pk)
        worst = max(worst, jo.spent() - before)
        print(name, "ok" if not errs else errs, f"spent {jo.spent():.2f}", flush=True)
        if errs and "spend stop" in errs:
            stopped = True
            break
    done_q = []
    for k, g in enumerate(groups):
        if not check(gdir / f"p{k + 1:02d}.tsv", packet_ids(pdir / f"p{k + 1:02d}.md")):
            done_q += g
    g_lines = {}
    for f in gdir.glob("p*.tsv"):
        g_lines.update(read_valid(f))
    rows = [{"qid": q, "cid": c, "final": float(g_lines[pid][1]), "isomorph": g_lines[pid][2] == "1", "copy": g_lines[pid][3] == "1"}
            for pid, q, c in pairs if pid in g_lines and q in done_q]
    res = {"PARTIAL": len(done_q) < len(qs), "judge": "openai/gpt-6.1-sol via OpenRouter, text only (no images), blind packets of ~24 pairs",
           "queries_fully_judged": len(done_q), "of": len(qs), "stopped_by_budget": stopped, "openrouter_spent_total": round(jo.spent(), 2),
           "spend_stop": jo.SPEND_STOP}
    if len(done_q) >= 3:
        gj = pl.DataFrame(rows)
        sub = {k: {q: v for q, v in lists[k].items() if q in done_q} for k in ("Z_txt", "R20")}
        r, _ = evaluate(gj, sub, done_q, star="R20")
        res["G_text_only"] = {"systems": {s: {k: round(v, 3) for k, v in x.items()} for s, x in r["systems"].items()},
                              "R20_minus_Z_txt": {k: round(v, 4) for k, v in r["delta"]["Z_txt"]["primary"].items()}}
        cj = judgment_frame(["rule"], [p for p in pairs if p[1] in done_q])
        rc, _ = evaluate(cj, sub, done_q, star="R20")
        res["Claude_same_queries"] = {"R20_minus_Z_txt": {k: round(v, 4) for k, v in rc["delta"]["Z_txt"]["primary"].items()}}
    (RES / "bank_eval_gpt_partial.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["queries", "rule", "low_run", "extra", "gpt"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    EVAL.mkdir(parents=True, exist_ok=True)
    {"queries": stage_queries, "rule": lambda: stage_rule(a.limit), "low_run": stage_low_run, "extra": stage_extra, "gpt": stage_gpt}[a.stage]()


if __name__ == "__main__":
    main()
