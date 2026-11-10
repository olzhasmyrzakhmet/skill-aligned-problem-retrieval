"""L2 training experiment (deviations 98 and 101). The rule is fixed in results/pilot/deviations.md ("Training rule L2").

python -m bank.train_l2 queries     eval5 test queries (reserved workbooks, prefix bank-eval5) -> data/bank/eval5/queries.json, before any output
python -m bank.train_l2 build       training / validation examples -> data/bank/l2/examples.json (+ purity-gate material)
python -m bank.train_l2 verify      fresh-namespace Haiku check; cached official documents have unverified target/reasoning links
python -m bank.train_l2 audit       blind Sonnet audit, 100 positives and 100 negatives; stops when purity is below the gates
python -m bank.train_l2 push|status|pull    Kaggle kernel spr-l2train (two variants, one per T4)
python -m bank.train_l2 retrieve|rerank|judge|report   test evaluation

All Anthropic spend of this experiment goes to data/bank/l2/usage.jsonl and is capped at CAP_USD (verification + audit + judging).
"""
import concurrent.futures as cf
import hashlib
import json
import re
import sys

import polars as pl

from bank import eval as ev
from bank import rerank
from bank import solution_context
from bank.build_teacher import excluded_ids
from bank.fetch import BANK
from bank.precision_fix import load_sets, teacher_ids
from bank.reserved import EVAL6, reserved_workbooks
from pilot import config as C
from pilot.gold_packets import pair_id

L2 = BANK / "l2"
EVAL5 = BANK / "eval5"
RES = C.RES_DIR
PREFIX5 = "bank-eval5"
N_QUERIES = 40
CAP_USD = 8.0
MIN_CHARS = ev.MIN_CHARS

ev.USAGE = L2 / "usage.jsonl"  # one ledger for the whole experiment: the cap below counts verification, audit and judging together
ev.CAP_USD = CAP_USD


def hk(tag: str, x: str) -> str:
    return hashlib.sha256(f"{tag}|{x}".encode()).hexdigest()


def eval6_ids() -> set[str]:
    p = EVAL6 / "queries.json"
    return set(json.loads(p.read_text(encoding="utf-8"))["queries"]) if p.exists() else set()


def old_query_ids() -> set[str]:
    """Every query id of the earlier sets (eval..eval4, teacher review) and eval6."""
    return excluded_ids() | teacher_ids() | {q for v in load_sets().values() for q in v} | eval6_ids()


def stage_queries() -> None:
    f = EVAL5 / "queries.json"
    if f.exists():
        sys.exit("queries.json exists: the list is fixed")
    d = ev.load_all()
    items = pl.read_parquet(BANK / "items.parquet")
    res = reserved_workbooks(items["workbookId"].to_list())
    wb = dict(items.select("id", "workbookId").iter_rows())
    rq = set(d["rr"]["qid"].unique().to_list())
    usable = {i for i in rq if len(d["text"].get(i) or "") >= MIN_CHARS and (BANK / "crops" / f"{i}.webp").exists() and wb.get(i) in res}
    old = old_query_ids()
    qs = ev.choose_queries(d["sem"], usable - old, N_QUERIES, PREFIX5)
    per = {s: sum(d["sem"][q] == s for q in qs) for s in ev.SEMESTERS}
    EVAL5.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({
        "rule": "deviation 98 + 101: bank/eval.choose_queries, prefix bank-eval5, even across the six semesters as far as the reserved workbooks allow, "
                "only items of bank/reserved.reserved_workbooks(), excluding every earlier query id; ocr >= 20 chars, crop present, present in rerank.parquet. "
                "Chosen before any L2 output exists.", "n_reserved_workbooks": len(res), "usable_per_semester": {s: sum(d["sem"][q] == s for q in usable - old) for s in ev.SEMESTERS},
        "per_semester": per, "n_excluded": len(old), "overlap_with_excluded": sorted(set(qs) & old), "queries": qs}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(len(qs), per)


# ----------------------------------------------------------------------------- examples (deviation 98, "Training rule L2")
N_EXAMPLES = 5000
N_VERIFY = 5000  # the first N_VERIFY of the balanced hash order are checked (cost, time)
N_VAL_WORKBOOKS = 6
N_VAL_QUERIES = 150
INSTRUCTION = "Instruct: Given a math problem, retrieve problems solved with the same method\nQuery: "  # = pilot.kjob.INSTRUCTION (Z_txt queries)


def excluded_items(items: pl.DataFrame) -> set[str]:
    """Ids that may never appear in training in any role: items of the reserved workbooks, every earlier query id and eval6 (deviation 101).
    Earlier query sets are excluded in every role, which is stricter than the rule (it names them only as queries)."""
    res = reserved_workbooks(items["workbookId"].to_list())
    return {i for i, w in items.select("id", "workbookId").iter_rows() if w in res} | old_query_ids()


def val_workbooks(items: pl.DataFrame) -> set[str]:
    res = reserved_workbooks(items["workbookId"].to_list())
    rest = sorted(set(items["workbookId"].to_list()) - res, key=lambda w: hk("bank-l2-val", w))
    return set(rest[:N_VAL_WORKBOOKS])


def role_rows(rows: list[dict], bad: set[str], ok_text: set[str]) -> dict[str, list[str]]:
    """Candidate ids of one query by role. positive: Haiku grade >= 2, not template (the template column already includes the T2 flag);
    hard: template or T2 flagged; soft: grade <= 1, not template. Ordered by grade descending, then by a fixed hash."""
    rows = [r for r in rows if r["cid"] not in bad and r["cid"] in ok_text]
    o = lambda r: (-r["grade"], hk("l2-order", r["cid"]))
    return {"pos": [r["cid"] for r in sorted(rows, key=o) if r["grade"] >= 2 and not r["template"]],
            "hard": [r["cid"] for r in sorted(rows, key=o) if r["template"]],
            "soft": [r["cid"] for r in sorted(rows, key=lambda r: hk("l2-order", r["cid"])) if r["grade"] <= 1 and not r["template"]]}


def make_example(q: str, roles: dict[str, list[str]]) -> dict | None:
    """anchor, positive, neg_a, neg_b. neg_a is a hard (template) negative when the query has one (margin applies, flag=1), else a soft one."""
    if not roles["pos"]:
        return None
    pos = roles["pos"][0]
    if roles["hard"]:
        a, flag = roles["hard"][0], 1
        rest = roles["soft"] + roles["hard"][1:]
    else:
        flag = 0
        if len(roles["soft"]) < 2:
            return None
        a, rest = roles["soft"][0], roles["soft"][1:]
    if not rest:
        return None
    return {"qid": q, "pos": pos, "neg_a": a, "neg_b": rest[0], "tmpl_a": flag}


def pick_balanced(cands: list[dict], sem: dict[str, str], n: int) -> list[dict]:
    """Up to n examples, round-robin over the six semesters in a fixed hash order."""
    by = {s: sorted([c for c in cands if sem[c["qid"]] == s], key=lambda c: hk("l2-sample", c["qid"])) for s in ev.SEMESTERS}
    out, k = [], 0
    while len(out) < n and any(k < len(v) for v in by.values()):
        out += [v[k] for v in by.values() if k < len(v)]
        k += 1
    return out[:n]


def stage_build() -> None:
    items = pl.read_parquet(BANK / "items.parquet")
    sem = dict(items.select("id", "majorUnit").iter_rows())
    wb = dict(items.select("id", "workbookId").iter_rows())
    ocr = dict(pl.read_parquet(BANK / "ocr_prob.parquet").select("id", "text").iter_rows())
    ok_text = {i for i, t in ocr.items() if len(t or "") >= MIN_CHARS}
    excl = excluded_items(items)
    vw = val_workbooks(items)
    in_val_wb = {i for i in sem if wb[i] in vw}
    rr = pl.read_parquet(BANK / "rerank_final.parquet").filter(~pl.col("qid").is_in(list(excl)))
    by_q = {q[0]: g.to_dicts() for q, g in rr.group_by("qid")}
    train_c, val_c = [], []
    for q, rows in by_q.items():
        if q not in ok_text:
            continue
        if wb[q] in vw:
            val_c.append(q)
            continue
        ex = make_example(q, role_rows(rows, excl | in_val_wb, ok_text))  # validation workbooks never serve as training positives or negatives
        if ex:
            train_c.append(ex)
    train = pick_balanced(train_c, sem, N_EXAMPLES)
    val = []
    for q in sorted(val_c, key=lambda q: hk("l2-val", q)):
        rows = [r for r in by_q[q] if r["cid"] not in excl and r["cid"] in ok_text]
        if len(rows) >= 10 and any(r["grade"] >= 2 and not r["template"] for r in rows):
            val.append({"qid": q, "cands": [{"cid": r["cid"], "z_rank": r["z_rank"], "grade": r["grade"], "template": r["template"]} for r in rows]})
        if len(val) >= N_VAL_QUERIES:
            break
    used = {x for e in train for x in (e["qid"], e["pos"], e["neg_a"], e["neg_b"])}
    res_wb = reserved_workbooks(items["workbookId"].to_list())
    assert not used & excl, "an excluded id reached the training set"
    assert not {wb[i] for i in used} & (res_wb | vw), "a reserved / validation workbook reached training"
    L2.mkdir(parents=True, exist_ok=True)
    out = {"n_train": len(train), "n_val_queries": len(val), "train_workbooks": len({wb[i] for i in used}), "val_workbooks": sorted(vw),
           "n_excluded_ids": len(excl), "eligible_queries": len(train_c),
           "per_semester": {s: sum(sem[e["qid"]] == s for e in train) for s in ev.SEMESTERS},
           "template_negative_share": sum(e["tmpl_a"] for e in train) / max(len(train), 1), "train": train, "val": val}
    (L2 / "examples.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print({k: v for k, v in out.items() if k not in ("train", "val", "val_workbooks")})


def load_examples() -> dict:
    return json.loads((L2 / "examples.json").read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- Haiku check with origin-verified official documents
VERIFY_SOURCE_VERSION = "official-solution-document-v1-unverified-link-no-db-answer"
VERIFY_NOTE = ("\n\nVerification source version: " + VERIFY_SOURCE_VERSION + ". "
               "Official solution-document pages are attached only when their local origin metadata and image hashes are verified. "
               "The association with the target question and the presence of worked reasoning remain unknown: a page may contain answers only, "
               "unrelated sections or other questions. Match the problem number and verify actual reasoning before using a page as evidence. "
               "Missing pages are explicitly source unknown. Database answers are not supplied in this request version. "
               "Reply with the lines required above only.")


def shown_order(ex: dict) -> list[str]:
    """Roles in the order the checker sees them: a fixed hash order per example, so the position carries no information about the role."""
    return sorted(("pos", "neg_a", "neg_b"), key=lambda r: hk("l2-shown|" + ex["qid"], r))


def verify_request(ex: dict, text: dict[str, str], items: dict[str, dict]) -> dict:
    cands = [ex[r] for r in shown_order(ex)]
    ids = [ex["qid"]] + cands
    prompt = rerank.build_prompt(text[ex["qid"]], [text[c] for c in cands])
    name = lambda k: "QUERY" if k == 0 else f"CANDIDATE {k}"
    extra = "\n".join(f"{name(k)}: number {items[i].get('number') or ''}" for k, i in enumerate(ids))
    content: list[dict] = [{"type": "text", "text": prompt + VERIFY_NOTE + "\n" + extra}]
    for k, i in enumerate(ids):
        it = items[i]
        metadata = {key: it.get(key) for key in solution_context.REFERENCE_FIELDS}
        bundle = solution_context.solution_bundle(metadata, BANK)
        if bundle["source"] is None:
            content.append({"type": "text", "text": f"{name(k)}: official solution-document source unknown ({bundle['status']}); no page attached."})
        else:
            content.append({"type": "text", "text": f"Official solution-document source for {name(k)}; target linkage and worked reasoning remain unknown:"})
            content.extend(solution_context.message_blocks(bundle))
    return {"model": rerank.MODEL, "max_tokens": 900, "thinking": {"type": "disabled"}, "output_config": {"effort": "low"},
            "messages": [{"role": "user", "content": content}]}


def run_chunks(reqs: dict[str, tuple[str, dict]], stage: str, chunk: int, workers: int = 6) -> dict[str, dict]:
    """Submit the requests in batches of `chunk` (payload limit) in parallel threads; returns {custom_id: reply}."""
    keys = list(reqs)
    parts = [{k: reqs[k] for k in keys[i:i + chunk]} for i in range(0, len(keys), chunk)]
    cl = ev.client()
    out: dict[str, dict] = {}
    with cf.ThreadPoolExecutor(workers) as ex:
        for r in ex.map(lambda a: ev.run_batch(cl, a[1], f"{stage}-{a[0]}"), enumerate(parts)):
            out |= r
    return out


def parse_verify(text: str) -> dict[int, tuple[int, int]] | None:
    """The three (grade, template) lines after the IDEA line, by position (the model sometimes mangles the candidate numbers)."""
    rows = []
    for ln in text.replace("<TAB>", "	").splitlines():
        m = re.match(r"\s*\d+\s+([0-3])\s+([01])\s*$", ln)
        if m:
            rows.append((int(m[1]), int(m[2])))
    return {k + 1: r for k, r in enumerate(rows)} if len(rows) == 3 else None


def passes(role: str, grade: int, template: int) -> bool:
    """positive: grade >= 2 and not template. negative (hard or soft): not a good positive, i.e. template or grade <= 1."""
    return (grade >= 2 and not template) if role == "pos" else (bool(template) or grade <= 1)


def stage_verify(limit: int | None = None) -> None:
    existing = [name for name in ("verify_raw.json", "verified.json", "verify_source.json") if (L2 / name).exists()]
    if existing:
        sys.exit("Existing historical verification artifacts or initialized source run: " + ", ".join(existing) +
                 ". Refusing source-version mixing or duplicate submission; preserve them and use a fresh experiment namespace/protocol.")
    ev.USAGE = L2 / "usage.jsonl"
    ex_all = load_examples()
    items = {r["id"]: r for r in pl.read_parquet(BANK / "items.parquet").iter_rows(named=True)}
    fig = dict(pl.read_parquet(BANK / "figures.parquet").filter(pl.col("has_figure")).select("id", "description").iter_rows())
    text = {i: rerank.problem_text(t, fig.get(i)) for i, t in pl.read_parquet(BANK / "ocr_prob.parquet").select("id", "text").iter_rows()}
    raw_p = L2 / "verify_raw.json"
    raw = {}
    todo = [e for e in ex_all["train"][:N_VERIFY] if e["qid"] not in raw][:limit]
    ev.EST_USD["ver"] = 0.0015
    ev.guard("ver", len(todo))
    reqs = {e["qid"]: ("ver", verify_request(e, text, items)) for e in todo}
    if not reqs:
        return
    payload_hash = hashlib.sha256()
    for part in json.JSONEncoder(sort_keys=True, ensure_ascii=False).iterencode(reqs):
        payload_hash.update(part.encode("utf-8"))
    provenance = {"source_version": VERIFY_SOURCE_VERSION, "solution_link_verified": None, "contains_worked_reasoning": None,
                  "source_policy": "Cached origin-verified official solution documents only; missing sources omitted; database answers omitted.",
                  "request_payload_sha256": payload_hash.hexdigest(), "n_requests": len(reqs),
                  "examples_sha256": hashlib.sha256((L2 / "examples.json").read_bytes()).hexdigest(),
                  "source_sha256": {name: hashlib.sha256((C.ROOT / name).read_bytes()).hexdigest()
                                    for name in ("bank/train_l2.py", "bank/solution_context.py")}}
    with (L2 / "verify_source.json").open("x", encoding="utf-8") as stream:
        json.dump(provenance, stream, ensure_ascii=False, indent=2)
    res = run_chunks(reqs, "verify", 400)
    for q, r in res.items():
        raw[q] = {"text": r["text"], "stop": r["stop"]}
    raw_p.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    summarise_verify(ex_all, raw)


def assemble(e: dict, g: dict[int, tuple[int, int]]) -> tuple[dict | None, dict]:
    """Keep an example when its positive passes the check and at least one negative passes. The negative the check confirms as a template
    goes first (margin flag 1); when only one negative passes it fills both negative slots (n_neg = 1)."""
    by_role = {r: g[k + 1] for k, r in enumerate(shown_order(e))}
    ok_neg = sorted((r for r in ("neg_a", "neg_b") if passes("neg", *by_role[r])), key=lambda r: -by_role[r][1])
    fails = {"pos": not passes("pos", *by_role["pos"]), "neg_a": "neg_a" not in ok_neg, "neg_b": "neg_b" not in ok_neg}
    if fails["pos"] or not ok_neg:
        return None, fails
    first, second = ok_neg[0], ok_neg[-1]
    return {"qid": e["qid"], "pos": e["pos"], "neg_a": e[first], "neg_b": e[second], "tmpl_a": int(by_role[first][1]), "n_neg": len(ok_neg),
            "origin": {"neg_a": first, "neg_a_was_flagged": bool(e["tmpl_a"] and first == "neg_a")}, "v": {r: list(by_role[r]) for r in by_role}}, fails


def summarise_verify(ex_all: dict, raw: dict) -> dict:
    keep, stats = [], {"no_reply": 0, "invalid": 0, "pos_fail": 0, "neg_a_fail": 0, "neg_b_fail": 0}
    for e in ex_all["train"][:N_VERIFY]:
        r = raw.get(e["qid"])
        if not r:
            stats["no_reply"] += 1
            continue
        g = parse_verify(r["text"]) if r["stop"] != "max_tokens" else None
        if g is None:
            stats["invalid"] += 1
            continue
        kept, fails = assemble(e, g)
        for name in ("pos", "neg_a", "neg_b"):
            stats[f"{name}_fail"] += fails[name]
        if kept:
            keep.append(kept)
    stats |= {"kept": len(keep), "n": min(N_VERIFY, len(ex_all["train"])), "kept_with_two_negatives": sum(k["n_neg"] == 2 for k in keep),
              "kept_with_confirmed_template_negative": sum(k["tmpl_a"] for k in keep)}
    (L2 / "verified.json").write_text(json.dumps({"stats": stats, "train": keep}, ensure_ascii=False), encoding="utf-8")
    print(stats, "spent", round(ev.spent_usd(), 3))
    return stats


# ----------------------------------------------------------------------------- blind Sonnet audit (purity gates of the rule)
N_AUDIT = 100
GATE_POS, GATE_NEG = 0.80, 0.70


def audit_sample(verified: list[dict], text: dict[str, str]) -> tuple[list[tuple[str, str, str, str]], list[tuple[str, str, str, str]]]:
    """(positives, negatives) as (pair_id, qid, cid, kind); pairs without a crop on either side are skipped. Random but fixed (hash order)."""
    has = lambda i: (BANK / "crops" / f"{i}.webp").exists()
    pos = [(pair_id(e["qid"], e["pos"]), e["qid"], e["pos"], "pos") for e in verified if has(e["qid"]) and has(e["pos"])]
    neg = {pair_id(e["qid"], e[k]): (pair_id(e["qid"], e[k]), e["qid"], e[k], "hard" if (k == "neg_a" and e["tmpl_a"]) else "soft") for e in verified
           for k in ("neg_a", "neg_b") if has(e["qid"]) and has(e[k])}
    key = lambda x: hk("l2-audit", x[0])
    return sorted(pos, key=key)[:N_AUDIT], sorted(neg.values(), key=key)[:N_AUDIT]


def stage_audit() -> None:
    v = json.loads((L2 / "verified.json").read_text(encoding="utf-8"))["train"]
    text = dict(pl.read_parquet(BANK / "ocr_prob.parquet").select("id", "text").iter_rows())
    pos, neg = audit_sample(v, text)
    pairs = pos + neg
    d = L2 / "audit"
    d.mkdir(exist_ok=True)
    tsv = d / "A.tsv"
    for rnd in range(3):
        have = ev.read_valid(tsv)
        todo = [p for p in pairs if p[0] not in have]
        if not todo:
            break
        ev.guard("A", len(todo))
        reqs = {f"A__{pid}": ("A", ev.judge_request("A", pid, q, c, text, retry=rnd > 0)[1]) for pid, q, c, _ in todo}
        res = ev.run_batch(ev.client(), reqs, f"audit-r{rnd + 1}")
        with tsv.open("a", encoding="utf-8") as f:
            for cid, r in res.items():
                line = ev.check_line(r["text"], cid.split("__")[1]) if r["stop"] != "max_tokens" else None
                if line:
                    f.write(line + "\n")
    have = ev.read_valid(tsv)
    rows = []
    for pid, q, c, kind in pairs:
        if pid in have:
            g = have[pid]
            flag = g[2] == "1" or g[3] == "1"
            rows.append({"kind": kind, "grade": int(g[1]), "flag": flag, "pure": (int(g[1]) >= 2 and not flag) if kind == "pos" else (int(g[1]) <= 1 or flag)})
    share = lambda ks: (sum(r["pure"] for r in rows if r["kind"] in ks), sum(r["kind"] in ks for r in rows))
    (a, na), (b, nb) = share({"pos"}), share({"hard", "soft"})
    out = {"positive_purity": a / na if na else None, "n_positive": na, "negative_purity": b / nb if nb else None, "n_negative": nb,
           "hard_negative_purity": share({"hard"}), "soft_negative_purity": share({"soft"}), "gates": {"positive": GATE_POS, "negative": GATE_NEG},
           "judge": "A (Sonnet), blind, crops, one pair per request; positive pure = grade >= 2 and no isomorph/copy flag; negative pure = grade <= 1 or flagged",
           "spent_usd": round(ev.spent_usd(), 3)}
    out["pass"] = bool(na and nb and out["positive_purity"] >= GATE_POS and out["negative_purity"] >= GATE_NEG)
    (L2 / "audit.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out))
    if not out["pass"]:
        sys.exit("PURITY GATE FAILED: training stops here (rule: positive purity < 0.80 or negative purity < 0.70)")


# ----------------------------------------------------------------------------- Kaggle: two variants, one per T4
JOB = "l2train"
BATCH = 6               # examples per step: 24 sequences, the size that fitted a T4 for L_txt (peak 11.95 GB with gradient checkpointing)
STEPS = 150
TRAIN_BUDGET_S = 1000   # per-variant stop guard: ~1.2 T4-h in all (2 T4 x ~35 min wall incl. export)
SCALE = 20.0
VARIANTS = [{"name": "A", "margin": 0.05, "mweight": 10.0, "lr": 1e-4}, {"name": "B", "margin": 0.15, "mweight": 10.0, "lr": 1e-4}]
KDATA = C.ROOT / "data" / "kaggle"


def gain_of(grade: int, template: int) -> float:
    """Validation gain: the Haiku grade, 0 for a template (primary view of the project)."""
    return 0.0 if template else float(grade)


def build_job() -> dict:
    ex = json.loads((L2 / "verified.json").read_text(encoding="utf-8"))["train"]
    val = load_examples()["val"]
    items = pl.read_parquet(BANK / "items.parquet")
    text = dict(pl.read_parquet(BANK / "ocr_prob.parquet").select("id", "text").iter_rows())
    t = lambda i: text.get(i) or ""
    tq = json.loads((EVAL5 / "queries.json").read_text(encoding="utf-8"))["queries"]
    q_ids = tq + [v["qid"] for v in val]
    train = [{"anchor": INSTRUCTION + t(e["qid"]), "positive": t(e["pos"]), "neg_a": t(e["neg_a"]), "neg_b": t(e["neg_b"]), "flag": e["tmpl_a"]} for e in ex]
    vj = [{"q": t(v["qid"]), "cands": [{"text": t(c["cid"]), "gain": gain_of(c["grade"], c["template"]), "z_rank": c["z_rank"]} for c in v["cands"]]} for v in val]
    return {"mode": "l2", "train": train, "val": vj, "ids": items["id"].to_list(), "texts": [t(i) for i in items["id"].to_list()], "q_ids": q_ids,
            "q_texts": [t(i) for i in q_ids], "instruction": INSTRUCTION, "variants": VARIANTS, "batch_size": BATCH, "steps": STEPS,
            "train_budget_s": TRAIN_BUDGET_S, "scale": SCALE}


def stage_push() -> None:
    import shutil
    import time
    from pilot import kjob as K
    audit = json.loads((L2 / "audit.json").read_text(encoding="utf-8"))
    if not audit["pass"]:
        sys.exit("purity gates failed: no training")
    indir = KDATA / f"{JOB}_in"
    shutil.rmtree(indir, ignore_errors=True)
    indir.mkdir(parents=True)
    job = build_job()
    (indir / "job.json").write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    for f in (C.ROOT / "pilot" / "kernels" / "common_k.py", C.ROOT / "bank" / "kernels" / "l2train.py"):
        shutil.copy2(f, indir / f.name)
    ds = f"{K.USER}/spr-{JOB}-in"
    (indir / "dataset-metadata.json").write_text(json.dumps({"title": f"spr {JOB} in", "id": ds, "licenses": [{"name": "other"}], "isPrivate": True}), encoding="utf-8")
    exists = K.kaggle("datasets", "status", ds)
    if "ready" in (exists.stdout + exists.stderr).lower():
        r = K.kaggle("datasets", "version", "-p", str(indir), "-m", JOB, "--dir-mode", "zip")
    else:
        r = K.kaggle("datasets", "create", "-p", str(indir), "--dir-mode", "zip")
    print(r.stdout[-400:], r.stderr[-400:])
    if r.returncode:
        raise SystemExit(f"dataset upload failed ({r.returncode})")
    time.sleep(10)
    K._wait_dataset(ds)
    kd = K.KDIR / JOB
    kd.mkdir(parents=True, exist_ok=True)
    (kd / "kernel.py").write_text(K.KERNEL_SRC.format(job=JOB), encoding="utf-8")
    (kd / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{K.USER}/spr-{JOB}", "title": f"spr-{JOB}", "code_file": "kernel.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [ds]}, indent=1), encoding="utf-8")
    r = K.kaggle("kernels", "push", "-p", str(kd), "--accelerator", "NvidiaTeslaT4")
    print(r.stdout[-400:], r.stderr[-400:])
    if r.returncode:
        raise SystemExit(f"kernel push failed ({r.returncode})")
    print(f"pushed spr-{JOB}: {len(job['train'])} examples, {len(job['val'])} validation queries, {len(job['ids'])} items to embed", time.strftime("%H:%M:%S"))


def stage_status() -> None:
    from pilot import kjob as K
    K.status(JOB)


def stage_pull() -> None:
    import shutil
    import time
    from pilot import kjob as K
    out = KDATA / f"{JOB}_out"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    r = K.kaggle("kernels", "output", f"{K.USER}/spr-{JOB}", "-p", str(out))
    print(r.stdout[-300:], r.stderr[-300:])
    run = next(out.rglob("run.json"), None)
    if run is None:
        raise SystemExit("no run.json in output (kernel not finished or failed)")
    rj = json.loads(run.read_text(encoding="utf-8"))
    n_gpu = max(1, rj.get("n_gpu", 1))
    with K.LEDGER.open("a", encoding="utf-8") as f:  # T4 hours = wall time x GPUs that ran
        f.write(json.dumps({"host": "kaggle-T4", "job": JOB, "wall_h": round(rj["wall_total_s"] * n_gpu / 3600, 3), "ts": time.strftime("%Y-%m-%d %H:%M"),
                            "note": f"{n_gpu} T4 in parallel, wall {rj['wall_total_s']} s"}) + "\n")
    dst = L2 / "out"
    for v in VARIANTS:
        src = run.parent / v["name"]
        if src.exists():
            shutil.copytree(src, dst / v["name"], dirs_exist_ok=True)
    print("pulled; wall_s", rj["wall_total_s"], "n_gpu", n_gpu, json.dumps(rj.get("info"), ensure_ascii=False)[:1500])


# ----------------------------------------------------------------------------- test evaluation (rule of deviation 98)
ev.EVAL = EVAL5            # judgments of the test go to data/bank/eval5/judg/<pool>
ev.EST_USD.update({"A": 0.0023, "B": 0.0055, "r20": 0.0015})  # measured on the bank-eval4 test (data/bank/eval4/usage.jsonl), not the old guesses
TOP = 20
HOLDS_DELTA = 0.05
DISPLAY_FLOOR = -0.03


def load_queries5() -> list[str]:
    return json.loads((EVAL5 / "queries.json").read_text(encoding="utf-8"))["queries"]


def choose_variant() -> tuple[str, dict]:
    """The variant with the larger validation nDCG@5 gain over the Z_txt order (validation workbooks only)."""
    res = {v["name"]: json.loads((L2 / "out" / v["name"] / "result.json").read_text(encoding="utf-8")) for v in VARIANTS
           if (L2 / "out" / v["name"] / "result.json").exists()}
    ok = {k: r for k, r in res.items() if r["status"] == "ok"}
    if not ok:
        sys.exit("no variant finished")
    best = max(ok, key=lambda k: ok[k]["val"]["delta"])
    return best, {k: {"val": {x: y for x, y in r["val"].items() if x != "per_query_delta"}, "steps_done": r["steps_done"], "s_per_step": r["s_per_step"]}
                  for k, r in ok.items()}


def top_neighbours(qids: list[str], Q, D, ids: list[str], qpos: dict[str, int], items: pl.DataFrame, text: dict[str, str]) -> dict[str, list[tuple[str, int, float]]]:
    """Top-20 eligible usable neighbours of each query from score = Q[q] . D[c], eligibility exactly as bank/neighbours.py (other workbook cluster, other
    duplicate group, 5-gram Jaccard < 0.90, not the query itself); candidates need OCR text of >= MIN_CHARS (as bank/rerank.load_inputs)."""
    import numpy as np
    from bank.neighbours import eligible_block, ngram_matrix
    df = pl.DataFrame({"id": ids}).join(items.select("id", "sib_cluster", "dup_group"), on="id", how="left")
    texts = [text.get(i) or "" for i in ids]
    X = ngram_matrix(texts)
    n_gram = np.asarray(X.sum(1)).ravel()
    sib, dup = df["sib_cluster"].to_numpy(), df["dup_group"].to_numpy()
    usable = np.array([len(t) >= MIN_CHARS for t in texts])
    pos = {i: k for k, i in enumerate(ids)}
    out = {}
    for q in qids:
        k = pos[q]
        s = (D @ Q[qpos[q]]).astype("float64")
        s[~eligible_block(slice(k, k + 1), X, n_gram, sib, dup)[0] | ~usable] = -np.inf
        top = np.argsort(-s, kind="stable")[:TOP]
        out[q] = [(ids[c], r + 1, float(s[c])) for r, c in enumerate(top) if np.isfinite(s[c])]
    return out


def stage_retrieve() -> None:
    import numpy as np
    qs = load_queries5()
    items = pl.read_parquet(BANK / "items.parquet")
    text = dict(pl.read_parquet(BANK / "ocr_prob.parquet").select("id", "text").iter_rows())
    # control: the same function on the Z_txt embeddings must give the stored Z_txt lists (rerank.parquet), else the id mapping or filters are wrong
    zi = (BANK / "emb" / "ids.txt").read_text(encoding="utf-8").split("\n")
    Zd, Zq = np.load(BANK / "emb" / "Z_txt.npy"), np.load(BANK / "emb" / "Z_txt.q.npy")
    zq = top_neighbours(qs, Zq, Zd, zi, {i: k for k, i in enumerate(zi)}, items, text)
    rr = pl.read_parquet(BANK / "rerank.parquet").filter(pl.col("qid").is_in(qs))
    stored = {k[0]: g.sort("z_rank")["cid"].to_list() for k, g in rr.group_by("qid")}
    same = [len({c for c, _, _ in zq[q]} & set(stored[q])) / max(len(stored[q]), 1) for q in qs]
    name, variants = choose_variant()
    out = L2 / "out" / name
    ids = (out / "ids.txt").read_text(encoding="utf-8").split("\n")
    qids = (out / "q_ids.txt").read_text(encoding="utf-8").split("\n")
    nb = top_neighbours(qs, np.load(out / "L2.q.npy"), np.load(out / "L2.npy"), ids, {i: k for k, i in enumerate(qids)}, items, text)
    EVAL5.mkdir(exist_ok=True)
    (EVAL5 / "nbrs_L2.json").write_text(json.dumps({"variant": name, "variants": variants, "control_overlap_Z_txt": float(np.mean(same)), "nbrs": nb}), encoding="utf-8")
    zl = {q: stored[q][:5] for q in qs}
    l2 = {q: [c for c, _, _ in nb[q]][:5] for q in qs}
    (EVAL5 / "rankings_raw.json").write_text(json.dumps({"Z_txt": zl, "L2": l2}), encoding="utf-8")
    print("variant", name, "control overlap with stored Z_txt top-20", round(float(np.mean(same)), 4), "overlap top-5 L2 vs Z_txt", round(ev.overlap5(l2, zl), 3))


def similar_section(rows: list[dict]) -> list[dict]:
    return [r for r in rerank.order_candidates(rows) if r["grade"] >= 2 and not r["template"]]


def d1_display(q: str, rows: list[dict], t2: dict[str, int]) -> list[str]:
    """Haiku + D1 displayed list (first 5): similar section minus grade-3 candidates the T2 check flags (bank.precision_fix.apply_pipeline, D1 only)."""
    sim = similar_section(rows)
    flagged = {r["cid"] for r in sim if r["grade"] == 3 and t2.get(r["cid"])}
    return [r["cid"] for r in sim if r["cid"] not in flagged][:5]


def stage_rerank() -> None:
    """Haiku rerank (the frozen prompt, effort medium) of the L2 top-20, then T2 on the similar section of the L2 lists and, for a like-for-like
    comparison, of the stored Z_txt lists (a fresh T2 run for both). The shipped production list (rerank_final.parquet) is kept as a third reading."""
    from bank import precision_fix as pf
    from bank.answer import build_index, display
    nb = json.loads((EVAL5 / "nbrs_L2.json").read_text(encoding="utf-8"))["nbrs"]
    qs = load_queries5()
    text, _ = rerank.load_inputs(None)
    nbrs = {q: [(c, r) for c, r, _ in nb[q]] for q in qs}
    raw_p = EVAL5 / "l2_rerank_raw.json"
    raw = json.loads(raw_p.read_text(encoding="utf-8")) if raw_p.exists() else {}
    for rnd in range(3):
        todo = [q for q in qs if q not in raw]
        if not todo:
            break
        ev.guard("r20", len(todo))
        res = run_chunks({q: ("r20", rerank.request(q, rerank.prompt_for(q, text, nbrs))["params"]) for q in todo}, f"l2rerank{rnd}", 100, 2)
        for q, r in res.items():
            if r["stop"] != "max_tokens" and rerank.parse_response(r["text"], len(nbrs[q])):
                raw[q] = r["text"]
        raw_p.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    missing = [q for q in qs if q not in raw]
    if missing:
        sys.exit(f"rerank replies still invalid for {len(missing)} queries")
    l2_rows = {}
    for q in qs:
        _, got = rerank.parse_response(raw[q], len(nbrs[q]))
        l2_rows[q] = [{"cid": c, "z_rank": r, "grade": got[i + 1][0], "template": got[i + 1][1]} for i, (c, r) in enumerate(nbrs[q])]
    rr = pl.read_parquet(BANK / "rerank.parquet").filter(pl.col("qid").is_in(qs))
    z_rows = pf.query_rows(rr, qs)
    allrows = {"L2": l2_rows, "Z": z_rows}
    cache_p = EVAL5 / "t2_cache.json"
    cache = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.exists() else {}
    items = {}
    for tag, rows in allrows.items():
        for q in qs:
            miss = [c for c in [r["cid"] for r in similar_section(rows[q])][:pf.BLOCK * pf.MAX_BLOCKS] if f"{tag}|{q}|{c}" not in cache]
            for b in range(0, len(miss), pf.BLOCK):
                items[f"{tag}|{q}|{b}"] = (q, miss[b:b + pf.BLOCK])
    if items:
        for key, r in pf.t2_calls(items, text, "l2_t2").items():
            tag = key.split("|")[0]
            for c, f in zip(r["cids"], r["flags"] or [0] * len(r["cids"])):  # an invalid reply after 3 tries counts as not flagged (as precision_fix.ensure_t2)
                cache[f"{tag}|{key.split('|')[1]}|{c}"] = f
        cache_p.write_text(json.dumps(cache), encoding="utf-8")
    t2_of = lambda tag, q: {c: f for k, f in cache.items() if k.startswith(f"{tag}|{q}|") for c in [k.split("|")[2]]}
    idx = build_index(pl.read_parquet(BANK / "rerank_final.parquet").filter(pl.col("qid").is_in(qs)))
    raw5 = json.loads((EVAL5 / "rankings_raw.json").read_text(encoding="utf-8"))
    lists = {"Z_txt": raw5["Z_txt"], "L2": raw5["L2"],
             "Z_D1": {q: d1_display(q, z_rows[q], t2_of("Z", q)) for q in qs}, "L2_D1": {q: d1_display(q, l2_rows[q], t2_of("L2", q)) for q in qs},
             "Z_prod": {q: [c["cid"] for c in display(idx[q], True)["similar"][:5]] for q in qs}}
    (EVAL5 / "rankings.json").write_text(json.dumps(lists), encoding="utf-8")
    (EVAL5 / "rows.json").write_text(json.dumps(allrows), encoding="utf-8")
    print({k: sum(map(len, v.values())) for k, v in lists.items()}, "spent", round(ev.spent_usd(), 3))


def judged_pairs_anywhere() -> set[str]:
    j = EVAL5 / "judg"
    return {p for d in j.glob("*") for p in set(ev.read_valid(d / "A.tsv")) & set(ev.read_valid(d / "B.tsv"))} if j.exists() else set()


def judge_pool(pool: str, pairs: list[tuple[str, str, str]]) -> None:
    text = dict(pl.read_parquet(BANK / "ocr_prob.parquet").select("id", "text").iter_rows())
    mine = set(ev.read_valid(EVAL5 / "judg" / pool / "A.tsv")) if (EVAL5 / "judg" / pool / "A.tsv").exists() else set()
    done = judged_pairs_anywhere()
    todo = [p for p in pairs if p[0] not in done or p[0] in mine]   # pairs of this pool judged earlier in this pool are kept in the list (resume)
    print(f"pool {pool}: {len(todo)} pairs to judge ({len(pairs)} wanted), spent {ev.spent_usd():.2f}", flush=True)
    ev.judge_pairs(ev.client(), todo, pool, text)


def stage_judge_rule() -> None:
    lists = json.loads((EVAL5 / "rankings.json").read_text(encoding="utf-8"))
    judge_pool("rule", ev.pairs_of({k: lists[k] for k in ("Z_txt", "L2")}))


def stage_judge_disp() -> None:
    lists = json.loads((EVAL5 / "rankings.json").read_text(encoding="utf-8"))
    judge_pool("disp", ev.pairs_of({k: lists[k] for k in ("Z_D1", "L2_D1", "Z_prod")}))


def recall_pairs() -> list[tuple[str, str, str]]:
    """Candidates in the top-20 of either system that Haiku graded >= 2 and not template, closest to the top first (fixed hash tie-break)."""
    rows = json.loads((EVAL5 / "rows.json").read_text(encoding="utf-8"))
    best: dict[tuple[str, str], int] = {}
    for tag in ("L2", "Z"):
        for q, rs in rows[tag].items():
            for r in rs:
                if r["grade"] >= 2 and not r["template"]:
                    best[(q, r["cid"])] = min(best.get((q, r["cid"]), 99), r["z_rank"])
    return [(pair_id(q, c), q, c) for q, c in sorted(best, key=lambda k: (best[k], ev.hkey("l2-recall", k[0] + k[1])))]


def stage_judge_recall(n: int = 150) -> None:
    done = judged_pairs_anywhere()
    judge_pool("recall", [p for p in recall_pairs() if p[0] not in done][:n])


def per_query_share(lists: dict[str, list[str]], j: pl.DataFrame, qs: list[str], flagged_only: bool) -> list[float]:
    """Per query share of the top-5 that is flagged isomorph/copy (flagged_only) ."""
    fl = {(q, c) for q, c, i, cp in j.select("qid", "cid", "isomorph", "copy").iter_rows() if i or cp}
    return [sum((q, c) in fl for c in lists.get(q, [])[:5]) / 5 for q in qs]


def stage_report() -> None:
    import numpy as np
    from bank import precision_fix as pf
    from pilot.metrics import paired_bootstrap
    qs = load_queries5()
    lists = json.loads((EVAL5 / "rankings.json").read_text(encoding="utf-8"))
    rows = json.loads((EVAL5 / "rows.json").read_text(encoding="utf-8"))
    pools = [d.name for d in (EVAL5 / "judg").glob("*")]
    pairs = ev.pairs_of(lists)
    extra = [p for p in recall_pairs()]
    j = ev.judgment_frame(pools, pairs + extra)
    sem = dict(pl.read_parquet(BANK / "items.parquet").select("id", "majorUnit").iter_rows())
    out: dict = {"rule": "deviations 98 + 101, Training rule L2", "n_queries": len(qs), "judged_pairs": j.height, "pools": pools}
    prim = ev.summarise(j, {k: lists[k] for k in ("Z_txt", "L2")}, qs, star="L2", base="Z_txt")
    out["primary"] = prim | {"holds": bool(prim["delta"]["delta"] >= HOLDS_DELTA and prim["delta"]["ci_lo"] > 0)}
    disp = ev.summarise(j, {k: lists[k] for k in ("Z_D1", "L2_D1", "Z_prod")}, qs, star="L2_D1", base="Z_D1")
    good = {(q, c): f >= 2 and not (i or cp) for q, c, f, i, cp in j.select("qid", "cid", "final", "isomorph", "copy").iter_rows()}
    try:
        gs = pf.paired_diff_ci({q: lists["L2_D1"][q] for q in qs}, {q: lists["Z_D1"][q] for q in qs}, good, qs)
    except KeyError as e:
        gs = {"error": f"unjudged displayed result {e}"}
    out["displayed_Haiku_D1"] = disp | {"good_share_diff_L2_minus_Z": gs,
                                         "good_share": {k: pf.good_share(lists[k], good, qs) for k in ("Z_D1", "L2_D1", "Z_prod") if all((q, c) in good for q in qs for c in lists[k][q])}}
    d = disp["delta"]
    out["displayed_ok"] = bool(d["delta"] >= 0 and d["ci_lo"] >= DISPLAY_FLOOR)
    # secondary: top-20 recall of judged analogs, isomorph share in the top-5
    analogs = {q: {c for (qq, c), g in good.items() if qq == q and g} for q in qs}
    top20 = {"Z_txt": {q: [r["cid"] for r in sorted(rows["Z"][q], key=lambda r: r["z_rank"])] for q in qs},
             "L2": {q: [r["cid"] for r in sorted(rows["L2"][q], key=lambda r: r["z_rank"])] for q in qs}}
    rec = {s: [len(analogs[q] & set(top20[s][q])) / len(analogs[q]) if analogs[q] else None for q in qs] for s in top20}
    ok = [k for k in range(len(qs)) if rec["L2"][k] is not None]
    out["recall_top20_judged_analogs"] = {"note": "only judged candidates can count as analogs (top-5 lists, displayed lists and a capped set of Haiku-graded >= 2 candidates); pool-biased",
                                          "n_queries": len(ok), **{s: float(np.mean([rec[s][k] for k in ok])) for s in rec},
                                          "diff": paired_bootstrap([rec["L2"][k] for k in ok], [rec["Z_txt"][k] for k in ok])}
    iso = {s: per_query_share(lists[s], j, qs, True) for s in ("Z_txt", "L2")}
    out["isomorph_or_copy_share_top5"] = {s: float(np.mean(v)) for s, v in iso.items()} | {"diff_L2_minus_Z": paired_bootstrap(iso["L2"], iso["Z_txt"])}
    geo = [q for q in qs if sem[q] in ev.GEOMETRY]
    out["primary_by_group"] = {"geometry_heavy": ev.summarise(j, {k: lists[k] for k in ("Z_txt", "L2")}, geo, "L2", "Z_txt")["delta"],
                               "others": ev.summarise(j, {k: lists[k] for k in ("Z_txt", "L2")}, [q for q in qs if q not in geo], "L2", "Z_txt")["delta"]}
    out["outcome"] = ("PRODUCTION MOVES TO L2" if out["primary"]["holds"] and out["displayed_ok"] else
                      "PRODUCTION STAYS (primary rule " + ("holds" if out["primary"]["holds"] else "does not hold") + "; displayed-list condition " + ("met" if out["displayed_ok"] else "not met") + ")")
    out["displayed_condition_reading"] = "primary nDCG@5 of the displayed Haiku+D1 top-5 (fixed before outputs); good-share reading reported beside it"
    nb = json.loads((EVAL5 / "nbrs_L2.json").read_text(encoding="utf-8"))
    out["variant_chosen"] = nb["variant"]
    out["variants"] = nb["variants"]
    out["control_overlap_Z_txt"] = nb["control_overlap_Z_txt"]
    out["audit"] = json.loads((L2 / "audit.json").read_text(encoding="utf-8"))
    out["verification"] = json.loads((L2 / "verified.json").read_text(encoding="utf-8"))["stats"]
    out["spent_usd"] = round(ev.spent_usd(), 3)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "l2_result.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("primary", "displayed_ok", "recall_top20_judged_analogs", "isomorph_or_copy_share_top5", "outcome", "spent_usd")}, ensure_ascii=False)[:3500])


STAGES = {"queries": stage_queries, "build": stage_build, "verify": stage_verify, "audit": stage_audit, "push": stage_push, "status": stage_status, "pull": stage_pull, "retrieve": stage_retrieve, "rerank": stage_rerank,
          "judge_rule": stage_judge_rule, "judge_disp": stage_judge_disp, "judge_recall": stage_judge_recall, "report": stage_report}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in STAGES:
        sys.exit(__doc__)
    STAGES[sys.argv[1]](*[int(x) for x in sys.argv[2:]])


if __name__ == "__main__":
    main()
