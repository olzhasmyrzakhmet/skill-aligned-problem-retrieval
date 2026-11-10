"""Idea A candidate pool and full-bank rerank. Norm: SOLUTION_BRAIN.md 6.2, 6.5, 6.11.

python -m bank.idea_a_bank pool            data/bank/idea_a/pool.parquet (top 20 under the Idea A filters) and pool_deep.parquet for diagnosis
python -m bank.idea_a_bank dups            data/bank/idea_a/dup_edges.parquet: duplicate pairs over the whole bank
python -m bank.idea_a_bank testset         fixes eval17_a_test and eval18_a_diag once (refuses to overwrite)
python -m bank.idea_a_bank probe N         runs N queries directly and projects the cost of the full batch run
python -m bank.idea_a_bank run --yes [--limit N]   batch run, resumable; evaluation queries first, then hash order; stops at CAP_USD
python -m bank.idea_a_bank parquet         data/bank/idea_a/rerank_a.parquet from valid raw replies
"""
import json
import re
import sys
import time

import numpy as np
import polars as pl

from bank import idea_a as I
from bank import neighbours as N
from bank import rerank
from bank.fetch import BANK

OUT = I.OUT
POOL = OUT / "pool.parquet"
DEEP = OUT / "pool_deep.parquet"
RAW = OUT / "rerank_a_raw.jsonl"
STATE = OUT / "rerank_a_state.json"
RES = OUT / "rerank_a.parquet"
TOP = 20
DEEP_K = 100
CAP_USD = 22.0
MAX_TOKENS = 12000
BATCH_PRICE = rerank.BATCH_PRICE
NUM = re.compile(r"\d+(?:\.\d+)?")
SAME_NUMBERS_J = 0.5  # on text without markup
DUPS = OUT / "dup_edges.parquet"
MARKUP = re.compile(r"\\[a-zA-Z]+|[\\{}$()\[\]_^]")
BANK_SUFFIX = "\n\nFor a candidate with verdict no, write only - as the reason, to keep the reply short. Keep each reason under 12 words."


def load_z() -> tuple[np.ndarray, np.ndarray]:
    """Z_txt, with the items whose text the repair changed replaced by their new embeddings."""
    emb = BANK / "emb"
    D, Q = np.load(emb / "Z_txt.npy").copy(), np.load(emb / "Z_txt.q.npy").copy()
    ids = (emb / "ids.txt").read_text(encoding="utf-8").split("\n")
    fix = emb / "repair"
    new = (fix / "ids.txt").read_text(encoding="utf-8").split("\n")
    pos = {i: k for k, i in enumerate(ids)}
    changed = set(pl.read_parquet(I.TEXT_A).filter("changed")["id"].to_list())
    if set(new) != changed:
        sys.exit(f"embedding refresh does not match the repaired text: {len(set(new) ^ changed)} ids differ")
    at = [pos[i] for i in new]
    D[at], Q[at] = np.load(fix / "Z_txt.npy"), np.load(fix / "Z_txt.q.npy")
    return D, Q


def held_query_ids() -> set[str]:
    out: set[str] = set()
    for d in ("eval14_a_tune", "eval15_a_check", "eval16_a_reserve", "eval17_a_test", "eval18_a_diag"):
        out |= set(json.loads((BANK / d / "queries.json").read_text(encoding="utf-8")))
    return out


def plain(t: str) -> str:
    """Text without LaTeX markup: two OCR runs of one problem differ mostly in markup (check pair C040 overlapped only 0.35 raw)."""
    return MARKUP.sub("", t or "")


def same_problem(j: float, a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    """One rule for a true duplicate. Other numbers mean a numeric variant, which Idea A accepts."""
    return a == b and (j >= N.NEAR_COPY_J or (len(a) >= 3 and j >= SAME_NUMBERS_J))


def dups() -> None:
    """All duplicate pairs of the bank by same_problem, for family closure in training and in display lists."""
    ta = pl.read_parquet(I.TEXT_A).select("id", "text")
    ids, texts = ta["id"].to_list(), [plain(t) for t in ta["text"].to_list()]
    nums = [numbers(t) for t in ta["text"].to_list()]
    X = N.ngram_matrix(texts)
    n_gram = np.asarray(X.sum(1)).ravel()
    rows = []
    for a in range(0, len(ids), 256):
        inter = (X[a:a + 256] @ X.T).toarray()
        union = n_gram[a:a + 256, None] + n_gram[None, :] - inter
        with np.errstate(invalid="ignore", divide="ignore"):
            jac = np.where(union > 0, inter / union, 0.0)
        for r, c in zip(*np.where(jac >= SAME_NUMBERS_J)):
            k = a + int(r)
            if k < int(c) and same_problem(float(jac[r, c]), nums[k], nums[c]):
                rows.append({"a": ids[k], "b": ids[int(c)], "j": float(jac[r, c])})
    d = pl.DataFrame(rows, schema={"a": pl.String, "b": pl.String, "j": pl.Float32})
    d.write_parquet(DUPS)
    print("duplicate pairs", d.height, "items", len(set(d["a"].to_list()) | set(d["b"].to_list())))


def text_families(fam: dict[str, str]) -> dict[str, str]:
    """fam, closed over the edges from dups(). Union-find with path halving."""
    parent = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pl.read_parquet(DUPS).select("a", "b").iter_rows():
        parent[find(fam.get(a, a))] = find(fam.get(b, b))
    return {i: find(f) for i, f in fam.items()}


def numbers(t: str) -> tuple[str, ...]:
    return tuple(NUM.findall(t or ""))


def eligible(q_sem: str, c_sems: np.ndarray, same_wb: np.ndarray, same_dup: np.ndarray) -> np.ndarray:
    """Hard filters of 6.2 steps 2, 2a, 4. Semester codes sort in curriculum order."""
    return (c_sems <= q_sem) & ~same_wb & ~same_dup


def build_pool(D=None, Q=None, only=None, pool_path=POOL, deep_path=DEEP) -> None:
    """Pool under the Idea A filters. Defaults: repaired Z_txt, all queries. The trained model passes its own embeddings and the test queries."""
    OUT.mkdir(parents=True, exist_ok=True)
    emb = BANK / "emb"
    ids = (emb / "ids.txt").read_text(encoding="utf-8").split("\n")
    if D is None:
        D, Q = load_z()
    items = pl.read_parquet(BANK / "items.parquet").select("id", "workbookId", "dup_group", "majorUnit")
    ta = pl.read_parquet(I.TEXT_A)
    ocr = ta.select("id", "text")
    missing = set(ta.filter(pl.col("status") == "missing")["id"].to_list())
    df = pl.DataFrame({"id": ids}).join(items, on="id", how="left").join(ocr, on="id", how="left").with_columns(pl.col("text").fill_null(""))
    assert df.height == len(ids) == D.shape[0] == Q.shape[0]
    wb, dup, sem = df["workbookId"].to_numpy(), df["dup_group"].to_numpy(), df["majorUnit"].to_numpy().astype(str)
    texts = df["text"].to_list()
    nums = [numbers(t) for t in texts]
    usable = np.array([len(t) >= rerank.MIN_CHARS and i not in missing for i, t in zip(ids, texts)])  # a problem with no question on its page is never recommended
    held = held_query_ids()
    # eval queries stay even when broken: an empty list scores 0, as the test rule says
    queries = only if only is not None else (set(pl.read_parquet(BANK / "rerank_final.parquet")["qid"].unique().to_list()) - missing) | held
    X = N.ngram_matrix([plain(t) for t in texts])
    n_gram = np.asarray(X.sum(1)).ravel()
    rows_q, rows_c, rows_r, rows_s, rows_nc = [], [], [], [], []
    near_kept = near_dropped = 0
    for a in range(0, len(ids), 256):
        rng = slice(a, min(a + 256, len(ids)))
        if not queries & set(ids[rng]):
            continue
        s = Q[rng] @ D.T
        inter = (X[rng] @ X.T).toarray()
        union = n_gram[rng, None] + n_gram[None, :] - inter
        with np.errstate(invalid="ignore", divide="ignore"):
            jac = np.where(union > 0, inter / union, 0.0)
        for r in range(s.shape[0]):
            k = a + r
            if ids[k] not in queries:
                continue
            ok = eligible(sem[k], sem, wb == wb[k], dup == dup[k]) & usable
            ok[k] = False
            nc = np.where(ok & (jac[r] >= SAME_NUMBERS_J))[0]
            near = set()
            for c in nc:
                if same_problem(float(jac[r, c]), nums[c], nums[k]):  # a true duplicate, 6.2 step 2
                    ok[c] = False
                    near_dropped += 1
                elif jac[r, c] >= N.NEAR_COPY_J:  # same text with other numbers: a numeric variant, which Idea A accepts
                    near.add(int(c))
                    near_kept += 1
            sc = np.where(ok, s[r], -np.inf)
            top = np.argpartition(-sc, DEEP_K)[:DEEP_K]
            top = top[np.argsort(-sc[top])]
            for rank, c in enumerate(top, 1):
                if np.isfinite(sc[c]):
                    rows_q.append(ids[k]); rows_c.append(ids[c]); rows_r.append(rank); rows_s.append(float(sc[c])); rows_nc.append(int(c) in near)
        print(a, len(ids), flush=True)
    d = pl.DataFrame({"qid": rows_q, "cid": rows_c, "z_rank": rows_r, "score": rows_s, "near_numeric": rows_nc},
                     schema={"qid": pl.String, "cid": pl.String, "z_rank": pl.Int32, "score": pl.Float32, "near_numeric": pl.Boolean})
    d.write_parquet(deep_path)
    d.filter(pl.col("z_rank") <= TOP).write_parquet(pool_path)
    print("queries", d["qid"].n_unique(), "deep pairs", d.height, "near numeric kept", near_kept, "near same numbers dropped", near_dropped)


def pool_dict() -> dict[str, list[str]]:
    d = pl.read_parquet(POOL).sort(["qid", "z_rank"])
    out: dict[str, list[str]] = {}
    for q, c in d.select("qid", "cid").iter_rows():
        out.setdefault(q, []).append(c)
    return out


def testset() -> None:
    sets = {"eval17_a_test": 80, "eval18_a_diag": 40}
    for d in sets:
        if (BANK / d / "queries.json").exists():
            sys.exit(f"{d} exists: fixed")
    ctx, used = I.load_ctx(), I.used_uuids()
    qs = sorted(q for q in pool_dict() if q not in used and len(ctx["text"].get(q) or "") >= I.MIN_TEXT and (BANK / "crops" / f"{q}.webp").exists())
    taken: set[str] = set()
    for name, n in sets.items():
        per = {s: sorted((q for q in qs if ctx["sem"][q] == s and q not in taken), key=lambda q: I.hkey(name, q)) for s in I.SEMESTERS}
        pick: list[str] = []
        i = 0
        while len(pick) < n:
            s = I.SEMESTERS[i % 6]
            i += 1
            if per[s]:
                pick.append(per[s].pop(0))
        taken |= set(pick)
        (BANK / name).mkdir(parents=True, exist_ok=True)
        (BANK / name / "queries.json").write_text(json.dumps(pick, indent=0), encoding="utf-8")
        print(name, len(pick), {s: sum(ctx["sem"][q] == s for q in pick) for s in I.SEMESTERS})


def prompt_for(ctx: dict, q: str, cands: list[str]) -> str:
    body = "\n\n".join(f"CANDIDATE {i + 1} (semester {ctx['sem'][c]}):\n{I.problem(ctx, c)}" for i, c in enumerate(cands))
    return I.PROMPT.format(qs=ctx["sem"][q], q=I.problem(ctx, q), c=body) + BANK_SUFFIX


def fingerprint(ctx: dict, q: str, cands: list[str]) -> str:
    return I.hkey("rerank", prompt_for(ctx, q, cands), *cands)


def params(prompt: str) -> dict:
    return {"model": I.MODELS["haiku_low"], "max_tokens": MAX_TOKENS, "output_config": {"effort": "low"}, "messages": [{"role": "user", "content": prompt}]}


def probe(n: int) -> None:
    ctx, pool = I.load_ctx(), pool_dict()
    qs = sorted(pool, key=lambda q: I.hkey("probe", q))[:n]
    cl = I.client()
    tot_in = tot_out = ok = 0
    t0 = time.time()
    for q in qs:
        m = cl.messages.create(**params(prompt_for(ctx, q, pool[q])))
        I.log_usage("probe_bank", I.MODELS["haiku_low"], m.usage)
        tot_in += m.usage.input_tokens
        tot_out += m.usage.output_tokens
        ok += I.parse_reply(I.text_of(m), len(pool[q])) is not None
        print(q[:8], m.usage.input_tokens, m.usage.output_tokens, m.stop_reason, flush=True)
    per = (tot_in * BATCH_PRICE[0] + tot_out * BATCH_PRICE[1]) / 1e6 / n
    print("valid", ok, "of", n, "avg in", tot_in // n, "avg out", tot_out // n, "seconds per call", round((time.time() - t0) / n, 1))
    print("projected batch USD for", len(pool), "queries:", round(per * len(pool), 2), "| per problem KRW at 1450:", round(per * 1450, 2))


def load_raw() -> list[dict]:
    return [json.loads(x) for x in RAW.read_text(encoding="utf-8").splitlines() if x.strip()] if RAW.exists() else []


def batch_spent() -> float:
    return sum((r.get("in", 0) * BATCH_PRICE[0] + r.get("out", 0) * BATCH_PRICE[1]) / 1e6 for r in load_raw())


def ingest(cl, bid: str, manifest: dict[str, dict]) -> None:
    with RAW.open("a", encoding="utf-8") as f:
        for r in cl.messages.batches.results(bid):
            q = r.custom_id
            sent = manifest[q]
            rec = {"qid": q, "batch": bid, "ok": False, "text": "", "in": 0, "out": 0, "fp": sent["fp"]}
            if r.result.type == "succeeded":
                m = r.result.message
                text = "".join(b.text for b in m.content if b.type == "text")
                rec |= {"text": text, "in": m.usage.input_tokens, "out": m.usage.output_tokens, "stop": m.stop_reason}
                rec["ok"] = m.stop_reason != "max_tokens" and I.parse_reply(text, sent["n"]) is not None
            else:
                rec["error"] = r.result.type
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run() -> None:
    if "--yes" not in sys.argv:
        sys.exit("refusing without --yes: this spends real money; announce the cap in COORDINATION.md first")
    ctx, pool = I.load_ctx(), pool_dict()
    cl = I.client()
    if STATE.exists() and json.loads(STATE.read_text(encoding="utf-8")).get("pending"):
        sys.exit("a previous submission may have reached the provider: check its batch list, then clear 'pending' in the state file")
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"open": [], "manifests": {}}
    for bid in list(state["open"]):
        while cl.messages.batches.retrieve(bid).processing_status != "ended":
            time.sleep(30)
        ingest(cl, bid, state["manifests"][bid])
        state["open"].remove(bid)
        STATE.write_text(json.dumps(state), encoding="utf-8")
    fp = {q: fingerprint(ctx, q, c) for q, c in pool.items()}
    limit = stage_limit(len(pool))
    held = held_query_ids()
    chosen = sorted(pool, key=lambda q: (q not in held, I.hkey("stage", q)))[:limit]
    for attempt in range(3):
        # parsed again, so a reply accepted by an older, looser parser is retried instead of trusted
        done = {r["qid"] for r in load_raw() if r.get("ok") and r.get("fp") == fp.get(r["qid"]) and I.parse_reply(r["text"], len(pool[r["qid"]])) is not None}
        todo = [q for q in chosen if q not in done]
        print("attempt", attempt, "todo", len(todo), "spent", round(batch_spent(), 2), flush=True)
        if not todo:
            break
        for a in range(0, len(todo), rerank.MAX_REQ):
            part = todo[a:a + rerank.MAX_REQ]
            # the cap holds before submission, at the worst case every reply can reach
            reserve = sum((len(prompt_for(ctx, q, pool[q])) / 2.5 * BATCH_PRICE[0] + MAX_TOKENS * BATCH_PRICE[1]) / 1e6 for q in part)
            if batch_spent() + reserve > CAP_USD:
                sys.exit(f"cap: spent {batch_spent():.2f} + worst case {reserve:.2f} exceeds {CAP_USD}")
            pending = {q: {"fp": fp[q], "n": len(pool[q])} for q in part}
            state["pending"] = pending  # on disk before the provider can charge, so a crash leaves evidence of what was sent
            STATE.write_text(json.dumps(state), encoding="utf-8")
            b = cl.messages.batches.create(requests=[{"custom_id": q, "params": params(prompt_for(ctx, q, pool[q]))} for q in part])
            state["open"].append(b.id)
            state["manifests"][b.id] = pending
            state.pop("pending")
            STATE.write_text(json.dumps(state), encoding="utf-8")
            print("submitted", b.id, len(part), flush=True)
            while (st := cl.messages.batches.retrieve(b.id)).processing_status != "ended":
                time.sleep(30)
            print("ended", st.request_counts.to_dict(), flush=True)
            ingest(cl, b.id, state["manifests"][b.id])
            state["open"].remove(b.id)
            STATE.write_text(json.dumps(state), encoding="utf-8")
    write_parquet(pool, ctx)
    print("spent", round(batch_spent(), 2))


def stage_limit(default: int) -> int:
    """--limit N or --limit=N. An unreadable value stops the run: this flag protects real money."""
    for k, a in enumerate(sys.argv):
        if a == "--limit":
            return int(sys.argv[k + 1])
        if a.startswith("--limit="):
            return int(a.split("=")[1])
    return default


def write_parquet(pool: dict | None = None, ctx: dict | None = None) -> None:
    pool = pool or pool_dict()
    ctx = ctx or I.load_ctx()
    good: dict[str, dict] = {}
    stale = 0
    for r in load_raw():
        if r.get("ok"):
            if r["qid"] in pool and r.get("fp") == fingerprint(ctx, r["qid"], pool[r["qid"]]) and I.parse_reply(r["text"], len(pool[r["qid"]])) is not None:
                good[r["qid"]] = r
            else:
                stale += 1
    rows = []
    for q, r in good.items():
        got = I.parse_reply(r["text"], len(pool[q]))
        for k, c in enumerate(pool[q], 1):
            v = got["rows"][k]
            rows.append({"qid": q, "cid": c, "z_rank": k, "skill": got["skill"], **v})
    pl.DataFrame(rows).write_parquet(RES)
    # an unlabeled test query would become an empty list and score 0 against this system only
    lost = sorted(q for q in held_query_ids() if q in pool and q not in good)
    print("queries", len(good), "of", len(pool), "pairs", len(rows), "stale replies ignored", stale, "evaluation queries without labels", len(lost))
    if lost:
        sys.exit(f"evaluation queries without labels: {lost[:5]}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    c = sys.argv[1]
    if c == "pool":
        build_pool()
    elif c == "dups":
        dups()
    elif c == "testset":
        testset()
    elif c == "probe":
        probe(int(sys.argv[2]))
    elif c == "run":
        run()
    elif c == "parquet":
        write_parquet()
    else:
        sys.exit(__doc__)
