"""Solution DNA (deviation 101, spec plans/2026-10-31-similar-problem-retrieval/dna_spec.md).

python -m bank.dna pilot            200 problems x 3 modes (Message Batches) -> results/pilot/dna_pilot.json
python -m bank.dna extract          full run with the chosen mode (resumable) -> data/bank/dna/dna.parquet
python -m bank.dna embed push|pull  Kaggle T4: Qwen3-Embedding-4B on the four DNA fields (no instruction)
python -m bank.dna features         dev pairs + candidate set + training pairs -> data/bank/dna/*.parquet
python -m bank.dna fit              logistic models, thresholds, CV -> results/pilot/dna_fit.json
python -m bank.dna freeze|rank|judge|report   PART 2, not run before the user says so

Anthropic usage is logged to data/bank/dna/usage.jsonl (same fields as bank/eval.py). Part 1 never reads an eval6 query's output.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

from bank import eval as ev
from bank import rerank
from bank.fetch import BANK
from pilot import config as C

DNA = BANK / "dna"
EVAL6 = BANK / "eval6"
RES = C.RES_DIR
USAGE = DNA / "usage.jsonl"
MODEL = rerank.MODEL
PRICE = rerank.BATCH_PRICE
KRW = 1450
MODES = ("off", "low", "medium")
PILOT_N = 200
MATCH_TOL = 0.03
MAX_KRW = 0.7
CAP_EXTRACT_USD = 8.0
MAX_REQ = 5000
POLL_S = 20
MAX_ATTEMPTS = 3
FIELDS = ("intent", "move", "plan", "surface")

PROMPT = """You are an expert Korean middle-school maths teacher. Solve the problem, then describe it. Reply with one JSON object and nothing else:
{"answer": final answer as short as possible,
 "intent": what this problem is designed to make the student practise. One clause, at most 15 words. Not a unit name. No numbers, names or story words.,
 "move": the decisive step that unlocks the solution, the thing a stuck student is missing. One clause, at most 20 words. Abstract: use general mathematical terms, no specific numbers, no names, no story objects. Two problems with different stories that need the same insight must get nearly the same sentence.,
 "plan": 3 to 5 abstract solution steps, each a short clause in the same abstract style,
 "surface": what the problem looks like on the outside: story or context, figure type, what is asked, the kind of numbers. Concrete words are welcome here. One clause.,
 "steps": integer, number of real reasoning steps,
 "difficulty": integer 1 to 5 for a middle-school student,
 "confidence": integer 1 to 3, how sure you are about your answer}
Problem:
{text}"""


# ----------------------------------------------------------------------------- pure parts
CIRCLED = {c: str(i + 1) for i, c in enumerate("①②③④⑤⑥⑦⑧⑨⑩")}
SUPER = {"²": "^2", "³": "^3", "¹": "^1", "−": "-", "×": "*", "÷": "/", "·": "*"}


def norm_answer(s: str | None) -> str:
    """Comparable form of an answer: no $, spaces, part labels, circled digits, Hangul words, units, LaTeX fractions as a/b, 'x=' prefixes."""
    t = str(s or "")
    for k, v in CIRCLED.items():
        t = t.replace(k, v)
    for k, v in SUPER.items():
        t = t.replace(k, v)
    t = re.sub(r"(?:(?<=^)|(?<=\s))\(\d\)\s*", "", t)  # part labels "(1) "
    t = re.sub(r"\\(?:text|mathrm)\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\\(?:left|right|,|!|;|quad)", "", t)
    t = t.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\times", "*").replace("\\cdot", "*").replace("\\pi", "π")
    for _ in range(3):
        t = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", t)
    t = re.sub(r"\\sqrt\{([^{}]*)\}", r"√\1", t)
    t = re.sub(r"\^\{?\\circ\}?|\(\^\{?\\circ\}?\)|°", "", t).replace("$", "")
    t = re.sub(r"[가-힣]+", "", t)
    t = re.sub(r"\s+", "", t).lower()
    t = re.sub(r"(?<=\d)(?:cm|km|kg|m|g)(?:\^?[23])?(?![a-z])", "", t)
    t = t.replace("{", "").replace("}", "")
    t = re.sub(r"\((-?[\w.√]+)\)(?=/|$|,)", r"\1", t)  # (3)/(2) -> 3/2
    t = re.sub(r"/\((-?[\w.√]+)\)", r"/\1", t)
    t = re.sub(r"^[a-z]=(?=[^=]+$)", "", t)
    return t.strip(".,;")


def mcq_options(problem_text: str) -> dict[str, str]:
    """{'1': option text, ...} from the circled choices of an OCR problem text (empty when there are none)."""
    parts = re.split(r"([①②③④⑤])", problem_text or "")
    return {CIRCLED[parts[k]]: parts[k + 1] for k in range(1, len(parts) - 1, 2)}


def answer_ok(model_answer: str | None, db_answer: str | None, problem_text: str | None = None) -> bool | None:
    """None when the DB answer is unusable. '[MCQn]' answers match a circled digit n, the digit alone, or the text of choice n in the problem.
    Otherwise True on equal normal forms, containment (>= 3 chars) or every part of the DB answer found."""
    db = str(db_answer or "")
    if re.search(r"\[MCQ\d\]", db):
        want = set(re.findall(r"\[MCQ(\d)\]", db))
        m = str(model_answer or "")
        got = {CIRCLED[c] for c in m if c in CIRCLED}
        if got:
            return got == want
        opts = mcq_options(problem_text or "")
        nm = norm_answer(m)
        if nm in want and len(want) == 1:
            return True
        return bool(nm) and any(norm_answer(opts.get(w, "")) == nm for w in want) if len(want) == 1 else False
    d = norm_answer(db)
    if not d:
        return None
    m = norm_answer(model_answer)
    if not m:
        return False
    if m == d or (len(d) >= 3 and d in m) or (len(m) >= 3 and m in d):
        return True
    parts = [norm_answer(p) for p in re.split(r"(?:^|\s)\(\d\)\s*", db) if p.strip()]
    return len(parts) > 1 and all(p and p in m for p in parts)


def parse_dna(text: str) -> dict | None:
    """The JSON object of a reply (the last one that starts with an "answer" key, so reasoning text before it is ignored), validated;
    plan lists are joined with ' ; '. None when unusable."""
    starts = [m.start() for m in re.finditer(r"\{\s*\"answer\"", text)]
    b = text.rfind("}")
    if not starts or b <= starts[-1]:
        return None
    try:
        o = json.loads(text[starts[-1]:b + 1])
    except ValueError:
        return None
    if not isinstance(o, dict):
        return None
    try:
        plan = o["plan"]
        plan = " ; ".join(str(x) for x in plan) if isinstance(plan, list) else str(plan)
        out = {"answer": str(o["answer"]), "intent": str(o["intent"]).strip(), "move": str(o["move"]).strip(), "plan": plan.strip(),
               "surface": str(o["surface"]).strip(), "steps": int(o["steps"]), "difficulty": int(o["difficulty"]), "confidence": int(o["confidence"])}
    except (KeyError, TypeError, ValueError):
        return None
    return out if all(out[k] for k in FIELDS) else None


def choose_mode(stats: dict[str, dict]) -> dict:
    """Cheapest mode whose answer match is within MATCH_TOL of the best and whose cost is <= MAX_KRW; else the cheapest within tolerance, flagged."""
    best = max(s["match"] for s in stats.values())
    near = {m: s for m, s in stats.items() if s["match"] >= best - MATCH_TOL}
    cheap = {m: s for m, s in near.items() if s["krw"] <= MAX_KRW}
    pool, met = (cheap, True) if cheap else (near, False)
    m = min(pool, key=lambda k: pool[k]["krw"])
    return {"mode": m, "cost_rule_met": met, "best_match": best}


def usd_of(tin: int, tout: int) -> float:
    return (tin * PRICE[0] + tout * PRICE[1]) / 1e6


def hkey(tag: str, x: str) -> str:
    return hashlib.sha256(f"{tag}|{x}".encode()).hexdigest()


# ----------------------------------------------------------------------------- data
def problem_texts() -> tuple[dict[str, str], list[str]]:
    """(text + figure per id as bank/rerank.py builds it, searchable ids = those with a rerank list)."""
    text, nbrs = rerank.load_inputs(None)
    return text, sorted(nbrs)


def db_answers() -> dict[str, str]:
    return dict(pl.read_parquet(BANK / "items.parquet").select("id", "answer").iter_rows())


def eval_ids() -> set[str]:
    from bank.build_teacher import excluded_ids
    from bank.precision_fix import load_sets, teacher_ids
    out = excluded_ids() | teacher_ids() | {q for v in load_sets().values() for q in v}
    f = EVAL6 / "queries.json"
    if f.exists():
        out |= set(json.loads(f.read_text(encoding="utf-8"))["queries"])
    return out


def request_params(mode: str, text: str) -> dict:
    p = {"model": MODEL, "max_tokens": 3000 if mode == "off" else 12000,
         "messages": [{"role": "user", "content": PROMPT.replace("{text}", text)}]}
    if mode == "off":
        p["thinking"] = {"type": "disabled"}
    else:
        p["output_config"] = {"effort": mode}
    return p


# ----------------------------------------------------------------------------- Batches plumbing
def client():
    from pilot.env_keys import env_vars
    import os
    os.environ.setdefault("ANTHROPIC_API_KEY", env_vars("ANTHROPIC_API_KEY")["ANTHROPIC_API_KEY"])
    import anthropic
    return anthropic.Anthropic()


def spent_usd() -> float:
    if not USAGE.exists():
        return 0.0
    return sum(json.loads(x)["usd"] for x in USAGE.read_text(encoding="utf-8").splitlines() if x.strip())


def run_batches(cl, reqs: dict[str, dict], stage: str, kind: str = "dna") -> dict[str, dict]:
    """reqs = {custom_id: params}. Chunks of MAX_REQ are submitted together, polled until all ended. Returns {custom_id: {text, stop, in, out, batch}};
    a request that did not succeed is missing. Usage goes to USAGE. Batch ids are printed first so a crash can be recovered."""
    DNA.mkdir(parents=True, exist_ok=True)
    keys = list(reqs)
    batches = []
    for i in range(0, len(keys), MAX_REQ):
        part = keys[i:i + MAX_REQ]
        b = cl.messages.batches.create(requests=[{"custom_id": k, "params": reqs[k]} for k in part])
        batches.append(b.id)
        print(f"[{stage}] batch {b.id} {len(part)} requests", flush=True)
        (DNA / "open_batches.json").write_text(json.dumps({"stage": stage, "batches": batches}), encoding="utf-8")
    out = {}
    for bid in batches:
        while (s := cl.messages.batches.retrieve(bid)).processing_status != "ended":
            time.sleep(POLL_S)
        print(f"[{stage}] ended {bid}", s.request_counts.to_dict(), flush=True)
        out |= ingest_batch(cl, bid, reqs, stage, kind)
    return out


def ingest_batch(cl, bid: str, reqs: dict[str, dict], stage: str, kind: str) -> dict[str, dict]:
    out = {}
    with USAGE.open("a", encoding="utf-8") as f:
        for r in cl.messages.batches.results(bid):
            if r.result.type != "succeeded":
                print(f"[{stage}] {r.custom_id}: {r.result.type}", flush=True)
                continue
            m = r.result.message
            usd = usd_of(m.usage.input_tokens, m.usage.output_tokens)
            f.write(json.dumps({"id": r.custom_id, "kind": kind, "stage": stage, "model": MODEL, "batch": bid, "in": m.usage.input_tokens,
                                "out": m.usage.output_tokens, "stop": m.stop_reason, "usd": round(usd, 6)}) + "\n")
            out[r.custom_id] = {"text": "".join(x.text for x in m.content if x.type == "text"), "stop": m.stop_reason,
                                "in": m.usage.input_tokens, "out": m.usage.output_tokens, "batch": bid}
    return out


def append_raw(path: Path, key_to_rec: dict[str, dict]) -> None:
    with path.open("a", encoding="utf-8") as f:
        for k, r in key_to_rec.items():
            f.write(json.dumps({"key": k} | r, ensure_ascii=False) + "\n")


def read_raw(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def valid(r: dict) -> bool:
    return r.get("stop") != "max_tokens" and parse_dna(r.get("text", "")) is not None


# ----------------------------------------------------------------------------- stage pilot
def pilot_ids(text: dict[str, str], ids: list[str], ans: dict[str, str]) -> list[str]:
    old = eval_ids()
    ok = [i for i in ids if i not in old and norm_answer(ans.get(i)) and len(text.get(i, "")) >= rerank.MIN_CHARS]
    return sorted(ok, key=lambda i: hkey("dna-pilot", i))[:PILOT_N]


def stage_pilot() -> None:
    text, ids = problem_texts()
    ans = db_answers()
    sample = pilot_ids(text, ids, ans)
    raw_path = DNA / "pilot_raw.jsonl"
    done = {r["key"] for r in read_raw(raw_path)}
    cl = client()
    reqs = {f"{m}_{i}": request_params(m, text[i]) for m in MODES for i in sample if f"{m}_{i}" not in done}
    if reqs:
        print("pilot requests", len(reqs), flush=True)
        append_raw(raw_path, run_batches(cl, reqs, "pilot", "pilot"))
    raw = {r["key"]: r for r in read_raw(raw_path)}
    stats = {}
    for m in MODES:
        rows = [raw.get(f"{m}_{i}") for i in sample]
        got = [(i, r) for i, r in zip(sample, rows) if r]
        parsed = {i: (parse_dna(r["text"]) if r["stop"] != "max_tokens" else None) for i, r in got}
        oks = [answer_ok(p["answer"], ans[i], text[i]) for i, p in parsed.items() if p]
        usable = [o for o in oks if o is not None]
        tin, tout = sum(r["in"] for _, r in got), sum(r["out"] for _, r in got)
        stats[m] = {"requests": len(got), "valid": sum(p is not None for p in parsed.values()), "max_tokens": sum(r["stop"] == "max_tokens" for _, r in got),
                    "answer_usable": len(usable), "match": round(sum(usable) / max(len(usable), 1), 4),
                    "mean_in": round(tin / max(len(got), 1)), "mean_out": round(tout / max(len(got), 1)),
                    "usd_per_problem": round(usd_of(tin, tout) / max(len(got), 1), 6), "krw": round(usd_of(tin, tout) / max(len(got), 1) * KRW, 4)}
    pick = choose_mode(stats)
    out = {"sample_n": len(sample), "sample_rule": "sha256 order of 'dna-pilot|id', searchable, usable DB answer, outside every eval set (incl. eval6)",
           "rule": f"cheapest mode within {MATCH_TOL} of best answer match and <= {MAX_KRW} KRW/problem at {KRW}", "modes": stats, "chosen": pick,
           "projected_full_usd": round(stats[pick["mode"]]["usd_per_problem"] * len(ids), 2), "n_searchable": len(ids)}
    (RES / "dna_pilot.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


# ----------------------------------------------------------------------------- stage extract
def stage_extract() -> None:
    mode = json.loads((RES / "dna_pilot.json").read_text(encoding="utf-8"))["chosen"]["mode"]
    text, ids = problem_texts()
    ans = db_answers()
    raw_path = DNA / "extract_raw.jsonl"
    cl = client()
    for rnd in range(MAX_ATTEMPTS):
        raw = read_raw(raw_path)
        okset = {r["key"] for r in raw if valid(r)}
        att = {}
        for r in raw:
            att[r["key"]] = att.get(r["key"], 0) + 1
        todo = [i for i in ids if i not in okset and att.get(i, 0) < MAX_ATTEMPTS]
        if not todo:
            break
        pilot = json.loads((RES / "dna_pilot.json").read_text(encoding="utf-8"))["modes"][mode]
        proj = spent_usd() + len(todo) * pilot["usd_per_problem"] * 1.15
        print(f"round {rnd + 1}: {len(todo)} to run, mode {mode}, projected total ${proj:.2f} (cap ${CAP_EXTRACT_USD})", flush=True)
        if proj > CAP_EXTRACT_USD:
            sys.exit("projection above the extraction cap: stop")
        append_raw(raw_path, run_batches(cl, {i: request_params(mode, text[i]) for i in todo}, f"extract-r{rnd + 1}", "extract"))
    rows, tin, tout, n_calls = [], 0, 0, 0
    last_ok = {}
    for r in read_raw(raw_path):
        n_calls += 1
        tin, tout = tin + r["in"], tout + r["out"]
        if valid(r):
            last_ok[r["key"]] = r
    for i in ids:
        r = last_ok.get(i)
        if r:
            p = parse_dna(r["text"])
            rows.append({"id": i} | p | {"db_answer": ans.get(i), "answer_ok": answer_ok(p["answer"], ans.get(i), text.get(i)), "out_tokens": r["out"]})
    schema = {"id": pl.String, "answer": pl.String, "intent": pl.String, "move": pl.String, "plan": pl.String, "surface": pl.String, "steps": pl.Int64,
              "difficulty": pl.Int64, "confidence": pl.Int64, "db_answer": pl.String, "answer_ok": pl.Boolean, "out_tokens": pl.Int64}
    df = pl.DataFrame(rows, schema=schema)
    df.write_parquet(DNA / "dna.parquet")
    usable = df.filter(pl.col("answer_ok").is_not_null())
    cost = usd_of(tin, tout)
    rep = {"mode": mode, "problems": len(ids), "valid": df.height, "failed": [i for i in ids if i not in last_ok], "calls_incl_retries": n_calls,
           "answer_usable": usable.height, "answer_match": round(float(usable["answer_ok"].mean()), 4),
           "real_cost_usd": round(cost, 3), "krw_per_problem": round(cost * KRW / len(ids), 4), "tokens_in": tin, "tokens_out": tout}
    (RES / "dna_extract.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=1, ensure_ascii=False))


# ----------------------------------------------------------------------------- stage embed (Kaggle T4)
def prepare_bankdna(indir: Path) -> None:
    """Four fields per problem, ids 'id|field', no instruction (symmetric): job instruction is empty so docs and 'queries' are the same."""
    d = pl.read_parquet(DNA / "dna.parquet")
    ids, texts = [], []
    for r in d.iter_rows(named=True):
        for f in FIELDS:
            ids.append(f"{r['id']}|{f}")
            texts.append(r[f])
    (indir / "job.json").write_text(json.dumps({"mode": "embed", "systems": ["Z_txt"], "ids": ids, "texts": texts, "crops": [], "instruction": ""}),
                                    encoding="utf-8")
    print(f"prepared bankdna: {len(ids)} texts")


def stage_embed(cmd: str) -> None:
    from bank import kjob_bank as KB
    from pilot import kjob as K
    KB.PREPARE["bankdna"] = prepare_bankdna
    if cmd == "push":
        KB.push("bankdna")
    elif cmd == "status":
        K.status("bankdna")
    else:
        import shutil
        out = K.DATA / "bankdna_out"
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        r = K.kaggle("kernels", "output", f"{K.USER}/spr-bankdna", "-p", str(out))
        print(r.stdout[-400:], r.stderr[-400:])
        run = next(out.rglob("run.json"), None)
        if run is None:
            raise SystemExit("no run.json in output (kernel not finished or failed)")
        rj = json.loads(run.read_text(encoding="utf-8"))
        with K.LEDGER.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"host": "kaggle-T4", "job": "bankdna", "wall_h": round(rj["wall_total_s"] / 3600, 3), "ts": time.strftime("%Y-%m-%d %H:%M")}) + "\n")
        for name in ("Z_txt.npy", "ids.txt"):
            shutil.copy2(run.parent / name, DNA / ("dna_" + name))
        print("pulled bankdna, wall_s", rj["wall_total_s"], json.dumps(rj.get("info"))[:300])


# ----------------------------------------------------------------------------- features
class Space:
    """DNA embeddings per field, texts, answers and Z_txt for the problems that have a DNA record."""

    def __init__(self) -> None:
        from pilot.fix_probe import grams
        d = pl.read_parquet(DNA / "dna.parquet")
        self.ids = d["id"].to_list()
        self.row = {i: k for k, i in enumerate(self.ids)}
        eids = (DNA / "dna_ids.txt").read_text(encoding="utf-8").split("\n")
        E = np.load(DNA / "dna_Z_txt.npy")
        pos = {k: n for n, k in enumerate(eids)}
        self.E = {f: E[[pos[f"{i}|{f}"] for i in self.ids]] for f in FIELDS}
        zi = (BANK / "emb" / "ids.txt").read_text(encoding="utf-8").split()
        zp = {i: k for k, i in enumerate(zi)}
        sel = [zp[i] for i in self.ids]
        self.Zq = np.load(BANK / "emb" / "Z_txt.q.npy", mmap_mode="r")[sel]
        self.Zd = np.load(BANK / "emb" / "Z_txt.npy", mmap_mode="r")[sel]
        ocr = dict(pl.read_parquet(BANK / "ocr_prob.parquet").select("id", "text").iter_rows())
        self.text = {i: ocr.get(i) or "" for i in self.ids}
        self.grams = [grams(self.text[i]) for i in self.ids]
        from pilot.fix_probe import mask
        self.masked = [mask(self.text[i]) for i in self.ids]
        self.ans = [norm_answer(a) for a in d["answer"].to_list()]
        self.diff = d["difficulty"].to_numpy()
        items = pl.read_parquet(BANK / "items.parquet").select("id", "dup_group", "majorUnit")
        im = {r["id"]: r for r in items.iter_rows(named=True)}
        self.dup = [im[i]["dup_group"] for i in self.ids]
        self.sem = [im[i]["majorUnit"] for i in self.ids]

    def features(self, q: list[str], c: list[str]) -> pl.DataFrame:
        from pilot.fix_probe import jac
        qi = np.array([self.row[x] for x in q])
        ci = np.array([self.row[x] for x in c])
        cols = {f: np.einsum("ij,ij->i", self.E[f][qi], self.E[f][ci]) for f in FIELDS}
        z = np.einsum("ij,ij->i", self.Zq[qi], self.Zd[ci])
        return pl.DataFrame({
            "qid": q, "cid": c, "move": cols["move"], "intent": cols["intent"], "plan": cols["plan"], "surface": cols["surface"], "z": z,
            "jac": [jac(self.grams[a], self.grams[b]) for a, b in zip(qi, ci)],
            "same_ans": [float(bool(self.ans[a]) and self.ans[a] == self.ans[b]) for a, b in zip(qi, ci)],
            "ddiff": np.abs(self.diff[qi] - self.diff[ci]).astype(float)})

    def channel_scores(self, q: str) -> dict[str, np.ndarray]:
        k = self.row[q]
        out = {f: self.E[f] @ self.E[f][k] for f in FIELDS}
        out["z"] = self.Zd @ self.Zq[k]
        return out

    def allowed(self, q: str) -> np.ndarray:
        """Boolean mask of candidates: not the query, not in its dup_group, not the same masked text."""
        k = self.row[q]
        return np.array([j != k and self.dup[j] != self.dup[k] and self.masked[j] != self.masked[k] for j in range(len(self.ids))])


class Eligibility:
    """Production's candidate eligibility (deviation 109): bank.neighbours.eligible_block (different sib_cluster, different dup_group, char-5-gram
    Jaccard < NEAR_COPY_J), mapped to the problems that have a DNA record. mask(q) is a bool array over sp.ids."""

    def __init__(self, sp: "Space") -> None:
        from bank import neighbours as N
        eids = (BANK / "emb" / "ids.txt").read_text(encoding="utf-8").split(chr(10))
        items = pl.read_parquet(BANK / "items.parquet").select("id", "sib_cluster", "dup_group")
        ocr = pl.read_parquet(BANK / "ocr_prob.parquet").select("id", "text")
        df = pl.DataFrame({"id": eids}).join(items, on="id", how="left").join(ocr, on="id", how="left").with_columns(pl.col("text").fill_null(""))
        self.N = N
        self.sib, self.dup = df["sib_cluster"].to_numpy(), df["dup_group"].to_numpy()
        self.X = N.ngram_matrix(df["text"].to_list())
        self.n_gram = np.asarray(self.X.sum(1)).ravel()
        epos = {i: k for k, i in enumerate(eids)}
        self.erow = np.array([epos[i] for i in sp.ids])

    def mask(self, q_row_in_sp: int) -> np.ndarray:
        k = int(self.erow[q_row_in_sp])
        e = self.N.eligible_block(slice(k, k + 1), self.X, self.n_gram, self.sib, self.dup)[0]
        return e[self.erow]


FEATS = ["move", "intent", "plan", "surface", "z", "jac", "same_ans", "ddiff"]
CAND_CHANNELS = ("move", "plan", "intent", "z")
CAND_TOP = 200
DEV_SETS = {"eval": "eval", "eval2": "eval2", "eval3": "eval3", "eval4": "eval4"}


def dev_queries() -> dict[str, list[str]]:
    from bank.build_teacher import UUID
    out = {}
    for s in DEV_SETS:
        out[s] = sorted(set(UUID.findall((BANK / s / "queries.json").read_text(encoding="utf-8"))))
    return out


def dev_judged(sp: Space) -> pl.DataFrame:
    """Every judged pair (judges A, B, +C) of eval, eval2, eval3, eval4 with category good / template / wrong (precision_why reading)."""
    from pilot.gold_packets import pair_id
    from bank.precision_fix import category
    allids = pl.read_parquet(BANK / "items.parquet")["id"].to_list()
    rr = pl.read_parquet(BANK / "rerank.parquet").select("qid", "cid")
    nb = pl.read_parquet(BANK / "nbrs_Z_txt.parquet").select("qid", "cid")
    prio = {}
    for q, c in list(rr.iter_rows()) + list(nb.iter_rows()):
        prio.setdefault(q, set()).add(c)
    rows, unmatched = [], 0
    allq = sorted({q for v in dev_queries().values() for q in v})
    pidmap, full = {}, None
    for q in allq:
        for c in prio.get(q, ()):
            pidmap.setdefault(pair_id(q, c), (q, c))
    for s, qs in dev_queries().items():
        judged = {}
        for pool in sorted(p for p in (BANK / s / "judg").iterdir() if (p / "A.tsv").exists() and (p / "B.tsv").exists()):
            A, B = ev.read_valid(pool / "A.tsv"), ev.read_valid(pool / "B.tsv")
            Cc = ev.read_valid(pool / "C.tsv") if (pool / "C.tsv").exists() else {}
            for pid in set(A) & set(B):
                judged.setdefault(pid, (A[pid], B[pid], Cc.get(pid)))
        for pid, (a, b, c3) in judged.items():
            qc = pidmap.get(pid)
            if qc is None:
                if full is None:  # slow path, built once per set: every (query, item) hash; only unique hits count
                    full = {}
                    for q in allq:
                        for c in allids:
                            full.setdefault(pair_id(q, c), []).append((q, c))
                cand = full.get(pid, [])
                qc = cand[0] if len(cand) == 1 else None
            if qc is None:
                unmatched += 1
                continue
            ga, gb = int(a[1]), int(b[1])
            if abs(ga - gb) >= 2 and c3 is None:
                unmatched += 1
                continue
            fin = ev.final_grade(ga, gb, int(c3[1]) if c3 else None)
            flag = any(x[2] == "1" or x[3] == "1" for x in (a, b))
            rows.append({"set": s, "qid": qc[0], "cid": qc[1], "final": fin, "flag": flag, "cat": category(fin, flag)})
    d = pl.DataFrame(rows).unique(subset=["qid", "cid"], keep="first")
    print(f"dev judged pairs {d.height}, unmatched {unmatched}", flush=True)
    d = d.filter(pl.col("qid").is_in(sp.ids) & pl.col("cid").is_in(sp.ids))
    return d.with_columns(pl.lit(unmatched).alias("n_unmatched"))


def train_pairs(sp: Space, banned: set[str]) -> pl.DataFrame:
    """rerank.parquet pairs (Haiku grade, template) plus 3 random same-semester negatives per query; no pair touches `banned` (eval6 + dev queries)."""
    rr = pl.read_parquet(BANK / "rerank.parquet").select("qid", "cid", "grade", "template")
    ok = set(sp.ids) - banned
    rr = rr.filter(pl.col("qid").is_in(list(ok)) & pl.col("cid").is_in(list(ok)))
    rng = np.random.default_rng(0)
    bysem: dict[str, list[str]] = {}
    for i in sp.ids:
        if i in ok:
            bysem.setdefault(sp.sem[sp.row[i]], []).append(i)
    seen = set(zip(rr["qid"], rr["cid"]))
    neg = []
    for q in rr["qid"].unique().to_list():
        pool = bysem[sp.sem[sp.row[q]]]
        for c in rng.choice(pool, 6, replace=False):
            if c != q and (q, c) not in seen and len(neg) < 3 * rr["qid"].n_unique() and sum(1 for n in neg[-3:] if n[0] == q) < 3:
                neg.append((q, str(c)))
    rr = rr.with_columns(pl.lit("rerank").alias("src"))
    ng = pl.DataFrame({"qid": [a for a, _ in neg], "cid": [b for _, b in neg], "grade": 0, "template": 0}, schema={"qid": pl.String, "cid": pl.String, "grade": pl.Int8, "template": pl.Int8}).with_columns(pl.lit("random").alias("src"))
    t = pl.concat([rr, ng])
    f = sp.features(t["qid"].to_list(), t["cid"].to_list())
    return t.join(f, on=["qid", "cid"], how="left")


def stage_features() -> None:
    sp = Space()
    dev = dev_judged(sp)
    f = sp.features(dev["qid"].to_list(), dev["cid"].to_list())
    dev = dev.join(f, on=["qid", "cid"], how="left")
    dev.write_parquet(DNA / "dev_pairs.parquet")
    banned = set(json.loads((EVAL6 / "queries.json").read_text(encoding="utf-8"))["queries"]) | set(dev["qid"].to_list()) | {q for v in dev_queries().values() for q in v}
    tr = train_pairs(sp, banned)
    tr.write_parquet(DNA / "train_pairs.parquet")
    print("dev pairs", dev.height, dev["cat"].value_counts().to_dicts(), "| train pairs", tr.height, tr["src"].value_counts().to_dicts(), flush=True)


# ----------------------------------------------------------------------------- fit
def auc_of(y, s) -> float | None:
    from pilot.fix_probe import auc
    y = np.asarray(y, bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return None
    return round(float(auc(y, np.asarray(s, float))), 4)


def fit_logit(X: np.ndarray, y: np.ndarray, C: float) -> dict:
    from sklearn.linear_model import LogisticRegression
    mu, sd = X.mean(0), X.std(0) + 1e-9
    m = LogisticRegression(C=C, max_iter=2000).fit((X - mu) / sd, y)
    return {"mu": mu, "sd": sd, "w": m.coef_[0], "b": float(m.intercept_[0]), "C": C}


def predict(m: dict, X: np.ndarray) -> np.ndarray:
    z = ((X - m["mu"]) / m["sd"]) @ m["w"] + m["b"]
    return 1 / (1 + np.exp(-z))


def pack(m: dict) -> dict:
    return {"C": m["C"], "intercept": round(m["b"], 4), "weights_standardised": {f: round(float(w), 4) for f, w in zip(FEATS, m["w"])},
            "mean": {f: round(float(x), 4) for f, x in zip(FEATS, m["mu"])}, "sd": {f: round(float(x), 4) for f, x in zip(FEATS, m["sd"])}}


def pick_C(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[float, dict]:
    from sklearn.model_selection import GroupKFold
    res = {}
    for C in (0.01, 0.1, 1.0):
        sc = []
        for tr, te in GroupKFold(4).split(X, y, groups):
            sc.append(auc_of(y[te], predict(fit_logit(X[tr], y[tr], C), X[te])))
        res[C] = round(float(np.mean(sc)), 4)
    return max(res, key=lambda c: (res[c], -c)), res


def grouped_cv_auc(d: pl.DataFrame, pos: str, neg: str, C: float = 0.1) -> dict:
    """Out-of-fold AUC of a logistic fit on judged dev pairs, folds grouped by query. pos/neg are categories."""
    from sklearn.model_selection import GroupKFold
    s = d.filter(pl.col("cat").is_in([pos, neg]))
    X, y, g = s.select(FEATS).to_numpy(), (s["cat"] == pos).to_numpy(), s["qid"].to_numpy()
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        oof[te] = predict(fit_logit(X[tr], y[tr], C), X[te])
    full = fit_logit(X, y, C)
    return {"n": len(y), "n_pos": int(y.sum()), "oof_auc": auc_of(y, oof), "weights_standardised": pack(full)["weights_standardised"]}


def channel_auc(d: pl.DataFrame, extra: dict[str, np.ndarray]) -> dict:
    out = {}
    gw = d["cat"].is_in(["good", "wrong"]).to_numpy()
    tg = d["cat"].is_in(["template", "good"]).to_numpy()
    cats = d["cat"].to_numpy()
    scores = {f: d[f].to_numpy() * (-1 if f == "ddiff" else 1) for f in FEATS} | extra
    for name, s in scores.items():
        out[name] = {"good_vs_wrong": auc_of(cats[gw] == "good", s[gw]),
                     "template_vs_good": auc_of(cats[tg] == "template", (-s if name == "ddiff" else s)[tg])}
    return out


def simulate(d: pl.DataFrame, pg: np.ndarray, pt: np.ndarray, t: float, f: float, show: int = 5) -> dict:
    """System D on the judged pool: rank by P(good), hide P(template) > t, drop P(good) < f, show at most `show`."""
    d = d.with_columns(pl.Series("pg", pg), pl.Series("pt", pt))
    n_q = d["qid"].n_unique()
    cats, empty = [], 0
    for _, g in d.group_by("qid"):
        s = g.filter((pl.col("pt") <= t) & (pl.col("pg") >= f)).sort("pg", descending=True).head(show)
        cats += s["cat"].to_list()
        empty += s.height == 0
    k = max(len(cats), 1)
    return {"queries": n_q, "shown": len(cats), "good_share": round(cats.count("good") / k, 4), "template": cats.count("template"), "wrong": cats.count("wrong"),
            "no_analog_rate": round(empty / n_q, 4)}


def choose_thresholds(d: pl.DataFrame, pg: np.ndarray, pt: np.ndarray) -> dict:
    """Rule fixed on development: maximise good share of shown results with no-analog rate <= 0.15; tie -> fewer templates, then more shown."""
    ts = [float(x) for x in np.quantile(pt, [0.5, 0.6, 0.7, 0.8, 0.9, 1.0])]
    fs = [0.0] + [float(x) for x in np.quantile(pg, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])]
    best, bk = None, None
    for t in ts:
        for f in fs:
            r = simulate(d, pg, pt, t, f)
            if r["no_analog_rate"] > 0.15:
                continue
            k = (r["good_share"], -r["template"], r["shown"])
            if bk is None or k > bk:
                best, bk = {"hide_template_above": round(t, 4), "no_analog_below": round(f, 4)} | r, k
    return best


def recall_block(sp: Space, dev: pl.DataFrame, models: tuple[dict, dict]) -> dict:
    """Recall of known good analogs (judged good dev pairs) in the top-20 of each channel, and of the union of top-200 lists."""
    mg, _ = models
    known = {q: set(g["cid"]) for q, g in dev.filter(pl.col("cat") == "good").group_by("qid")}
    known = {q[0] if isinstance(q, tuple) else q: v for q, v in known.items()}
    hit20 = {c: 0 for c in (*FIELDS, "z", "combined")}
    hit200 = {c: 0 for c in (*FIELDS, "z")}
    hit_union = hit_final = total = excluded = 0
    for q, goods in known.items():
        allow = sp.allowed(q)
        goods_ok = {c for c in goods if allow[sp.row[c]]}
        excluded += len(goods) - len(goods_ok)
        if not goods_ok:
            continue
        total += len(goods_ok)
        sc = {c: np.where(allow, s, -9) for c, s in sp.channel_scores(q).items()}
        top = {c: np.argsort(-s)[:CAND_TOP] for c, s in sc.items()}
        gi = {sp.row[c] for c in goods_ok}
        for c in (*FIELDS, "z"):
            hit20[c] += len(gi & set(top[c][:20].tolist()))
            hit200[c] += len(gi & set(top[c].tolist()))
        union = sorted({int(j) for c in CAND_CHANNELS for j in top[c]})
        hit_union += len(gi & set(union))
        f = sp.features([q] * len(union), [sp.ids[j] for j in union])
        pg = predict(mg, f.select(FEATS).to_numpy())
        ranked = [union[k] for k in np.argsort(-pg)[:20]]
        hit20["combined"] += len(gi & set(ranked))
    return {"known_good_pairs": total, "excluded_as_copies": excluded, "queries": len(known),
            "recall_top20": {c: round(v / total, 4) for c, v in hit20.items()},
            "recall_top200": {c: round(v / total, 4) for c, v in hit200.items()},
            "recall_union_of_top200_move_plan_intent_z": round(hit_union / total, 4),
            "note": "known good = dev pairs judged good; they were judged because earlier systems (Z_txt, R20, ...) listed them, so this is biased toward Z_txt"}


def acceptance_block(sp: Space) -> dict:
    """cos(move) separation of the two sides of the two-method contrast on the labelled mini-set (acceptance_set labels, eval6 ids dropped)."""
    ev6 = set(json.loads((EVAL6 / "queries.json").read_text(encoding="utf-8"))["queries"])
    lab = {}
    for name in ("acc_stepA.jsonl", "acc_stepB.jsonl"):
        for ln in (BANK / "ocr_compare" / name).read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            parts = r["text"].split("\t")
            if len(parts) >= 2 and parts[0] == "LABEL" and parts[1] in ("IDENT", "SUMPROD") and r["id"] in sp.row and r["id"] not in ev6:
                lab[r["id"]] = parts[1]
    ids = sorted(lab)
    out = {"n_ident": sum(v == "IDENT" for v in lab.values()), "n_sumprod": sum(v == "SUMPROD" for v in lab.values())}
    idx = [sp.row[i] for i in ids]
    side = np.array([lab[i] == "IDENT" for i in ids])
    iu = np.triu_indices(len(ids), 1)
    same = (side[:, None] == side[None, :])[iu]
    chans = {f: (sp.E[f][idx] @ sp.E[f][idx].T)[iu] for f in FIELDS} | {"z": (sp.Zd[idx] @ np.asarray(sp.Zd[idx]).T)[iu]}
    for c, s in chans.items():
        out[c] = {"mean_same_side": round(float(s[same].mean()), 4), "mean_other_side": round(float(s[~same].mean()), 4),
                  "gap": round(float(s[same].mean() - s[~same].mean()), 4), "auc_same_vs_other": auc_of(same, s)}
    out["note"] = "pairs of confirmed IDENT / SUMPROD problems; AUC = P(cos of a same-side pair > cos of an other-side pair). Keyword-selected, bank is middle school."
    return out


def stage_fit() -> None:
    sp = Space()
    tr, dev = pl.read_parquet(DNA / "train_pairs.parquet"), pl.read_parquet(DNA / "dev_pairs.parquet")
    X = tr.select(FEATS).to_numpy()
    yg = ((tr["grade"] >= 2) & (tr["template"] == 0)).to_numpy()
    yt = (tr["template"] == 1).to_numpy()
    g = tr["qid"].to_numpy()
    Cg, cvg = pick_C(X, yg, g)
    Ct, cvt = pick_C(X, yt, g)
    mg, mt = fit_logit(X, yg, Cg), fit_logit(X, yt, Ct)
    Xd = dev.select(FEATS).to_numpy()
    pg, pt = predict(mg, Xd), predict(mt, Xd)
    ch = channel_auc(dev, {"P_good": pg, "P_template(for template_vs_good)": pt})
    ch["P_template(for template_vs_good)"]["good_vs_wrong"] = None
    sets = sorted(dev["set"].unique().to_list())
    loso = []
    for s in sets:
        m = (dev["set"] != s).to_numpy()
        th = choose_thresholds(dev.filter(pl.Series(m)), pg[m], pt[m])
        held = simulate(dev.filter(pl.Series(~m)), pg[~m], pt[~m], th["hide_template_above"], th["no_analog_below"])
        loso.append({"held_out": s, "chosen_on_rest": {k: th[k] for k in ("hide_template_above", "no_analog_below", "good_share", "no_analog_rate")}, "held_out_result": held})
    thr = choose_thresholds(dev, pg, pt)
    base = {"no_filter_top5_by_P_good": simulate(dev, pg, pt, 1.1, 0.0), "top5_by_z": simulate(dev, dev["z"].to_numpy(), pt, 1.1, -9.0)}
    recall = recall_block(sp, dev, (mg, mt))
    out = {"train": {"pairs": tr.height, "src": tr["src"].value_counts().to_dicts(), "good_rate": round(float(yg.mean()), 4), "template_rate": round(float(yt.mean()), 4),
                     "label": "Haiku grade >= 2 and template 0 (good); template flag (template); random same-semester pairs = grade 0, unjudged",
                     "excludes": "pairs touching eval6 queries or dev-set queries", "C_good_cv_auc": cvg, "C_template_cv_auc": cvt},
           "dev": {"pairs": dev.height, "categories": dev["cat"].value_counts().to_dicts(), "queries": dev["qid"].n_unique(), "unmatched_pair_ids": int(dev["n_unmatched"][0])},
           "model_good": pack(mg), "model_template": pack(mt), "features": FEATS,
           "channel_auc_dev": ch,
           "grouped_cv_on_dev_good_vs_wrong": grouped_cv_auc(dev, "good", "wrong"),
           "grouped_cv_on_dev_template_vs_good": grouped_cv_auc(dev, "template", "good"),
           "recall": recall, "thresholds": thr, "thresholds_leave_one_set_out": loso, "baselines_on_judged_pool": base,
           "acceptance_miniset": acceptance_block(sp)}
    np.savez(DNA / "model.npz", **{f"g_{k}": v for k, v in mg.items()}, **{f"t_{k}": v for k, v in mt.items()})
    (RES / "dna_fit.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


# ----------------------------------------------------------------------------- PART 2: freeze, rank, judge, report (deviation 101)
FROZEN = RES / "dna_frozen.txt"
CAP_EVAL6_USD = 4.0
SHOW = 5
POOL = "pool"


def load_models() -> tuple[dict, dict]:
    z = np.load(DNA / "model.npz")
    return ({k[2:]: z[k] for k in z.files if k.startswith("g_")}, {k[2:]: z[k] for k in z.files if k.startswith("t_")})


def fitted() -> dict:
    return json.loads((RES / "dna_fit.json").read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def stage_freeze() -> None:
    import datetime as dt
    from bank import improve as imp
    if FROZEN.exists():
        sys.exit("frozen file exists")
    fit = fitted()
    stamp = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    thr = fit["thresholds"]
    body = f"""# frozen {stamp} BEFORE any eval6 query was ranked or judged (data/bank/eval6/queries.json existed before any DNA output)
SOLUTION DNA, frozen pipeline (deviation 101; spec plans/2026-10-31-similar-problem-retrieval/dna_spec.md)

EXTRACTION: model {MODEL}, mode effort low (chosen by the pilot rule, results/pilot/dna_pilot.json), Message Batches, input = OCR text (max 1200 chars) + [그림] description.
  OUTPUT LANGUAGE IS ENGLISH: the spec says Korean values but the prompt never asked for it; the model answered in English. Not changed.
  Answer match {json.loads((RES / 'dna_extract.json').read_text(encoding='utf-8'))['answer_match']} on usable DB answers (results/pilot/dna_extract.json). dna.parquet sha256[:16] {sha(DNA / 'dna.parquet')}.
EMBEDDING: Qwen3-Embedding-4B on Kaggle T4, fields intent, move, plan, surface, no instruction (symmetric). embeddings sha256[:16] {sha(DNA / 'dna_Z_txt.npy')}.
FEATURES (8): cos(move), cos(intent), cos(plan), cos(surface), cos(Z_txt) [Z_txt IS A FEATURE: query-instruction embedding vs document embedding], masked 4-gram Jaccard of OCR text,
  same normalised DNA answer, |difficulty difference|.
MODELS: standardised L2 logistic regression, no boosting. Trained on Haiku grades/template of rerank.parquet pairs (good = grade >= 2 and template 0; template = template 1) plus 3 random
  same-semester negatives per query; pairs touching eval6 or any dev-set query excluded. model.npz sha256[:16] {sha(DNA / 'model.npz')}.
  P(good): {json.dumps(fit['model_good'])}
  P(template): {json.dumps(fit['model_template'])}
CANDIDATES: union of the top-200 by cos(move), cos(plan), cos(intent) and Z_txt over the bank; copies excluded by dup_group and exact masked text.
THRESHOLDS (fixed on the judged development pairs of eval, eval2, eval3, eval4, results/pilot/dna_fit.json): hide a candidate if P(template) > {thr['hide_template_above']}; no analog if P(good) < {thr['no_analog_below']}.
  Leave-one-set-out held-out good share was 0.61, 0.71, 0.55, 0.73 (unstable; reported, not tuned).

SYSTEMS on 40 queries of data/bank/eval6/queries.json (prefix bank-eval6):
  P  = production list: data/bank/rerank_final.parquet, bank.answer.display(rows, d1_only=True)['similar'][:5].
  D  = candidates ranked by P(good); drop P(template) > threshold and P(good) < floor; first 5.
  DR = the top-20 of D by P(good) (before the thresholds) through the SAME rerank prompt at effort medium (bank/rerank.py, z_rank = position in D) and the SAME T2 prompt
       (D1: grade-3 similar candidate with T2 flag 1 is a template); first 5 of the similar section. No D2.
JUDGING: bank/eval.py judges A (Sonnet) and B (Opus) blind with crops, third pass C if |A-B| >= 2, flags OR; pool = union of the three displayed lists. Primary nDCG@5, good = final >= 2 without flag.
RULES: QUALITY holds if DR - P primary nDCG@5 >= +0.05 with bootstrap CI lower > 0 AND displayed templates of DR <= P.
       CHEAP holds if D's measured preprocessing <= 1 KRW per problem at 1450 AND D - P primary nDCG@5 has CI lower >= -0.05.
Budget caps: judging and DR rerank ${CAP_EVAL6_USD}.

RERANK PROMPT (verbatim):
{rerank.PROMPT}

T2 PROMPT (verbatim):
{imp.load_frozen_t2()}

DNA EXTRACTION PROMPT (verbatim):
{PROMPT}
"""
    FROZEN.write_text(body, encoding="utf-8")
    print("frozen", stamp)


def eval6_queries() -> list[str]:
    return json.loads((EVAL6 / "queries.json").read_text(encoding="utf-8"))["queries"]


def setup_eval6_io() -> None:
    from bank import precision_fix as pf
    ev.EVAL = EVAL6
    ev.USAGE = EVAL6 / "usage.jsonl"
    ev.CAP_USD = CAP_EVAL6_USD
    ev.EST_USD.update({"A": 0.0022, "B": 0.0053, "t2": 0.0002})
    pf.T2_CACHE = EVAL6 / "t2_cache.json"
    pf.CAP_USD = CAP_EVAL6_USD


def dr_usd() -> float:
    if not USAGE.exists():
        return 0.0
    return sum(json.loads(x)["usd"] for x in USAGE.read_text(encoding="utf-8").splitlines() if x.strip() and json.loads(x)["stage"].startswith("dr"))


def stage_rank() -> None:
    if not FROZEN.exists():
        sys.exit("freeze first")
    from bank import answer
    from bank import precision_fix as pf
    setup_eval6_io()
    EVAL6.mkdir(exist_ok=True)
    qs = eval6_queries()
    sp = Space()
    mg, mt = load_models()
    thr = fitted()["thresholds"]
    text, _ = rerank.load_inputs(None)
    rf = pl.read_parquet(BANK / "rerank_final.parquet")
    P = {q: [x["cid"] for x in answer.display(g.to_dicts(), d1_only=True)["similar"]][:SHOW] for (q,), g in rf.filter(pl.col("qid").is_in(qs)).group_by("qid")}
    D, D20, zrank, ntop = {}, {}, {}, {}
    for q in qs:
        if q not in sp.row:
            print("no DNA for", q)
            continue
        allow = sp.allowed(q)
        sc = sp.channel_scores(q)
        zs = np.where(allow, sc["z"], -9)
        order_z = np.argsort(-zs)
        zrank[q] = {sp.ids[j]: r + 1 for r, j in enumerate(order_z[:2000])}
        union = sorted({int(j) for c in CAND_CHANNELS for j in np.argsort(-np.where(allow, sc[c], -9))[:CAND_TOP]})
        cids = [sp.ids[j] for j in union]
        f = sp.features([q] * len(cids), cids)
        X = f.select(FEATS).to_numpy()
        pg, pt = predict(mg, X), predict(mt, X)
        o = np.argsort(-pg)
        D20[q] = [cids[k] for k in o[:20]]
        D[q] = [cids[k] for k in o if pt[k] <= thr["hide_template_above"] and pg[k] >= thr["no_analog_below"]][:SHOW]
        ntop[q] = {"n_candidates": len(cids), "max_p_good": float(pg.max())}
    # DR: rerank D20 with the production prompt (batch, effort medium), then T2 on the similar section
    cl = client()
    reqs, raw_path = {}, DNA / "dr_rerank_raw.jsonl"
    have = {r["key"]: r for r in read_raw(raw_path) if r.get("stop") != "max_tokens" and rerank.parse_response(r["text"], len(D20.get(r["key"], []))) is not None}
    for rnd in range(3):
        todo = [q for q in D20 if q not in have]
        if not todo:
            break
        proj = ev.spent_usd() + dr_usd() + len(todo) * 0.0012
        if proj > CAP_EVAL6_USD:
            sys.exit(f"projected {proj:.2f} above cap")
        reqs = {q: rerank.request(q, rerank.build_prompt(text[q], [text[c] for c in D20[q]]))["params"] for q in todo}
        res = run_batches(cl, reqs, f"dr_rerank-r{rnd + 1}", "dr_rerank")
        append_raw(raw_path, res)
        for q, r in res.items():
            if r["stop"] != "max_tokens" and rerank.parse_response(r["text"], len(D20[q])) is not None:
                have[q] = {"key": q} | r
    rows = {}
    for q, r in have.items():
        idea, got = rerank.parse_response(r["text"], len(D20[q]))
        rows[q] = rerank.order_candidates([{"cid": c, "z_rank": i + 1, "grade": got[i + 1][0], "template": got[i + 1][1]} for i, c in enumerate(D20[q])])
    sim = {q: [r["cid"] for r in rs if r["grade"] >= 2 and not r["template"]] for q, rs in rows.items()}
    cache = pf.ensure_t2(sim, text, "dr_t2")
    DR, tmpl_dr = {}, {}
    for q, rs in rows.items():
        flagged = {r["cid"] for r in rs if r["cid"] in set(sim[q]) and r["grade"] == 3 and cache.get(f"{q}|{r['cid']}")}
        DR[q] = pf.display_list(sim[q], flagged)
        tmpl_dr[q] = len(flagged)
    lists = {"P": {q: P.get(q, []) for q in qs}, "D": {q: D.get(q, []) for q in qs}, "DR": {q: DR.get(q, []) for q in qs}}
    (EVAL6 / "rankings.json").write_text(json.dumps(lists, ensure_ascii=False), encoding="utf-8")
    (EVAL6 / "detail.json").write_text(json.dumps({"D20": D20, "zrank": {q: {c: z for c, z in v.items() if c in set(lists["D"][q]) | set(lists["DR"][q]) | set(lists["P"][q])} for q, v in zrank.items()},
                                                   "dr_rows": rows, "n_cand": ntop, "dr_flagged": tmpl_dr}, ensure_ascii=False), encoding="utf-8")
    print("ranked", {s: sum(len(v) for v in l.values()) for s, l in lists.items()}, "queries without DR", len(qs) - len(DR), "usd", round(ev.spent_usd() + dr_usd(), 3))


def stage_judge() -> None:
    setup_eval6_io()
    lists = json.loads((EVAL6 / "rankings.json").read_text(encoding="utf-8"))
    pairs = ev.pairs_of(lists)
    spent = ev.spent_usd() + dr_usd()
    proj = spent + len(pairs) * 0.0085
    print(f"pairs {len(pairs)}, spent {spent:.3f}, projected {proj:.2f} (cap {CAP_EVAL6_USD})", flush=True)
    if proj > CAP_EVAL6_USD:
        sys.exit("projected judging cost above the cap: stop and report")
    ev.CAP_USD = CAP_EVAL6_USD - dr_usd()
    ev.judge_pairs(ev.client(), pairs, POOL, ev.load_all()["text"])
    print("judged; spent", round(ev.spent_usd() + dr_usd(), 3))


def boot_ci(x: np.ndarray, n: int = 10000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [round(float(np.quantile(m, 0.025)), 3), round(float(np.quantile(m, 0.975)), 3)]


def stage_report() -> None:
    from bank import precision_fix as pf
    setup_eval6_io()
    qs = eval6_queries()
    lists = json.loads((EVAL6 / "rankings.json").read_text(encoding="utf-8"))
    detail = json.loads((EVAL6 / "detail.json").read_text(encoding="utf-8"))
    d = ev.load_all()
    pairs = ev.pairs_of(lists)
    J = pf.judged_lookup(pairs, [EVAL6 / "judg" / POOL])
    assert len(J) == len(pairs), f"unjudged pairs left: {len(pairs) - len(J)}"
    jf = ev.judgment_frame([POOL], pairs)
    geo = [q for q in qs if d["sem"][q] in ev.GEOMETRY]
    oth = [q for q in qs if d["sem"][q] not in ev.GEOMETRY]
    cat = {k: pf.category(v["final"], v["y_or"]) for k, v in J.items()}
    out: dict = {"n_queries": len(qs), "pairs_judged": len(J)}
    for star, base in (("DR", "P"), ("D", "P"), ("DR", "D")):
        s = ev.summarise(jf, lists, qs, star=star, base=base)
        out[f"ndcg_{star}_minus_{base}"] = {"delta": s["delta"], "systems": s["systems"][star] | {}, "base": s["systems"][base]}
        for name, grp in (("geometry_heavy", geo), ("others", oth)):
            out[f"ndcg_{star}_minus_{base}"][name] = ev.summarise(jf, lists, grp, star=star, base=base)["delta"]
    sysd = {}
    for s in ("P", "D", "DR"):
        shown = [(q, c) for q in qs for c in lists[s][q]]
        cs = Counter(cat[k] for k in shown)
        per_q = np.array([sum(cat[(q, c)] == "good" for c in lists[s][q]) for q in qs], float)
        zr = [detail["zrank"].get(q, {}).get(c, 9999) for q, c in shown]
        good_out = sum(1 for (q, c), z in zip(shown, zr) if cat[(q, c)] == "good" and z > 20)
        sysd[s] = {"shown": len(shown), "good": cs["good"], "template": cs["template"], "wrong": cs["wrong"],
                   "good_share": round(cs["good"] / max(len(shown), 1), 3), "good_per_query": round(float(per_q.mean()), 3), "good_per_query_ci": boot_ci(per_q),
                   "template_per_query_ci": boot_ci(np.array([sum(cat[(q, c)] == "template" for c in lists[s][q]) for q in qs], float)),
                   "wrong_per_query_ci": boot_ci(np.array([sum(cat[(q, c)] == "wrong" for c in lists[s][q]) for q in qs], float)),
                   "good_outside_Ztxt_top20": good_out, "share_of_good_outside_Ztxt_top20": round(good_out / max(cs["good"], 1), 3),
                   "no_analog_rate": round(sum(1 for q in qs if not lists[s][q]) / len(qs), 3)}
    out["systems"] = sysd
    ext = json.loads((RES / "dna_extract.json").read_text(encoding="utf-8"))
    dr_rows = [json.loads(x) for x in USAGE.read_text(encoding="utf-8").splitlines() if x.strip()]
    rr_usd = sum(r["usd"] for r in dr_rows if r["stage"].startswith("dr_rerank")) / len(qs)
    t2_usd = sum(json.loads(x)["usd"] for x in ev.USAGE.read_text(encoding="utf-8").splitlines() if x.strip() and json.loads(x).get("kind") == "t2") / len(qs)
    out["cost"] = {"D_preprocessing_krw_per_problem": ext["krw_per_problem"], "D_note": "one Haiku extraction call per problem; embedding on free Kaggle T4 (0.554 h); lookup is local",
                   "DR_rerank_batch_krw_measured": round(rr_usd * KRW, 3), "DR_t2_list_price_krw_measured": round(t2_usd * KRW, 3),
                   "DR_total_krw_per_problem_with_t2_batch": round(ext["krw_per_problem"] + (rr_usd + t2_usd / 2) * KRW, 3),
                   "spent_usd_judging_and_dr": round(ev.spent_usd() + dr_usd(), 3)}
    q_ = out["ndcg_DR_minus_P"]["delta"]
    c_ = out["ndcg_D_minus_P"]["delta"]
    d_t = sysd["DR"]["template"] <= sysd["P"]["template"]
    out["QUALITY"] = {"delta": q_, "templates_DR": sysd["DR"]["template"], "templates_P": sysd["P"]["template"],
                      "holds": bool(q_["delta"] >= 0.05 and q_["ci_lo"] > 0 and d_t)}
    out["CHEAP"] = {"delta": c_, "D_krw": ext["krw_per_problem"], "holds": bool(ext["krw_per_problem"] <= 1 and c_["ci_lo"] >= -0.05)}
    ex = []
    for q in qs:
        for s in ("D", "DR"):
            if any(cat[(q, c)] == "good" and detail["zrank"].get(q, {}).get(c, 9999) > 20 for c in lists[s][q]):
                ex.append((q, s))
                break
    out["examples"] = []
    for q, s in ex[:3]:
        out["examples"].append({"qid": q, "found_by": s, "query_text": (d["text"].get(q) or "")[:200],
                                "lists": {sy: [{"cid": c, "category": cat[(q, c)], "z_rank": detail["zrank"].get(q, {}).get(c), "text": (d["text"].get(c) or "")[:120]} for c in lists[sy][q]] for sy in ("P", "D", "DR")}})
    (RES / "dna_eval6.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "examples"}, indent=1, ensure_ascii=False, default=float))


# ----------------------------------------------------------------------------- deviation 105: DT = D (frozen) + T2 on its first 10, on eval8 (does not touch the code path of stage_rank)
EVAL8 = BANK / "eval8"
CAP8_USD = 6.5
T2_BLOCK, T2_BLOCKS = 5, 2


def eval8_queries() -> list[str]:
    return json.loads((EVAL8 / "queries.json").read_text(encoding="utf-8"))["queries"]


def stage_e8queries() -> None:
    from bank.reserved import reserved_workbooks
    f = EVAL8 / "queries.json"
    if f.exists():
        sys.exit("queries.json exists: the list is fixed")
    d = ev.load_all()
    items = pl.read_parquet(BANK / "items.parquet")
    res = reserved_workbooks(items["workbookId"].to_list())
    wb = dict(items.select("id", "workbookId").iter_rows())
    have_dna = set(pl.read_parquet(DNA / "dna.parquet")["id"].to_list())
    usable = {i for i in set(d["rr"]["qid"].unique().to_list()) & have_dna
              if len(d["text"].get(i) or "") >= ev.MIN_CHARS and (BANK / "crops" / f"{i}.webp").exists() and wb.get(i) not in res}
    old = eval_ids()
    qs = ev.choose_queries(d["sem"], usable - old, 80, "bank-eval8")
    per = {s: sum(d["sem"][q] == s for q in qs) for s in ev.SEMESTERS}
    EVAL8.mkdir(exist_ok=True)
    f.write_text(json.dumps({"rule": "deviation 105: bank/eval.choose_queries, prefix bank-eval8, n=80, even across semesters, not in reserved workbooks, excludes eval, eval2, eval3, eval4, "
                             "teacher-review and eval6; has a DNA record; chosen before any DT output", "per_semester": per, "n_excluded": len(old),
                             "overlap_with_excluded": sorted(set(qs) & old), "queries": qs}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(len(qs), per, "overlap", sorted(set(qs) & old))


def dt_usd() -> float:
    if not USAGE.exists():
        return 0.0
    return sum(json.loads(x)["usd"] for x in USAGE.read_text(encoding="utf-8").splitlines() if x.strip() and json.loads(x)["stage"].startswith("dt_"))


def setup_eval8_io() -> None:
    ev.EVAL = EVAL8
    ev.USAGE = EVAL8 / "usage.jsonl"
    ev.CAP_USD = CAP8_USD
    ev.EST_USD.update({"A": 0.0023, "B": 0.0056})


def stage_e8rank() -> None:
    from bank import answer
    from bank import improve as imp
    setup_eval8_io()
    qs = eval8_queries()
    sp = Space()
    mg, mt = load_models()
    thr = fitted()["thresholds"]
    text, _ = rerank.load_inputs(None)
    rf = pl.read_parquet(BANK / "rerank_final.parquet")
    P = {q: [x["cid"] for x in answer.display(g.to_dicts(), d1_only=True)["similar"]][:SHOW] for (q,), g in rf.filter(pl.col("qid").is_in(qs)).group_by("qid")}
    Dfull, zrank = {}, {}
    for q in qs:  # same computation as stage_rank, kept there unchanged
        allow = sp.allowed(q)
        sc = sp.channel_scores(q)
        zs = np.where(allow, sc["z"], -9)
        zrank[q] = {sp.ids[j]: r + 1 for r, j in enumerate(np.argsort(-zs)[:2000])}
        union = sorted({int(j) for c in CAND_CHANNELS for j in np.argsort(-np.where(allow, sc[c], -9))[:CAND_TOP]})
        cids = [sp.ids[j] for j in union]
        X = sp.features([q] * len(cids), cids).select(FEATS).to_numpy()
        pg, pt = predict(mg, X), predict(mt, X)
        Dfull[q] = [cids[k] for k in np.argsort(-pg) if pt[k] <= thr["hide_template_above"] and pg[k] >= thr["no_analog_below"]]
    template = imp.load_frozen_t2()
    blocks = {f"{q}_{b}": (q, Dfull[q][b * T2_BLOCK:(b + 1) * T2_BLOCK]) for q in qs for b in range(T2_BLOCKS) if Dfull[q][b * T2_BLOCK:(b + 1) * T2_BLOCK]}
    cl = client()
    raw_path = DNA / "dt_t2_raw.jsonl"
    flags = {}
    for r in read_raw(raw_path):
        if r["key"] in blocks and r.get("stop") != "max_tokens":
            f = imp.parse_t2(r["text"], len(blocks[r["key"]][1]))
            if f:
                flags[r["key"]] = f
    for rnd in range(imp.T2_TRIES):
        todo = [k for k in blocks if k not in flags]
        if not todo:
            break
        reqs = {k: {"model": MODEL, "max_tokens": imp.T2_MAX_TOKENS, "thinking": {"type": "disabled"}, "output_config": {"effort": "low"},
                    "messages": [{"role": "user", "content": imp.t2_prompt(text[blocks[k][0]], [text[c] for c in blocks[k][1]], template)}]} for k in todo}
        res = run_batches(cl, reqs, f"dt_t2-r{rnd + 1}", "dt_t2")
        append_raw(raw_path, res)
        for k, r in res.items():
            f = imp.parse_t2(r["text"], len(blocks[k][1])) if r["stop"] != "max_tokens" else None
            if f:
                flags[k] = f
    flagged = {(blocks[k][0], c) for k, f in flags.items() for c, x in zip(blocks[k][1], f) if x}
    DT = {q: [c for c in Dfull[q][:T2_BLOCK * T2_BLOCKS] if (q, c) not in flagged][:SHOW] for q in qs}
    lists = {"P": {q: P.get(q, []) for q in qs}, "D": {q: Dfull[q][:SHOW] for q in qs}, "DT": DT}
    EVAL8.mkdir(exist_ok=True)
    (EVAL8 / "rankings.json").write_text(json.dumps(lists, ensure_ascii=False), encoding="utf-8")
    shown = {(q, c) for s in lists.values() for q in qs for c in s[q]}
    (EVAL8 / "detail.json").write_text(json.dumps({"zrank": {q: {c: z for c, z in v.items() if (q, c) in shown} for q, v in zrank.items()},
                                                   "t2_blocks": len(blocks), "t2_invalid_blocks": len(blocks) - len(flags), "t2_flagged": len(flagged)}), encoding="utf-8")
    print("ranked", {s: sum(len(v) for v in l.values()) for s, l in lists.items()}, "T2 blocks", len(blocks), "invalid", len(blocks) - len(flags), "flagged", len(flagged), "T2 usd", round(dt_usd(), 4))


def stage_e8judge() -> None:
    setup_eval8_io()
    lists = json.loads((EVAL8 / "rankings.json").read_text(encoding="utf-8"))
    pairs = ev.pairs_of({s: lists[s] for s in ("P", "DT")})
    spent = ev.spent_usd() + dt_usd()
    proj = spent + len(pairs) * 0.0085
    print(f"pairs {len(pairs)} (P and DT only; D alone is not judged), spent {spent:.3f}, projected {proj:.2f} (cap {CAP8_USD})", flush=True)
    if proj > CAP8_USD:
        sys.exit("projected judging cost above the cap: stop and report")
    ev.CAP_USD = CAP8_USD - dt_usd()
    ev.judge_pairs(ev.client(), pairs, POOL, ev.load_all()["text"])
    print("judged; spent", round(ev.spent_usd() + dt_usd(), 3))


def stage_e8report() -> None:
    from bank import precision_fix as pf
    setup_eval8_io()
    qs = eval8_queries()
    lists = json.loads((EVAL8 / "rankings.json").read_text(encoding="utf-8"))
    detail = json.loads((EVAL8 / "detail.json").read_text(encoding="utf-8"))
    L = {s: lists[s] for s in ("P", "DT")}
    d = ev.load_all()
    pairs = ev.pairs_of(L)
    J = pf.judged_lookup(pairs, [EVAL8 / "judg" / POOL])
    assert len(J) == len(pairs), f"unjudged pairs left: {len(pairs) - len(J)}"
    jf = ev.judgment_frame([POOL], pairs)
    geo = [q for q in qs if d["sem"][q] in ev.GEOMETRY]
    oth = [q for q in qs if d["sem"][q] not in ev.GEOMETRY]
    cat = {k: pf.category(v["final"], v["y_or"]) for k, v in J.items()}
    s = ev.summarise(jf, L, qs, star="DT", base="P")
    out: dict = {"n_queries": len(qs), "pairs_judged": len(J), "ndcg_DT_minus_P": s["delta"], "ndcg_primary": {k: s["systems"][k]["ndcg_primary"] for k in L},
                 "geometry_heavy": ev.summarise(jf, L, geo, star="DT", base="P")["delta"] | {"n_queries": len(geo)},
                 "others": ev.summarise(jf, L, oth, star="DT", base="P")["delta"] | {"n_queries": len(oth)}}
    sysd = {}
    for sy in L:
        shown = [(q, c) for q in qs for c in L[sy][q]]
        cs = Counter(cat[k] for k in shown)
        cnt = lambda name: np.array([sum(cat[(q, c)] == name for c in L[sy][q]) for q in qs], float)
        good_out = sum(1 for q, c in shown if cat[(q, c)] == "good" and detail["zrank"].get(q, {}).get(c, 9999) > 20)
        sysd[sy] = {"shown": len(shown), "good": cs["good"], "template": cs["template"], "wrong": cs["wrong"], "good_share": round(cs["good"] / max(len(shown), 1), 3),
                    "good_per_query": round(float(cnt("good").mean()), 3), "good_per_query_ci": boot_ci(cnt("good")),
                    "template_per_query_ci": boot_ci(cnt("template")), "wrong_per_query_ci": boot_ci(cnt("wrong")),
                    "good_outside_Ztxt_top20": good_out, "no_analog_rate": round(sum(1 for q in qs if not L[sy][q]) / len(qs), 3)}
    out["systems"] = sysd
    ext = json.loads((RES / "dna_extract.json").read_text(encoding="utf-8"))
    t2_krw = dt_usd() / len(qs) * KRW
    out["cost"] = {"D_extraction_krw": ext["krw_per_problem"], "T2_batch_krw_measured_per_query": round(t2_krw, 4), "DT_total_krw_per_problem": round(ext["krw_per_problem"] + t2_krw, 4),
                   "t2_blocks": detail["t2_blocks"], "t2_invalid_blocks": detail["t2_invalid_blocks"], "t2_flagged": detail["t2_flagged"],
                   "spent_usd_total": round(ev.spent_usd() + dt_usd(), 3)}
    out["CHEAP"] = {"cost_ok": bool(out["cost"]["DT_total_krw_per_problem"] <= 1), "ci_ok": bool(s["delta"]["ci_lo"] >= -0.05),
                    "holds": bool(out["cost"]["DT_total_krw_per_problem"] <= 1 and s["delta"]["ci_lo"] >= -0.05)}
    # report-only: difficulty and steps
    dn = pl.read_parquet(DNA / "dna.parquet")
    sem = dict(pl.read_parquet(BANK / "items.parquet").select("id", "majorUnit").iter_rows())
    dn = dn.with_columns(pl.col("id").map_elements(lambda i: sem[i], return_dtype=pl.String).alias("sem"))
    by = {}
    for sm in ev.SEMESTERS:
        g = dn.filter(pl.col("sem") == sm)
        by[sm] = {"n": g.height, "difficulty_mean": round(float(g["difficulty"].mean()), 2), "difficulty_dist": {k: int((g["difficulty"] == k).sum()) for k in range(1, 6)},
                  "steps_mean": round(float(g["steps"].mean()), 2), "steps_median": float(g["steps"].median())}
    dd = dict(dn.select("id", "difficulty").iter_rows())
    diffs = np.array([abs(dd[q] - dd[c]) for q in qs for c in L["P"][q] if q in dd and c in dd], float)
    out["difficulty_steps"] = {"by_semester": by, "P_shown_pairs": int(len(diffs)), "P_mean_abs_difficulty_diff": round(float(diffs.mean()), 3),
                               "P_share_same_difficulty": round(float((diffs == 0).mean()), 3), "P_share_diff_ge2": round(float((diffs >= 2).mean()), 3),
                               "corr_difficulty_steps": round(float(np.corrcoef(dn["difficulty"].to_numpy(), dn["steps"].to_numpy())[0, 1]), 3),
                               "note": "report-only, unvalidated: no human or judge check that DNA difficulty matches real difficulty"}
    (RES / "dna_eval8.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))


# ----------------------------------------------------------------------------- deviation 107: DT on the whole bank, eval9
EVAL9 = BANK / "eval9"
DT_FILE = BANK / "rerank_dt.parquet"
CAP9_USD = 5.0
FLOOR_ROWS = 20  # rows kept per query: top-20 by P(good) plus the first 10 of the thresholded list


def all_eval_uuids() -> set[str]:
    from bank.build_teacher import UUID
    from bank.precision_fix import teacher_ids
    out = set(teacher_ids())
    for p in BANK.glob("eval*/queries.json"):
        out |= set(UUID.findall(p.read_text(encoding="utf-8")))
    return out


def stage_e9queries() -> None:
    from bank.reserved import reserved_workbooks
    f = EVAL9 / "queries.json"
    if f.exists():
        sys.exit("queries.json exists: the list is fixed")
    d = ev.load_all()
    items = pl.read_parquet(BANK / "items.parquet")
    res = reserved_workbooks(items["workbookId"].to_list())
    wb = dict(items.select("id", "workbookId").iter_rows())
    have_dna = set(pl.read_parquet(DNA / "dna.parquet")["id"].to_list())
    usable = {i for i in set(d["rr"]["qid"].unique().to_list()) & have_dna
              if len(d["text"].get(i) or "") >= ev.MIN_CHARS and (BANK / "crops" / f"{i}.webp").exists() and wb.get(i) not in res}
    old = all_eval_uuids() | eval_ids()
    qs = ev.choose_queries(d["sem"], usable - old, 80, "bank-eval9")
    per = {s: sum(d["sem"][q] == s for q in qs) for s in ev.SEMESTERS}
    EVAL9.mkdir(exist_ok=True)
    f.write_text(json.dumps({"rule": "deviation 107: bank/eval.choose_queries, prefix bank-eval9, n=80, even across semesters, not in reserved workbooks, excludes every uuid in "
                             "data/bank/eval*/queries.json (incl. eval5, eval6, eval7, eval8) and teacher-review; has a DNA record; saved before ranking",
                             "per_semester": per, "n_excluded": len(old), "overlap_with_excluded": sorted(set(qs) & old), "queries": qs}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(len(qs), per, "overlap", sorted(set(qs) & old))


def stage_dtfull() -> None:
    """D (frozen weights, thresholds, candidate rule; identical to stage_rank / stage_e8rank) for every problem with a DNA record, the frozen T2 in
    2 blocks of 5 per problem by Batch (eval9 queries submitted first), then rerank_dt.parquet and data/bank/eval9/rankings.json."""
    if DT_FILE.exists() or (DNA / "dtfull_t2_raw.jsonl").exists() or (DNA / "dtfull_batches.jsonl").exists():
        raise FileExistsError("Existing DT artifacts: do not resubmit paid batches; reuse them for e9judge/e9report or inspect the saved batch log.")
    from bank import answer
    from bank import improve as imp
    sp = Space()
    mg, mt = load_models()
    thr = fitted()["thresholds"]
    text, _ = rerank.load_inputs(None)
    rf = pl.read_parquet(BANK / "rerank_final.parquet")
    cl = client()
    n = len(sp.ids)
    elig = Eligibility(sp)
    q9 = eval9_queries()
    order = q9 + [q for q in sp.ids if q not in set(q9)]
    template = imp.load_frozen_t2()
    state: dict[str, dict] = {}
    blocks: dict[str, tuple[str, list[str]]] = {}
    batches: dict[str, list[str]] = {}

    def d_for(chunk: list[str]) -> None:
        rows = np.array([sp.row[q] for q in chunk])
        S = {f: sp.E[f][rows] @ sp.E[f].T for f in FIELDS}
        S["z"] = np.asarray(sp.Zq[rows]) @ np.asarray(sp.Zd).T
        for i, q in enumerate(chunk):
            k = rows[i]
            allow = elig.mask(int(k))
            sc = {c: np.where(allow, s[i], -9) for c, s in S.items()}
            union = sorted({int(j) for c in CAND_CHANNELS for j in np.argpartition(-sc[c], CAND_TOP)[:CAND_TOP]})
            cids = [sp.ids[j] for j in union]
            X = sp.features([q] * len(cids), cids).select(FEATS).to_numpy()
            pg, pt = predict(mg, X), predict(mt, X)
            o = np.argsort(-pg)
            keep = [int(x) for x in o if pt[x] <= thr["hide_template_above"] and pg[x] >= thr["no_analog_below"]]
            top20 = [int(x) for x in o[:FLOOR_ROWS]]
            need = sorted(set(top20) | set(keep[:10]))
            zr = {int(j): r + 1 for r, j in enumerate(np.argsort(-sc["z"])[:3000])}
            state[q] = {"thr": [cids[x] for x in keep], "rows": [(cids[x], float(pg[x]), float(pt[x]), zr.get(union[x], 9999)) for x in need]}
            for b in range(T2_BLOCKS):
                blk = state[q]["thr"][b * T2_BLOCK:(b + 1) * T2_BLOCK]
                if blk:
                    blocks[f"{q}_{b}"] = (q, blk)

    def submit(keys: list[str], tag: str) -> str:
        reqs = [{"custom_id": k, "params": {"model": MODEL, "max_tokens": imp.T2_MAX_TOKENS, "thinking": {"type": "disabled"}, "output_config": {"effort": "low"},
                                            "messages": [{"role": "user", "content": imp.t2_prompt(text[blocks[k][0]], [text[c] for c in blocks[k][1]], template)}]}} for k in keys]
        journal = DNA / "dtfull_batches.jsonl"
        ev.record_batch_event(journal, {"state": "intent", "stage": tag, "keys": keys})
        b = cl.messages.batches.create(requests=reqs)
        ev.record_batch_event(journal, {"state": "submitted", "stage": tag, "batch": b.id, "keys": keys})
        batches[b.id] = keys
        print(f"[{tag}] batch {b.id} {len(keys)} blocks", flush=True)
        return b.id

    flags: dict[str, list[int]] = {}

    def collect(bid: str, tag: str) -> None:
        while (s := cl.messages.batches.retrieve(bid)).processing_status != "ended":
            time.sleep(POLL_S)
        res = ingest_batch(cl, bid, {}, tag, "dt_t2")
        append_raw(DNA / "dtfull_t2_raw.jsonl", res)
        ev.record_batch_event(DNA / "dtfull_batches.jsonl", {"state": "collected", "stage": tag, "batch": bid, "returned": len(res)})
        for k, r in res.items():
            f = imp.parse_t2(r["text"], len(blocks[k][1])) if r["stop"] != "max_tokens" else None
            if f:
                flags[k] = f

    def finish(keys_filter) -> None:
        for rnd in range(imp.T2_TRIES):
            todo = [k for k in blocks if keys_filter(k) and k not in flags]
            if not todo or dt_usd() > CAP9_USD - 0.1:
                break
            for i in range(0, len(todo), MAX_REQ):
                collect(submit(todo[i:i + MAX_REQ], f"dt_full-fix{rnd + 1}"), f"dt_full-fix{rnd + 1}")

    # eval9 first
    d_for(q9)
    rest = [q for q in order if q not in set(q9)]
    pending = []
    for i in range(0, len(rest), 64):
        d_for(rest[i:i + 64])
        if i % 1024 == 0:
            print("D computed", i + 64, "of", len(rest), flush=True)
    proj = dt_usd() + 0.00022 * len(blocks)
    print(f"blocks {len(blocks)}, projected T2 cost ${proj:.2f} (cap {CAP9_USD})", flush=True)
    if proj > CAP9_USD:
        sys.exit("projected T2 cost above cap: stop")
    first = submit([k for k in blocks if k.rsplit("_", 1)[0] in set(q9)], "dt_full-eval9")
    restk = [k for k in blocks if k.split("_")[0] not in set(q9)]
    ids = []
    for i in range(0, len(restk), MAX_REQ):
        ids.append(submit(restk[i:i + MAX_REQ], "dt_full-rest"))
    collect(first, "dt_full-eval9")
    finish(lambda k: k.split("_")[0] in set(q9))
    def dt_list(q: str) -> list[str]:
        fl = {c for b in range(T2_BLOCKS) for c, x in zip(blocks.get(f"{q}_{b}", (q, []))[1], flags.get(f"{q}_{b}", [])) if x}
        return [c for c in state[q]["thr"][:T2_BLOCK * T2_BLOCKS] if c not in fl][:SHOW]
    P = {q: [x["cid"] for x in answer.display(g.to_dicts(), d1_only=True)["similar"]][:SHOW] for (q,), g in rf.filter(pl.col("qid").is_in(q9)).group_by("qid")}
    EVAL9.mkdir(exist_ok=True)
    (EVAL9 / "rankings.json").write_text(json.dumps({"P": {q: P.get(q, []) for q in q9}, "DT": {q: dt_list(q) for q in q9}}, ensure_ascii=False), encoding="utf-8")
    print("eval9 rankings written; T2 usd so far", round(dt_usd(), 4), flush=True)
    # the rest, in batches of MAX_REQ
    for bid in ids:
        collect(bid, "dt_full-rest")
    finish(lambda k: True)
    # parquet
    rows = []
    for q in sp.ids:
        st = state[q]
        shown = set(dt_list_all(q, st, blocks, flags))
        t2flag = {c for b in range(T2_BLOCKS) for c, x in zip(blocks.get(f"{q}_{b}", (q, []))[1], flags.get(f"{q}_{b}", [])) if x}
        thr_set = set(st["thr"][:T2_BLOCK * T2_BLOCKS])
        recs = []
        for c, pg, pt, zr in st["rows"]:
            if c in thr_set:
                tm, gr = int(c in t2flag), 2
            elif pt > thr["hide_template_above"]:
                tm, gr = 1, 2
            elif pg < thr["no_analog_below"]:
                tm, gr = 0, 0
            else:
                tm, gr = 0, 0  # thresholded but beyond the first 10: not shown, not a template
            recs.append({"qid": q, "idea": "", "cid": c, "z_rank": 0, "ztxt_rank": int(zr), "grade": gr, "template": tm, "t2": int(c in t2flag), "weak": 0, "p_good": pg, "p_template": pt})
        recs.sort(key=lambda r: -r["p_good"])
        recs = [r | {"z_rank": i + 1} for i, r in enumerate(recs)]  # z_rank = position by P(good): answer.display orders by it (z_rank here is NOT the Z_txt rank)
        recs.sort(key=lambda r: (r["template"], r["grade"] == 0, -r["p_good"]))
        for i, r in enumerate(recs):
            rows.append(r | {"new_rank": i + 1})
    dn = dict(pl.read_parquet(DNA / "dna.parquet").select("id", "move").iter_rows())
    df = pl.DataFrame(rows).with_columns(pl.col("qid").map_elements(lambda q: dn.get(q, ""), return_dtype=pl.String).alias("idea"))
    df = df.select("qid", "idea", "cid", "z_rank", "grade", "template", "new_rank", "t2", "weak", "p_good", "p_template", "ztxt_rank")
    df.write_parquet(DT_FILE)
    inv = [k for k in blocks if k not in flags]
    cost = dt_usd()
    ext = json.loads((RES / "dna_extract.json").read_text(encoding="utf-8"))
    rep = {"problems": len(sp.ids), "t2_blocks": len(blocks), "invalid_blocks_after_3_tries": len(inv), "flagged_candidates": int(sum(sum(f) for f in flags.values())),
           "t2_usd_total": round(cost, 3), "t2_krw_per_problem_batch": round(cost * KRW / len(sp.ids), 4), "extraction_krw_per_problem": ext["krw_per_problem"],
           "dt_total_krw_per_problem": round(cost * KRW / len(sp.ids) + ext["krw_per_problem"], 4), "rows": df.height}
    (RES / "dna_dtfull.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))


def dt_list_all(q: str, st: dict, blocks: dict, flags: dict) -> list[str]:
    fl = {c for b in range(T2_BLOCKS) for c, x in zip(blocks.get(f"{q}_{b}", (q, []))[1], flags.get(f"{q}_{b}", [])) if x}
    return [c for c in st["thr"][:T2_BLOCK * T2_BLOCKS] if c not in fl][:SHOW]


def eval9_queries() -> list[str]:
    return json.loads((EVAL9 / "queries.json").read_text(encoding="utf-8"))["queries"]


def setup_eval9_io() -> None:
    ev.EVAL = EVAL9
    ev.USAGE = EVAL9 / "usage.jsonl"
    ev.CAP_USD = CAP9_USD
    ev.EST_USD.update({"A": 0.0023, "B": 0.0056})


def d_threshold_lists(qs: list[str]) -> dict[str, list[str]]:
    """D's thresholded candidate list (frozen weights, thresholds and candidate rule; same computation as stage_e8rank) for the given queries."""
    sp = Space()
    mg, mt = load_models()
    thr = fitted()["thresholds"]
    out = {}
    elig = Eligibility(sp)
    for q in qs:
        allow = elig.mask(sp.row[q])
        sc = sp.channel_scores(q)
        union = sorted({int(j) for c in CAND_CHANNELS for j in np.argsort(-np.where(allow, sc[c], -9))[:CAND_TOP]})
        cids = [sp.ids[j] for j in union]
        X = sp.features([q] * len(cids), cids).select(FEATS).to_numpy()
        pg, pt = predict(mg, X), predict(mt, X)
        out[q] = [cids[k] for k in np.argsort(-pg) if pt[k] <= thr["hide_template_above"] and pg[k] >= thr["no_analog_below"]]
    return out


def t2_flags_from_raw(raw_path: Path, blocks: dict[str, list[str]]) -> dict[str, list[int]]:
    from bank import improve as imp
    got = {}
    for r in read_raw(raw_path):
        if r["key"] in blocks and r.get("stop") != "max_tokens":
            f = imp.parse_t2(r["text"], len(blocks[r["key"]]))
            if f:
                got[r["key"]] = f
    return got


def hybrid_list(p: list[str], dt: list[str], n: int = SHOW) -> list[str]:
    """H: P's list, then DT's results not already in it, up to n."""
    return (p + [c for c in dt if c not in set(p)])[:n]


def stage_e9judge() -> None:
    """Pool = P, DT and H of eval9 (H needs DT results beyond DT's top 5 when they overlap P); D's list is judged afterwards, only if the cap allows."""
    setup_eval9_io()
    qs = eval9_queries()
    base = json.loads((EVAL9 / "rankings.json").read_text(encoding="utf-8"))
    thr_lists = d_threshold_lists(qs)
    blocks = {f"{q}_{b}": thr_lists[q][b * T2_BLOCK:(b + 1) * T2_BLOCK] for q in qs for b in range(T2_BLOCKS) if thr_lists[q][b * T2_BLOCK:(b + 1) * T2_BLOCK]}
    flags = t2_flags_from_raw(DNA / "dtfull_t2_raw.jsonl", blocks)
    # Lazy imports in T2 parsing configure bank.eval for eval2; restore this experiment before any budget check or API call.
    setup_eval9_io()
    fl = {(k.rsplit("_", 1)[0], c) for k, f in flags.items() for c, x in zip(blocks[k], f) if x}
    dt10 = {q: [c for c in thr_lists[q][:T2_BLOCK * T2_BLOCKS] if (q, c) not in fl] for q in qs}
    assert all(dt10[q][:SHOW] == base["DT"][q] for q in qs), "recomputed DT differs from dtfull's eval9 DT"
    lists = {"P": base["P"], "DT": base["DT"], "H": {q: hybrid_list(base["P"][q], dt10[q]) for q in qs}, "D": {q: thr_lists[q][:SHOW] for q in qs}}
    (EVAL9 / "rankings_all.json").write_text(json.dumps(lists, ensure_ascii=False), encoding="utf-8")
    text = ev.load_all()["text"]
    pairs = ev.pairs_of({s: lists[s] for s in ("P", "DT", "H")})
    print(f"pool 1 (P, DT, H): {len(pairs)} pairs, projected {ev.spent_usd() + len(pairs) * 0.0083:.2f} (cap {CAP9_USD})", flush=True)
    if ev.spent_usd() + len(pairs) * 0.0083 > CAP9_USD:
        sys.exit("projected judging cost above the cap: stop and report")
    cl = ev.client()
    ev.judge_pairs(cl, pairs, POOL, text)
    print("pool 1 judged; spent", round(ev.spent_usd(), 3), flush=True)
    extra = [p for p in ev.pairs_of({"D": lists["D"]}) if p not in set(pairs)]
    proj = ev.spent_usd() + len(extra) * 0.0083
    print(f"pool 2 (D after P, DT, H): {len(extra)} new pairs, projected {proj:.2f}", flush=True)
    if proj <= CAP9_USD:
        ev.judge_pairs(cl, extra, POOL, text)
        (EVAL9 / "d_judged.txt").write_text("D judged AFTER P, DT and H", encoding="utf-8")
        print("pool 2 judged; spent", round(ev.spent_usd(), 3), flush=True)
    else:
        print("D not judged: budget", flush=True)


def _judged_set(evdir: Path, qs: list[str], fname: str = "rankings.json") -> tuple[dict, dict, pl.DataFrame]:
    from bank import precision_fix as pf
    ev.EVAL = evdir
    lists = json.loads((evdir / fname).read_text(encoding="utf-8"))
    names = [s for s in ("P", "DT", "H", "D") if s in lists]
    L = {s: lists[s] for s in names}
    pairs = []
    for s in names:
        pairs += ev.pairs_of({s: L[s]})
    pairs = sorted(set(pairs))
    J = pf.judged_lookup(pairs, [evdir / "judg" / POOL])
    if len(J) < len(pairs):
        miss = {(q, c) for _, q, c in pairs} - set(J)
        L = {s: v for s, v in L.items() if not any((q, c) in miss for q in qs for c in v[q])}  # a system with unjudged results is left out
        pairs = [p for p in pairs if (p[1], p[2]) in J]
    cat = {k: pf.category(v["final"], v["y_or"]) for k, v in J.items()}
    return L, cat, ev.judgment_frame([POOL], pairs)


def stage_e9report() -> None:
    qs8, qs9 = eval8_queries(), eval9_queries()
    d = ev.load_all()
    nbr = {(q, c): r for q, c, r in pl.read_parquet(BANK / "nbrs_Z_txt.parquet").filter(pl.col("qid").is_in(qs8 + qs9)).select("qid", "cid", "rank").iter_rows()}
    z9 = lambda q, c: nbr.get((q, c), 9999)  # production's eligible Z_txt neighbour rank (top-50); beyond it counts as outside the top 20
    L9, cat9, jf9 = _judged_set(EVAL9, qs9, "rankings_all.json")
    # eval8 (P, DT only) for the pooled P-vs-DT line
    ev.EVAL = EVAL8
    L8, cat8, jf8 = _judged_set(EVAL8, qs8)
    out: dict = {}

    def block(qs, L, cat, jf, zf, star, base):
        s = ev.summarise(jf, L, qs, star=star, base=base)
        geo = [q for q in qs if d["sem"][q] in ev.GEOMETRY]
        oth = [q for q in qs if d["sem"][q] not in ev.GEOMETRY]
        r = {"n_queries": len(qs), "ndcg_primary": {k: s["systems"][k]["ndcg_primary"] for k in (star, base)}, "diff": s["delta"],
             "geometry_heavy": ev.summarise(jf, L, geo, star=star, base=base)["delta"] | {"n_queries": len(geo)},
             "others": ev.summarise(jf, L, oth, star=star, base=base)["delta"] | {"n_queries": len(oth)}}
        sysd = {}
        for sy in (star, base):
            shown = [(q, c) for q in qs for c in L[sy][q]]
            cs = Counter(cat[k] for k in shown)
            cnt = lambda nm: np.array([sum(cat[(q, c)] == nm for c in L[sy][q]) for q in qs], float)
            sysd[sy] = {"shown": len(shown), "good": cs["good"], "template": cs["template"], "wrong": cs["wrong"], "good_share": round(cs["good"] / max(len(shown), 1), 3),
                        "good_per_query": round(float(cnt("good").mean()), 3), "good_per_query_ci": boot_ci(cnt("good")), "template_per_query_ci": boot_ci(cnt("template")),
                        "wrong_per_query_ci": boot_ci(cnt("wrong")), "mean_list_length": round(len(shown) / len(qs), 2),
                        "good_outside_Ztxt_top20": sum(1 for q, c in shown if cat[(q, c)] == "good" and zf(q, c) > 20),
                        "no_analog_rate": round(sum(1 for q in qs if not L[sy][q]) / len(qs), 3)}
        r["systems"] = sysd
        return r

    out["eval9_DT_vs_P"] = block(qs9, L9, cat9, jf9, z9, "DT", "P")
    short = [q for q in qs9 if len(L9["P"][q]) < SHOW]
    full5 = [q for q in qs9 if len(L9["P"][q]) >= SHOW]
    out["a_split_by_P_length"] = {"P_shows_fewer_than_5": {"n": len(short), "diff": ev.summarise(jf9, L9, short, star="DT", base="P")["delta"] if short else None},
                                  "P_shows_5": {"n": len(full5), "diff": ev.summarise(jf9, L9, full5, star="DT", base="P")["delta"]}}
    Lt = {s: {q: L9[s][q][:min(len(L9["P"][q]), len(L9["DT"][q]))] for q in qs9} for s in ("P", "DT")}
    out["b_equal_length"] = {"diff": ev.summarise(jf9, Lt, qs9, star="DT", base="P")["delta"], "lengths": {s: round(sum(len(v) for v in Lt[s].values()) / len(qs9), 2) for s in Lt}}
    if "H" in L9:
        out["c_HYBRID"] = block(qs9, L9, cat9, jf9, z9, "H", "P")
        h = out["c_HYBRID"]
        out["c_HYBRID"]["claim"] = {"ci_lower_gt_0": bool(h["diff"]["ci_lo"] > 0),
                                    "good_share_not_lower_than_P_by_more_than_0.03": bool(h["systems"]["H"]["good_share"] >= h["systems"]["P"]["good_share"] - 0.03)}
        out["c_HYBRID"]["claim"]["holds"] = all(out["c_HYBRID"]["claim"].values())
    if "D" in L9:
        out["d_D_vs_P"] = block(qs9, L9, cat9, jf9, z9, "D", "P")
        out["d_DT_vs_D"] = ev.summarise(jf9, L9, qs9, star="DT", base="D")["delta"]
        out["d_note"] = (EVAL9 / "d_judged.txt").read_text(encoding="utf-8") if (EVAL9 / "d_judged.txt").exists() else "D not judged"
    out["eval8_as_run_NOT_like_for_like"] = block(qs8, L8, cat8, jf8, z9, "DT", "P") | {"note": "old unfiltered DT (111 of 339 results from the query's workbook); eval8 files untouched; outside-Z_txt-top-20 recomputed on the eligible neighbour rank"}
    out["REPLICATED"] = {"delta": out["eval9_DT_vs_P"]["diff"], "holds": bool(out["eval9_DT_vs_P"]["diff"]["ci_lo"] > 0),
                         "geometry_confirmed": bool(out["eval9_DT_vs_P"]["geometry_heavy"]["ci_lo"] > 0)}
    out["full_bank_cost"] = json.loads((RES / "dna_dtfull.json").read_text(encoding="utf-8"))
    out["spent_usd_eval9_judging"] = round(sum(json.loads(x)["usd"] for x in (EVAL9 / "usage.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()), 3)
    (RES / "dna_eval9.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))


H_FILE = BANK / "rerank_h.parquet"


def stage_hfile() -> None:
    """data/bank/rerank_h.parquet: per problem P's displayed list (rerank_final, D1-only) filled up to 5 with DT's results not already in it (rerank_dt);
    template rows of both kept after the shown ones. Columns of rerank_final plus `src` (P/DT), used by the demo builder only, never displayed."""
    from bank import answer
    rf = pl.read_parquet(BANK / "rerank_final.parquet")
    dt = pl.read_parquet(DT_FILE)
    pidx, didx = answer.build_index(rf), answer.build_index(dt)
    rows = []
    for q in sorted(set(pidx) | set(didx)):
        pr, dr = pidx.get(q, []), didx.get(q, [])
        pshow = [x["cid"] for x in answer.display(pr, d1_only=True)["similar"]][:SHOW] if pr else []
        dshow = [x["cid"] for x in answer.display(dr, d1_only=True)["similar"]] if dr else []
        shown = hybrid_list(pshow, dshow)
        by_p = {r["cid"]: r for r in pr}
        by_d = {r["cid"]: r for r in dr}
        idea = (pr[0]["idea"] if pr else "") or (dr[0]["idea"] if dr else "")
        recs = []
        for c in shown:
            if c in by_p and c in pshow:
                r, src = by_p[c], "P"
                recs.append({"qid": q, "idea": idea, "cid": c, "z_rank": r["z_rank"], "grade": r["grade"], "template": 0, "t2": int(r.get("t2", 0)), "weak": 0, "src": src})
            else:
                r = by_d[c]
                recs.append({"qid": q, "idea": idea, "cid": c, "z_rank": r["z_rank"], "grade": 2, "template": 0, "t2": 0, "weak": 0, "src": "DT"})
        seen = set(shown)
        for src, byc in (("P", by_p), ("DT", by_d)):
            for c, r in byc.items():
                if r["template"] and c not in seen and len([x for x in recs if x["template"]]) < 10:
                    seen.add(c)
                    recs.append({"qid": q, "idea": idea, "cid": c, "z_rank": r["z_rank"], "grade": r["grade"], "template": 1, "t2": int(r.get("t2", 0)), "weak": 0, "src": src})
        rows += [r | {"new_rank": i + 1} for i, r in enumerate(recs)]
    df = pl.DataFrame(rows).select("qid", "idea", "cid", "z_rank", "grade", "template", "new_rank", "t2", "weak", "src")
    df.write_parquet(H_FILE)
    nshown = df.filter(pl.col("template") == 0).group_by("qid").len()
    print("rerank_h.parquet", df.height, "rows;", df["qid"].n_unique(), "problems; mean shown", round(float(nshown["len"].mean()), 2), df.filter(pl.col("template") == 0)["src"].value_counts().to_dicts())


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("sub", nargs="?")
    a = ap.parse_args()
    g = globals()
    if a.stage == "embed":
        g["stage_embed"](a.sub or "push")
    elif a.stage in ("pilot", "extract", "features", "fit", "freeze", "rank", "judge", "report", "e8queries", "e8rank", "e8judge", "e8report", "e9queries", "dtfull", "e9judge", "e9report", "hfile"):
        g["stage_" + a.stage]()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
