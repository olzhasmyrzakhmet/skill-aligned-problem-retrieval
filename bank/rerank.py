"""Haiku rerank of the Z_txt top-20 for every bank item (Message Batches). WRITTEN, NOT RUN by the builder.

python -m bank.rerank [--limit N] [--yes]

Input per problem: OCR text (max 1200 chars) plus, when present, "[그림] description" (data/bank/figures.parquet).
Rubric: pilot.fix_probe.PROMPT plus one first output line IDEA<TAB>phrase.
Outputs: data/bank/rerank.parquet (qid, idea, cid, z_rank, grade, template, new_rank), data/bank/rerank_raw.jsonl.
Resumable: a qid with a valid response in the raw file is skipped; invalid ones are retried (at most 2 retries, 3 attempts).
The projected cost is printed before submitting; the run stops if it exceeds $20.
"""
import argparse
import json
import os
import random
import re
import sys
import time

import polars as pl

from bank.fetch import BANK
from pilot import config as C
from pilot.fix_probe import PROMPT as BASE_PROMPT

MODEL = "claude-haiku-5-5"
BATCH_PRICE = (0.05, 0.25)  # $/1M input, output (50% of list)
EFFORT = "medium"  # as in pilot.fix_probe.rerank_one
MAX_TOKENS = 12000
MAX_USD = 20.0
TOP = 20
MIN_CHARS = 20  # shorter OCR is a fragment: neither searched nor recommended
TEXT_CHARS = 1200
FIG_CHARS = 600
MAX_REQ = 5000
MAX_BYTES = 120_000_000  # request payload per batch (API limit 256 MB)
MAX_ATTEMPTS = 3
EST_OUT_TOKENS = 4000  # measured: thinking can exceed 3000 at effort medium
EST_CHARS_PER_TOKEN = 1.6  # Korean OCR text, conservative
POLL_S = 30
RAW = BANK / "rerank_raw.jsonl"
STATE = BANK / "rerank_state.json"
OUT = BANK / "rerank.parquet"
NEEDLE = "Return one line per candidate and nothing else: number<TAB>grade<TAB>template"
PROMPT = BASE_PROMPT.replace(
    NEEDLE,
    "Return exactly these lines and nothing else. First line: IDEA<TAB>a short Korean phrase naming what the QUERY problem "
    "is meant to practise and its decisive step. Then one line per candidate: number<TAB>grade<TAB>template")
assert PROMPT != BASE_PROMPT, "pilot.fix_probe.PROMPT changed: rubric sentence not found"


def problem_text(text: str | None, fig: str | None) -> str:
    t = (text or "")[:TEXT_CHARS]
    return f"{t}\n[그림] {fig[:FIG_CHARS]}" if fig else t


def build_prompt(q_text: str, cand_texts: list[str]) -> str:
    body = "\n\n".join(f"CANDIDATE {i + 1}:\n{t}" for i, t in enumerate(cand_texts))
    return PROMPT.format(q=q_text, c=body)


def parse_response(text: str, n: int) -> tuple[str, dict[int, tuple[int, int]]] | None:
    """(idea, {number: (grade, template)}) when the reply has an IDEA line and all n candidates, else None."""
    idea, got = "", {}
    for ln in text.splitlines():
        m = re.match(r"\s*IDEA\s*\t\s*(.+?)\s*$", ln)
        if m and not idea:
            idea = m[1]
            continue
        m = re.match(r"\s*(\d+)\s+([0-3])\s+([01])\s*$", ln)
        if m and 1 <= int(m[1]) <= n:
            got[int(m[1])] = (int(m[2]), int(m[3]))
    return (idea, got) if idea and len(got) == n else None


def order_candidates(cands: list[dict]) -> list[dict]:
    """Template last, then grade descending, then z_rank; adds new_rank (1-based)."""
    out = sorted(cands, key=lambda c: (c["template"], -c["grade"], c["z_rank"]))
    return [c | {"new_rank": i + 1} for i, c in enumerate(out)]


def projected_usd(prompt_chars: list[int], out_tokens: int = EST_OUT_TOKENS) -> float:
    i = sum(prompt_chars) / EST_CHARS_PER_TOKEN
    return (i * BATCH_PRICE[0] + len(prompt_chars) * out_tokens * BATCH_PRICE[1]) / 1e6


def load_raw() -> list[dict]:
    if not RAW.exists():
        return []
    return [json.loads(x) for x in RAW.read_text(encoding="utf-8").splitlines() if x.strip()]


def status(raw: list[dict]) -> tuple[set[str], dict[str, int]]:
    """(qids with a valid response, attempts per qid)."""
    attempts: dict[str, int] = {}
    for r in raw:
        attempts[r["qid"]] = attempts.get(r["qid"], 0) + 1
    return {r["qid"] for r in raw if r.get("ok")}, attempts


def load_inputs(limit: int | None) -> tuple[dict[str, str], dict[str, list[tuple[str, int]]]]:
    """(problem text with figure per id, {qid: [(cid, z_rank)] top 20}) for qids that have neighbours."""
    ocr = pl.read_parquet(BANK / "ocr_prob.parquet").select("id", "text")
    fig = {}
    if (BANK / "figures.parquet").exists():
        fig = dict(pl.read_parquet(BANK / "figures.parquet").filter(pl.col("has_figure")).select("id", "description").iter_rows())
    usable = {i for i, t in ocr.iter_rows() if len(t or "") >= MIN_CHARS}
    text = {i: problem_text(t, fig.get(i)) for i, t in ocr.iter_rows()}
    nb = pl.read_parquet(BANK / "nbrs_Z_txt.parquet").filter(pl.col("qid").is_in(list(usable)) & pl.col("cid").is_in(list(usable))).sort("qid", "rank")
    nbrs: dict[str, list[tuple[str, int]]] = {}
    for q, c, r in nb.select("qid", "cid", "rank").iter_rows():
        if len(nbrs.setdefault(q, [])) < TOP:
            nbrs[q].append((c, r))
    qids = sorted(nbrs)
    if limit:
        qids = random.Random(0).sample(qids, min(limit, len(qids)))
    return text, {q: nbrs[q] for q in qids}


def prompt_for(q: str, text: dict[str, str], nbrs: dict[str, list[tuple[str, int]]]) -> str:
    return build_prompt(text.get(q, ""), [text.get(c, "") for c, _ in nbrs[q]])


def request(q: str, prompt: str) -> dict:
    return {"custom_id": q, "params": {"model": MODEL, "max_tokens": MAX_TOKENS, "output_config": {"effort": EFFORT},
                                       "messages": [{"role": "user", "content": prompt}]}}


def ingest(client, bid: str, nbrs: dict[str, list[tuple[str, int]]]) -> None:
    with RAW.open("a", encoding="utf-8") as f:
        for r in client.messages.batches.results(bid):
            q = r.custom_id
            rec = {"qid": q, "batch": bid, "ok": False, "text": "", "in": 0, "out": 0}
            if r.result.type == "succeeded":
                m = r.result.message
                text = "".join(b.text for b in m.content if b.type == "text")
                rec |= {"text": text, "in": m.usage.input_tokens, "out": m.usage.output_tokens, "stop": m.stop_reason}
                rec["ok"] = q in nbrs and m.stop_reason != "max_tokens" and parse_response(text, len(nbrs[q])) is not None
            else:
                rec["error"] = r.result.type
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def wait(client, bid: str) -> None:
    while (b := client.messages.batches.retrieve(bid)).processing_status != "ended":
        time.sleep(POLL_S)
    print("batch", bid, b.request_counts.to_dict(), flush=True)


def submit(client, qids: list[str], prompts: dict[str, str], nbrs) -> None:
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"open": []}
    parts, cur, size = [], [], 0
    for q in qids:
        s = len(prompts[q].encode("utf-8")) + 600
        if cur and (size + s > MAX_BYTES or len(cur) >= MAX_REQ):
            parts.append(cur)
            cur, size = [], 0
        cur.append(q)
        size += s
    parts += [cur] if cur else []
    for part in parts:
        b = client.messages.batches.create(requests=[request(q, prompts[q]) for q in part])
        state["open"].append(b.id)
        STATE.write_text(json.dumps(state), encoding="utf-8")
        print("submitted", b.id, len(part), flush=True)
        wait(client, b.id)
        ingest(client, b.id, nbrs)
        state["open"].remove(b.id)
        STATE.write_text(json.dumps(state), encoding="utf-8")


def collect_open(client, nbrs) -> None:
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"open": []}
    for bid in list(state["open"]):
        wait(client, bid)
        ingest(client, bid, nbrs)
        state["open"].remove(bid)
        STATE.write_text(json.dumps(state), encoding="utf-8")


def write_parquet(nbrs: dict[str, list[tuple[str, int]]]) -> int:
    ok = {}
    for r in load_raw():
        if r.get("ok") and r["qid"] in nbrs:
            ok[r["qid"]] = r  # later valid wins
    rows = []
    for q, r in ok.items():
        idea, got = parse_response(r["text"], len(nbrs[q]))
        cands = [{"cid": c, "z_rank": z, "grade": got[i + 1][0], "template": got[i + 1][1]} for i, (c, z) in enumerate(nbrs[q])]
        rows += [{"qid": q, "idea": idea} | c for c in order_candidates(cands)]
    schema = {"qid": pl.String, "idea": pl.String, "cid": pl.String, "z_rank": pl.Int32, "grade": pl.Int8, "template": pl.Int8, "new_rank": pl.Int32}
    pl.DataFrame(rows, schema=schema).write_parquet(OUT)
    return len(ok)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="rerank only N random queries (seed 0)")
    ap.add_argument("--yes", action="store_true", help="do not ask before submitting")
    a = ap.parse_args()
    from pilot.env_keys import env_vars
    os.environ.setdefault("ANTHROPIC_API_KEY", env_vars("ANTHROPIC_API_KEY")["ANTHROPIC_API_KEY"])
    import anthropic
    client = anthropic.Anthropic()
    text, nbrs = load_inputs(a.limit)
    collect_open(client, nbrs)
    prompts = {q: prompt_for(q, text, nbrs) for q in nbrs}
    done, attempts = status(load_raw())
    todo = [q for q in nbrs if q not in done and attempts.get(q, 0) < MAX_ATTEMPTS]
    usd = projected_usd([len(prompts[q]) for q in todo])
    print(f"queries {len(nbrs)}, valid {len(done & set(nbrs))}, to submit {len(todo)}, projected ${usd:.2f} (cap ${MAX_USD})", flush=True)
    if usd > MAX_USD:
        sys.exit("projected cost above the cap: stop")
    if todo and not a.yes and input("submit? [y/N] ").strip().lower() != "y":
        sys.exit("not submitted")
    while todo:
        submit(client, todo, prompts, nbrs)
        done, attempts = status(load_raw())
        todo = [q for q in nbrs if q not in done and attempts.get(q, 0) < MAX_ATTEMPTS]
        print(f"still invalid after this round: {len(todo)}", flush=True)
    n = write_parquet(nbrs)
    failed = [q for q in nbrs if q not in done]
    raw = load_raw()
    print(f"wrote {OUT.name}: {n} queries; failed after {MAX_ATTEMPTS} attempts: {len(failed)}", failed[:20])
    i, o = sum(r["in"] for r in raw), sum(r["out"] for r in raw)
    print(f"real cost so far ${(i * BATCH_PRICE[0] + o * BATCH_PRICE[1]) / 1e6:.2f} ({i} in, {o} out tokens)")


if __name__ == "__main__":
    main()
