"""Fresh-query confirmation of the LLM rerank (deviation 82). Report only; does not touch gate.json or gold_eval.json."""
import hashlib
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import anthropic
import polars as pl
from openai import OpenAI

import pilot.judge_openai as jo
from pilot import config as C
from pilot.check_judgments import GOLD, check, packet_ids
from pilot.env_keys import env_vars
from pilot.eval_gold import evaluate, top_lists
from pilot.fix_probe import rerank_one
from pilot.gold_packets import load_texts, pair_id, write_packets
from pilot.judge_api import MODELS, SUFFIX, load_key, parse_output
from pilot.judge_small import read_tsv
from pilot.pools import nbrs_path

DIR = GOLD / "confirm"
N = 30


def choose(txt: dict[str, str]) -> list[str]:
    cands = json.loads(C.GOLD_CANDS.read_text(encoding="utf-8"))
    used = set(cands["primary_36"]) | set(cands["probes"])
    co = set(pl.read_parquet(nbrs_path("C_co24"))["qid"].unique().to_list())
    lab = pl.read_parquet(C.PILOT_DIR / "labels_claude.parquet").filter((pl.col("role") == "heldout") & (pl.col("method") != "기타"))
    rows = sorted(lab.select("id", "method").iter_rows(), key=lambda r: hashlib.sha256(f"fix-confirm|{r[0]}".encode()).hexdigest())
    out, per = [], {}
    for i, m in rows:
        if i in used or i not in co or len(txt.get(i) or "") < 20 or per.get(m, 0) >= 4:
            continue
        out.append(i)
        per[m] = per.get(m, 0) + 1
        if len(out) == N:
            break
    return out


def judge_claude(pkts: list) -> None:
    load_key()
    client = anthropic.Anthropic()
    for _ in range(3):
        todo = [(j, p) for j in "AB" for p in pkts if check(DIR / f"judgments_{j}" / f"{p.stem}.tsv", packet_ids(p))]
        if not todo:
            return
        b = client.messages.batches.create(requests=[{"custom_id": f"{j}__{p.stem}", "params": {
            "model": MODELS[j], "max_tokens": 32000, "output_config": {"effort": "high"},
            "messages": [{"role": "user", "content": p.read_text(encoding="utf-8") + SUFFIX}]}} for j, p in todo])
        while client.messages.batches.retrieve(b.id).processing_status != "ended":
            time.sleep(30)
        for r in client.messages.batches.results(b.id):
            if r.result.type != "succeeded":
                continue
            j, stem = r.custom_id.split("__")
            d = DIR / f"judgments_{j}"
            d.mkdir(exist_ok=True)
            lines = parse_output("".join(x.text for x in r.result.message.content if x.type == "text"))
            tmp = d / f"{stem}.invalid"
            tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
            if not check(tmp, packet_ids(DIR / "packets" / f"{stem}.md")):
                tmp.replace(d / f"{stem}.tsv")
    if [p for j in "AB" for p in pkts if check(DIR / f"judgments_{j}" / f"{p.stem}.tsv", packet_ids(p))]:
        raise SystemExit("Claude judges incomplete after 3 batches")


def main() -> None:
    DIR.mkdir(exist_ok=True)
    prob, sol = load_texts()
    txt = dict(pl.read_parquet(C.PILOT_DIR / "ocr_prob.parquet").select("id", "text").iter_rows())
    qs = choose(txt)
    print("queries", len(qs), flush=True)
    z = top_lists(pl.read_parquet(nbrs_path("Z_txt")), depth=20)
    co = top_lists(pl.read_parquet(nbrs_path("C_co24")), depth=5)
    load_key()
    client = anthropic.Anthropic()

    def rr(k: int) -> list:
        with ThreadPoolExecutor(4) as ex:
            return list(ex.map(lambda q: rerank_one(client, q, z[q][:k], txt, {c: i for i, c in enumerate(z[q])}), qs))

    r20, r10 = rr(20), rr(10)
    lists = {"Z_txt": {q: z[q][:5] for q in qs}, "R20": {q: o for q, o, _ in r20}, "R10": {q: o for q, o, _ in r10}, "C_co24": {q: co[q][:5] for q in qs}}
    pairs = sorted({(pair_id(q, c), q, c) for s in lists.values() for q, l in s.items() for c in l[:5]},
                   key=lambda p: hashlib.sha256(f"confirm|{p[0]}".encode()).hexdigest())
    print("pairs", len(pairs), "usd/query R20", round(sum(o[2] for o in r20) / N, 5), "R10", round(sum(o[2] for o in r10) / N, 5), flush=True)
    write_packets(pairs, prob, sol, DIR / "packets", "c")
    pkts = sorted((DIR / "packets").glob("c*.md"))
    judge_claude(pkts)
    print("claude judges done", flush=True)
    jo.OUT = DIR / "judgments_G"
    jo.OUT.mkdir(exist_ok=True)
    g_client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=env_vars("OPENROUTER_APY_KEY")["OPENROUTER_APY_KEY"], max_retries=5, timeout=900)
    todo_g = [p for p in pkts if check(jo.OUT / f"{p.stem}.tsv", packet_ids(p))]
    with ThreadPoolExecutor(4) as ex:
        bad = {s: e for s, e in ex.map(lambda p: jo.run_packet(g_client, p), todo_g) if e}
    if bad:
        raise SystemExit(f"G incomplete: {bad}")

    def load(f: str) -> dict:
        return {k: v for p in (DIR / f"judgments_{f}").glob("c*.tsv") for k, v in read_tsv(p).items()}

    A, B, G = load("A"), load("B"), load("G")
    rows_c, rows_g = [], []
    for pid, q, c in pairs:
        a, b, g = int(A[pid][1]), int(B[pid][1]), int(G[pid][1])
        final = statistics.median([a, b, g]) if abs(a - b) >= 2 else (a + b) / 2
        rows_c.append({"qid": q, "cid": c, "final": float(final), "isomorph": A[pid][2] == "1" or B[pid][2] == "1", "copy": A[pid][3] == "1" or B[pid][3] == "1"})
        rows_g.append({"qid": q, "cid": c, "final": float(g), "isomorph": G[pid][2] == "1", "copy": G[pid][3] == "1"})
    out = {"n_queries": len(qs), "n_pairs": len(pairs), "usd_per_query": {"R20": sum(o[2] for o in r20) / N, "R10": sum(o[2] for o in r10) / N}}
    for name, rows in (("claude", rows_c), ("gpt", rows_g)):
        r, _ = evaluate(pl.DataFrame(rows), lists, qs, star="R20")
        out[name] = {s: {k: round(r["systems"][s][k], 3) for k in ("ndcg_primary", "ndcg_with_iso", "p5_primary", "isomorph_rate_top5", "judged_at5")} for s in lists}
        out[name + "_R20_minus"] = {s: {k: round(v["primary"][k], 3) for k in ("delta", "ci_lo", "ci_hi", "p_gt0")} for s, v in r["delta"].items()}
    dc, dg = out["claude_R20_minus"]["Z_txt"], out["gpt_R20_minus"]["Z_txt"]
    out["confirmed"] = bool(dc["delta"] >= 0.05 and dc["ci_lo"] > 0 and dg["delta"] > 0)
    (C.RES_DIR / "fix_confirm.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
