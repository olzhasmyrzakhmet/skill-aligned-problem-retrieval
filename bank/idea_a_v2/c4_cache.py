"""C4: the passing ten-candidate arm with prompt caching and a tolerant parser. Development only, cap CAP_USD.

python -m bank.idea_a_v2.c4_cache --yes [--k=8]     data/bank/idea_a_v2/c4/, results/idea_a_v2/c4_cache.json

Same prompt text as the baseline; the fixed rule becomes a cached first block. The tolerant parser accepts 'no' rows with blank relation or difficulty, which carry no information; any other deviation still fails. No retry here: failures are counted, so the cost excludes retries.
Gates as in c2_real: kept at least 77.6%, lists at least 75, Haiku at most 1.4 KRW.
"""
import json
import sys
import time

import numpy as np

from bank import idea_a as I
from bank import idea_a_bank as B
from bank import idea_a_eval as E
from bank import idea_a_h1_confirm as H
from bank.fetch import BANK
from bank.idea_a_v2.c1 import KRW, rows_of
from bank.idea_a_v2.c2_real import GATE_KEPT, GATE_KRW, GATE_LISTS, MODEL, compare, mean_rank, top_k
from pilot import config as C

SET = "eval19_v2_dev"
K = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--k=")), 10))
SUFFIX = "" if K == 10 else f"_k{K}"
OUT = BANK / "idea_a_v2" / f"c4{SUFFIX}"
REPORT = C.ROOT / "results" / "idea_a_v2" / f"c4_cache{SUFFIX}.json"
CAP_USD = 0.15
PRICE = {"in": 0.05, "out": 0.25, "read": 0.005, "write": 0.10}  # batch, per million; 1-hour cache write


def tolerant(text: str, n: int) -> dict | None:
    """Rewrite 'no' rows into the strict form, then use the project's strict parser."""
    fixed = []
    for line in text.replace("<TAB>", "\t").splitlines():
        p = line.split("\t")
        if len(p) >= 2 and p[0].strip().isdigit() and p[1].strip() == "no":
            fl = next((x.strip() for x in p[2:] if x.strip() in ("5", "6", "7")), "0")
            fixed.append("\t".join([p[0], "no", "none", "none", fl, p[-1] if len(p) > 3 else "-"]))
        elif line.startswith("SKILL\t") or (len(p) >= 6 and p[0].strip().isdigit()):
            fixed.append(line)
    return I.parse_reply("\n".join(fixed), n)


def params(prompt: str) -> dict:
    cut = prompt.index("QUERY (semester")
    p = B.params(prompt)
    p["messages"] = [{"role": "user", "content": [{"type": "text", "text": prompt[:cut], "cache_control": {"type": "ephemeral", "ttl": "1h"}}, {"type": "text", "text": prompt[cut:]}]}]
    return p


def main() -> None:
    if "--yes" not in sys.argv:
        sys.exit("refusing without --yes: announce the cap in COORDINATION.md first")
    OUT.mkdir(parents=True, exist_ok=True)
    qs = json.loads((BANK / SET / "queries.json").read_text(encoding="utf-8"))
    pool = {q: c for q, c in B.pool_dict().items() if q in set(qs)}
    ctx, cl, fam = I.load_ctx(), I.client(), E.families()
    H.OUT = BANK / "idea_a_v2" / "m6" / "z"
    got, _ = H.run(cl, {}, {q: len(pool[q]) for q in pool}, "rerank", B.BATCH_PRICE, 0.0)
    base = rows_of(got, pool)
    ids = {i: k for k, i in enumerate((MODEL / "ids.txt").read_text(encoding="utf-8").split("\n"))}
    D = np.load(MODEL / "L2.npy", mmap_mode="r")
    v = np.load(BANK / "idea_a_v2" / "b_query_vectors.npz", allow_pickle=False)
    Q = {str(i): x for i, x in zip(v["ids"], v["v"])}
    arm = {q: top_k(pool[q], mean_rank(pool[q], {c: float(Q[q] @ np.asarray(D[ids[c]])) for c in pool[q]}), K) for q in pool}
    raw = OUT / "raw.jsonl"
    if not raw.exists():
        b = cl.messages.batches.create(requests=[{"custom_id": q, "params": params(B.prompt_for(ctx, q, arm[q]))} for q in arm])
        print("submitted", b.id, flush=True)
        while cl.messages.batches.retrieve(b.id).processing_status != "ended":
            time.sleep(20)
        with raw.open("w", encoding="utf-8") as f:
            for r in cl.messages.batches.results(b.id):
                if r.result.type == "succeeded":
                    m = r.result.message
                    u = m.usage
                    f.write(json.dumps({"id": r.custom_id, "text": "".join(x.text for x in m.content if x.type == "text"), "in": u.input_tokens, "out": u.output_tokens, "read": u.cache_read_input_tokens or 0, "write": u.cache_creation_input_tokens or 0}, ensure_ascii=False) + "\n")
    rows = [json.loads(x) for x in raw.read_text(encoding="utf-8").splitlines()]
    usd = sum(r["in"] * PRICE["in"] + r["out"] * PRICE["out"] + r["read"] * PRICE["read"] + r["write"] * PRICE["write"] for r in rows) / 1e6
    strict = sum(I.parse_reply(r["text"], len(arm[r["id"]])) is not None for r in rows)
    parsed = {r["id"]: g for r in rows if (g := tolerant(r["text"], len(arm[r["id"]]))) is not None}
    got_rows = {q: [{"qid": q, "cid": c, "z_rank": pool[q].index(c) + 1, **parsed[q]["rows"][k]} for k, c in enumerate(arm[q], 1)] for q in parsed}
    c = compare(base, got_rows, fam)
    krw = round(usd / max(1, len(rows)) * KRW, 2)
    rep = {"kind": "Development only. Agreement with a working baseline, not accuracy. Failed replies are not retried, so a production cost adds their share.", "usd": round(usd, 4), "replies": len(rows), "strict_parsed": strict, "tolerant_parsed": len(parsed),
           "cache_read_tokens": sum(r["read"] for r in rows), "cache_write_tokens": sum(r["write"] for r in rows), "input_tokens": sum(r["in"] for r in rows), "output_tokens": sum(r["out"] for r in rows), **c, "haiku_krw": krw, "krw_with_retry_share": round(krw * len(rows) / max(1, len(parsed)), 2),
           "passes": bool(c["kept_share"] >= GATE_KEPT and c["queries_with_list"] >= GATE_LISTS and krw <= GATE_KRW)}
    REPORT.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
