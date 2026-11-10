"""Score the local model's replies against the Haiku baseline, same gates as c2_real. No paid call.

python -m bank.idea_a_v2.local_llm_score ARM     reads data/bank/idea_a_v2/local_out/ARM.jsonl and ARM.json
"""
import json
import sys

from bank import idea_a as I  # noqa: F401
from bank import idea_a_bank as B
from bank import idea_a_eval as E
from bank import idea_a_h1_confirm as H
from bank.fetch import BANK
from bank.idea_a_v2.c1 import rows_of
from bank.idea_a_v2.c2_real import GATE_KEPT, GATE_LISTS, compare
from bank.idea_a_v2.c4_cache import tolerant
from pilot import config as C

L4_USD_PER_HOUR = 0.707  # on-demand cloud price from third-party aggregators; the company's own server has no such cost


MODE = "verdict" if "--verdict" in sys.argv else "strict"


def by_verdict(text: str, n: int) -> dict | None:
    """Only the number and the verdict, for a model that drifts in the other columns. The product shows only 'exact', so the verdict carries the decision."""
    rows = {}
    for line in text.splitlines():
        p = [s.strip() for s in line.split("	")]
        if len(p) >= 2 and p[0].isdigit() and p[1] in ("exact", "ok", "no", "review"):
            rows.setdefault(int(p[0]), {"verdict": p[1], "relation": "none", "difficulty": "none", "failed": 0, "reason": p[-1]})
    return {"skill": "", "rows": rows} if set(rows) == set(range(1, n + 1)) else None


def main() -> None:
    arm = sys.argv[1]
    d = BANK / "idea_a_v2" / "local_out"
    qs = json.loads((BANK / "eval19_v2_dev" / "queries.json").read_text(encoding="utf-8"))
    pool = {q: c for q, c in B.pool_dict().items() if q in set(qs)}
    fam = E.families()
    H.OUT = BANK / "idea_a_v2" / "m6" / "z"
    got, _ = H.run(None, {}, {q: len(pool[q]) for q in pool}, "rerank", B.BATCH_PRICE, 0.0)
    base = rows_of(got, pool)
    rows = [json.loads(x) for x in (d / f"{arm}.jsonl").read_text(encoding="utf-8").splitlines()]
    meta = json.loads((d / f"{arm}.json").read_text(encoding="utf-8"))
    parsed = {}
    for r in rows:
        text = r["text"].split("</think>")[-1].strip()
        g = tolerant(text, len(pool[r["id"]])) if MODE == "strict" else by_verdict(text, len(pool[r["id"]]))
        if g is not None:
            parsed[r["id"]] = g
    local = rows_of(parsed, pool)
    c = compare(base, local, fam)
    sec = meta["seconds_per_query"]
    rep = {"arm": arm, "parse": MODE, "model": meta["model"], "kind": "Development only. Agreement with the Haiku baseline, not accuracy.", "parsed": len(parsed), "replies": len(rows), **c,
           "seconds_per_query_batch8": sec, "cloud_krw_per_query_if_rented": round(sec / 3600 * L4_USD_PER_HOUR * 1400, 2),
           "passes": bool(c["kept_share"] >= GATE_KEPT and c["queries_with_list"] >= GATE_LISTS)}
    (C.ROOT / "results" / "idea_a_v2" / f"local_llm_{arm}_{MODE}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
