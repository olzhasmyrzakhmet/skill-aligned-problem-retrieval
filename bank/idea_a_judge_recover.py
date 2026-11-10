"""Build judge.parquet from the paid raw judge replies when some were stored as invalid by an older, stricter parser.

python -m bank.idea_a_judge_recover     data/bank/idea_a/judge.parquet and results/overnight_20261105/judge_recovery.json

No request is sent and the raw file is not changed. Per pair, the first attempt in submission order that parses is used. That choice does not look at the verdict.
Sonnet sometimes reasons around the two required lines; with one candidate its final lines are unambiguous (bank.idea_a.parse_reply).
"""
import json
import sys

import polars as pl

from bank import idea_a as I
from bank import idea_a_eval as E
from pilot import config as C

RECEIPT = C.ROOT / "results" / "overnight_20261105" / "judge_recovery.json"


def first_valid(attempts: list[dict]) -> dict | None:
    """attempts in submission order. Returns the parsed reply of the first that parses."""
    for r in attempts:
        got = I.parse_reply(r["text"], 1)
        if got is not None:
            return got
    return None


def main() -> None:
    L = E.read_lists(E.test_queries())
    pairs = sorted({(q, c) for x in L.values() for q, v in x.items() for c in v}, key=lambda p: I.hkey("judge", *p))
    key = {f"p{I.hkey('jk', q, c)[:40]}": (q, c) for q, c in pairs}
    state = json.loads((E.OUT / "judge_state.json").read_text(encoding="utf-8"))
    order = {b["id"]: n for n, b in enumerate(state["batches"])}
    if state.get("pending_submission"):
        sys.exit("a submission is pending: reconcile it first")
    by: dict[str, list[dict]] = {}
    for (batch, k), r in sorted(E.raw_records(E.RAW_J).items(), key=lambda kv: order[kv[0][0]]):
        by.setdefault(k, []).append(r)
    rows, recovered, lost = [], [], []
    for k, (q, c) in key.items():
        attempts = by.get(k, [])
        got = first_valid(attempts)
        if got is None:
            lost.append(k)
            continue
        if not any(r.get("ok") for r in attempts):
            recovered.append(k)
        rows.append({"qid": q, "cid": c, "skill": got["skill"], **got["rows"][1]})
    if lost:
        sys.exit(f"{len(lost)} pairs have no parsable reply")
    bad_rel = [r for r in rows if r["verdict"] in I.YES and r["relation"] not in E.RELATION_RU]
    pl.DataFrame(rows).write_parquet(E.RES_J)
    RECEIPT.write_text(json.dumps({"pairs": len(rows), "recovered_by_parser": len(recovered), "recovered_ids": recovered, "yes_without_relation": len(bad_rel),
                                   "raw_sha256": E.file_hash(E.RAW_J), "state_sha256": E.file_hash(E.OUT / "judge_state.json"), "lists_sha256": E.file_hash(E.LISTS), "judge_sha256": E.file_hash(E.RES_J),
                                   "usd_including_invalid_replies": sum(r["usd"] for r in E.raw_records(E.RAW_J).values()),
                                   "rule": "First parsable attempt per pair, in submission order, without reading the verdict. No new request."}, indent=1), encoding="utf-8")
    print("pairs", len(rows), "recovered by parser", len(recovered), "yes without relation", len(bad_rel))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
