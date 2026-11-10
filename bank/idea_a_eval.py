"""Final Idea A test, by the rule fixed before training in research/idea_a_test_rule.md.

python -m bank.idea_a_eval pool_l2 DIR      top-20 of the trained embeddings for the test queries, under the same filters (DIR holds L2.npy, L2.q.npy, ids.txt, q_ids.txt)
python -m bank.idea_a_eval rerank_l2 --yes  Haiku scale over that pool, batch
python -m bank.idea_a_eval lists            A0, A1, B0, B1 lists for eval17_a_test
python -m bank.idea_a_eval judge --yes      blind Sonnet judge over the union of shown pairs, batch, stops at CAP_USD
python -m bank.idea_a_eval score            comparisons, target and copy share -> results/pilot/idea_a_test.json
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import polars as pl

from bank import idea_a as I
from bank import idea_a_bank as B
from bank.fetch import BANK
from bank.idea_a_metrics import evaluate_systems
from pilot import config as C

OUT = I.OUT
TEST = "eval17_a_test"
POOL_L2 = OUT / "pool_l2.parquet"
RAW_L2 = OUT / "rerank_l2_raw.jsonl"
RES_L2 = OUT / "rerank_l2.parquet"
LISTS = OUT / "test_lists.json"
RAW_J = OUT / "judge_raw.jsonl"
RES_J = OUT / "judge.parquet"
REPORT = C.ROOT / "results" / "pilot" / "idea_a_test.json"
JUDGE = I.MODELS["sonnet"]
JUDGE_PRICE = (1.0, 5.0)
CAP_USD = 8.0
SHOW = 5
EXPECTED_TEST_QUERIES = 80
VERDICT_RU = {"exact": "точно", "ok": "допустимо", "no": "нет", "review": "разбор"}
RELATION_RU = {"copy": "числовая копия", "story": "другой сюжет", "apply": "другое применение"}


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


@contextmanager
def stage_lock(path: Path):
    """OS-held lock is released after a crash; a stale PID file is not a lock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as f:
        if f.tell() == 0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            f.seek(0)
            if os.name == "nt":
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def raw_records(path: Path) -> dict[tuple[str, str], dict]:
    records = {}
    if path.exists():
        content = path.read_bytes()
        if content and not content.endswith(b"\n"):
            # Only a newline-terminated, fsynced row is committed. Its batch is
            # still open and the provider stream supplies the interrupted tail.
            content = content[:content.rfind(b"\n") + 1]
            with path.open("r+b") as f:
                f.truncate(len(content))
                f.flush()
                os.fsync(f.fileno())
        for line in content.decode("utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("batch") or not r.get("custom_id"):
                raise ValueError("legacy unbound raw results need an explicit provenance audit")
            key = (r["batch"], r["custom_id"])
            if key in records and records[key] != r:
                raise ValueError("conflicting repeated batch result")
            records[key] = r
    return records


def request_cost_bound(request: dict, price: tuple[float, float]) -> float:
    """Conservative reservation for these text-only requests at declared rates.

    UTF-8 bytes bound content tokens; 2048 tokens cover framing overhead.
    Output is reserved at max_tokens, not at a hoped-for average response.
    This is not a billing-provider balance or a guarantee of its price table.
    """
    p = request["params"]
    if any(not isinstance(m["content"], str) for m in p["messages"]):
        raise ValueError("budget reservation supports text-only requests")
    size = len(json.dumps(p, ensure_ascii=False).encode("utf-8")) + 2048
    return (size * price[0] + int(p["max_tokens"]) * price[1]) / 1e6


def run_batches(client, requests: list[dict], binding: dict, raw_path: Path, state_path: Path,
                price: tuple[float, float], cap: float, parse_ok, *, max_attempts: int = 3) -> dict[str, dict]:
    """Resume exact paid handles; log every response, including invalid output."""
    req = {r["custom_id"]: r for r in requests}
    if len(req) != len(requests):
        raise ValueError("duplicate request id")
    manifest = {"binding": binding, "request_hashes": {k: digest(v) for k, v in req.items()}, "price": list(price),
                "cap_usd": cap, "max_attempts": max_attempts}
    fingerprint = digest(manifest)
    with stage_lock(state_path.with_suffix(".lock")):
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state["manifest_sha256"] != fingerprint:
                raise ValueError("batch manifest changed: refusing to rebind prior responses")
        else:
            if raw_path.exists() and raw_path.stat().st_size:
                raise ValueError("raw results exist without a bound batch manifest")
            state = {"schema": "idea_a_eval_batches_v1", "manifest_sha256": fingerprint, "manifest": manifest,
                     "batches": [], "pending_submission": None}
            write_json(state_path, state)
        if state.get("pending_submission"):
            raise RuntimeError("ambiguous batch submission: inspect provider and attach its ID to the receipt; do not resubmit")
        records = raw_records(raw_path)
        receipts = {b["id"]: b for b in state["batches"]}
        if len(receipts) != len(state["batches"]):
            raise ValueError("duplicate batch receipt")
        for (batch_id, k), row in records.items():
            if batch_id not in receipts or k not in receipts[batch_id]["request_ids"] or row.get("manifest_sha256") != fingerprint:
                raise ValueError("raw result does not match batch manifest")
        for batch in state["batches"]:
            if batch["ingested"] and {k for bid, k in records if bid == batch["id"]} != set(batch["request_ids"]):
                raise RuntimeError("incomplete persisted batch results")

        def collect(batch):
            expected = set(batch["request_ids"])
            while client.messages.batches.retrieve(batch["id"]).processing_status != "ended":
                time.sleep(30)
            seen = set()
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            with raw_path.open("a", encoding="utf-8") as f:
                for result in client.messages.batches.results(batch["id"]):
                    k = result.custom_id
                    if k not in expected or k in seen:
                        raise ValueError("provider returned an unknown or repeated custom_id")
                    seen.add(k)
                    identity = (batch["id"], k)
                    if identity in records:
                        continue
                    row = {"batch": batch["id"], "custom_id": k, "ok": False, "text": "", "in": 0, "out": 0,
                           "usd": 0.0, "result_type": result.result.type, "manifest_sha256": fingerprint}
                    if result.result.type == "succeeded":
                        m = result.result.message
                        text = "".join(x.text for x in m.content if x.type == "text")
                        # Cache tokens are retained and conservatively priced, even though this stage requests no caching.
                        created = getattr(m.usage, "cache_creation_input_tokens", 0) or 0
                        cached = getattr(m.usage, "cache_read_input_tokens", 0) or 0
                        row.update(text=text, **{"in": m.usage.input_tokens, "out": m.usage.output_tokens},
                                   cache_creation_input_tokens=created, cache_read_input_tokens=cached, stop=m.stop_reason)
                        row["usd"] = ((row["in"] + 2 * created + cached) * price[0] + row["out"] * price[1]) / 1e6
                        try:
                            row["ok"] = m.stop_reason != "max_tokens" and bool(parse_ok(k, text))
                        except (ValueError, KeyError, TypeError) as error:
                            row["parse_error"] = str(error)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                    records[identity] = row
            if seen != expected:
                raise RuntimeError("incomplete provider result stream; recover the same batch")
            batch["ingested"] = True
            write_json(state_path, state)

        for batch in state["batches"]:
            if not batch["ingested"]:
                collect(batch)
        for attempt in range(max_attempts):
            good = {r["custom_id"]: r for r in records.values() if r["ok"]}
            missing = [k for k in req if k not in good]
            if not missing:
                return good
            counts = {k: sum(k in b["request_ids"] for b in state["batches"]) for k in missing}
            todo = [k for k in missing if counts[k] < max_attempts]
            if not todo:
                break
            while todo:
                spent = sum(r["usd"] for r in records.values())
                chosen, reserved = [], 0.0
                for k in todo:
                    upper = request_cost_bound(req[k], price)
                    if len(chosen) == 1000 or spent + reserved + upper > cap:
                        break
                    chosen.append(k)
                    reserved += upper
                if not chosen:
                    raise RuntimeError(f"budget cannot reserve next request: spent={spent:.6f}, cap={cap}")
                # A crash before the ID is saved is ambiguous and fails closed on restart.
                state["pending_submission"] = {"request_ids": chosen, "reserved_usd": reserved, "attempt": attempt}
                write_json(state_path, state)
                b = client.messages.batches.create(requests=[req[k] for k in chosen])
                batch = {"id": b.id, "request_ids": chosen, "reserved_usd": reserved, "ingested": False}
                state["batches"].append(batch)
                state["pending_submission"] = None
                write_json(state_path, state)
                collect(batch)
                todo = todo[len(chosen):]
        good = {r["custom_id"]: r for r in records.values() if r["ok"]}
        if set(good) != set(req):
            raise RuntimeError(f"incomplete parsed results: {len(good)}/{len(req)}; raw usage and receipts preserved")
        return good


def test_queries() -> list[str]:
    return json.loads((BANK / TEST / "queries.json").read_text(encoding="utf-8"))


def order_scale(rows: list[dict], fam: dict[str, str]) -> list[str]:
    """The Idea A display order of the test rule: "yes" only, exact first; among equals non-copies, then copies; then search rank. One problem per duplicate family."""
    yes = [r for r in rows if r["verdict"] in I.YES]
    yes.sort(key=lambda r: (r["verdict"] != "exact", r["relation"] == "copy", r["z_rank"]))
    return first_per_family([r["cid"] for r in yes], fam)


def first_per_family(cids: list[str], fam: dict[str, str]) -> list[str]:
    seen, out = set(), []
    for c in cids:
        f = fam.get(c, c)
        if f not in seen:
            seen.add(f)
            out.append(c)
        if len(out) == SHOW:
            break
    return out


def pool_l2(d: str) -> None:
    d = Path(d).resolve()
    provenance = model_provenance(d)
    ids_l2 = (d / "ids.txt").read_text(encoding="utf-8").split("\n")
    q_ids = (d / "q_ids.txt").read_text(encoding="utf-8").split("\n")
    D2, Q2 = np.load(d / "L2.npy"), np.load(d / "L2.q.npy")
    ids = (BANK / "emb" / "ids.txt").read_text(encoding="utf-8").split("\n")
    pos = {i: k for k, i in enumerate(ids_l2)}
    D = D2[[pos[i] for i in ids]]
    Q = np.zeros_like(D)
    qpos = {i: k for k, i in enumerate(q_ids)}
    tq = test_queries()
    idx = {i: k for k, i in enumerate(ids)}
    lost = [q for q in tq if q not in qpos]
    if lost:
        sys.exit(f"test queries not encoded: {len(lost)}")
    for q in tq:
        Q[idx[q]] = Q2[qpos[q]]
    B.build_pool(D, Q, set(tq), POOL_L2, OUT / "pool_l2_deep.parquet")
    write_json(OUT / "test_model_provenance.json", {**provenance, "pool_sha256": file_hash(POOL_L2), "text_a_sha256": file_hash(I.TEXT_A)})


def model_provenance(folder: Path) -> dict:
    """Read-only verification: no model loading or implicit network access."""
    selection = folder.parent / "selected_model.json"
    if not selection.exists():
        return {"ready": False, "reason": "no pre-test selected/reloaded model receipt", "folder": str(folder)}
    from bank.kernels.idea_a_lora import select_variant
    original = json.loads(selection.read_text(encoding="utf-8"))
    current = select_variant(folder.parent, [r["variant"] for r in original["candidates"]])
    for key in ("variant", "artifact_sha256", "reload_smoke_sha256"):
        if current[key] != original[key]:
            raise ValueError("pre-test model selection changed")
    if current["variant"] != folder.name:
        raise ValueError("embeddings are not from the validation-selected model")
    smoke = json.loads((folder / "reload_smoke.json").read_text(encoding="utf-8"))
    if smoke.get("kind") != "fresh_process_reload":
        raise ValueError("model has no fresh-process reload receipt")
    return {"ready": True, "folder": str(folder), "selection_sha256": file_hash(selection),
            "artifact_sha256": current["artifact_sha256"], "reload_smoke_sha256": current["reload_smoke_sha256"],
            "inputs": {name: file_hash(folder / name) for name in ("L2.npy", "L2.q.npy", "ids.txt", "q_ids.txt")}}


def rerank_l2() -> None:
    if "--yes" not in sys.argv:
        sys.exit("refusing without --yes")
    ctx = I.load_ctx()
    d = pl.read_parquet(POOL_L2).sort(["qid", "z_rank"])
    pool: dict[str, list[str]] = {}
    for q, c in d.select("qid", "cid").iter_rows():
        pool.setdefault(q, []).append(c)
    if set(pool) != set(test_queries()):
        raise ValueError("rerank pool must contain every fixed test query")
    requests = [{"custom_id": q, "params": B.params(B.prompt_for(ctx, q, pool[q]))} for q in pool]
    good = run_batches(I.client(), requests, {"stage": "rerank_l2", "pool_sha256": file_hash(POOL_L2), "ordered_pool": pool,
                                            "text_a_sha256": file_hash(I.TEXT_A)},
                       RAW_L2, OUT / "rerank_l2_state.json", B.BATCH_PRICE, CAP_USD,
                       lambda q, text: I.parse_reply(text, len(pool[q])) is not None)
    rows = []
    for q, r in good.items():
        got = I.parse_reply(r["text"], len(pool[q]))
        for k, c in enumerate(pool[q], 1):
            rows.append({"qid": q, "cid": c, "z_rank": k, "skill": got["skill"], **got["rows"][k]})
    pl.DataFrame(rows).write_parquet(RES_L2)
    print("queries", len(good), "of", len(pool), "USD including invalid replies", round(sum(r["usd"] for r in raw_records(RAW_L2).values()), 3))


def by_q(d: pl.DataFrame) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in d.sort(["qid", "z_rank"]).iter_rows(named=True):
        out.setdefault(r["qid"], []).append(r)
    return out


def families() -> dict[str, str]:
    from bank.idea_a_train import families as training_families
    return B.text_families(training_families(pl.read_parquet(BANK / "items.parquet")))


def missing_test_queries(queries: list[str]) -> set[str]:
    """Only the declared repair status changes eligibility; text length is irrelevant."""
    rows = pl.read_parquet(I.TEXT_A, columns=["id", "status"])
    return set(rows.filter(pl.col("status") == "missing")["id"].to_list()) & set(queries)


def list_sources() -> dict:
    return {"schema": "idea_a_test_list_sources_v1", "lists_sha256": file_hash(LISTS), "text_a_sha256": file_hash(I.TEXT_A)}


def read_lists(queries: list[str]) -> dict:
    rankings = json.loads(LISTS.read_text(encoding="utf-8"))
    validate_lists(rankings, queries)
    source_path = LISTS.with_suffix(".sources.json")
    if source_path.exists() and json.loads(source_path.read_text(encoding="utf-8")) != list_sources():
        raise ValueError("list source binding changed: regenerate lists before evaluation")
    return rankings


def validate_lists(rankings: dict, queries: list[str]) -> None:
    if len(queries) != EXPECTED_TEST_QUERIES or len(set(queries)) != len(queries):
        raise ValueError("fixed test query domain is incomplete or duplicated")
    if set(rankings) != {"A0", "A1", "B0", "B1"}:
        raise ValueError("all four fixed systems are required")
    missing = missing_test_queries(queries)
    for name, system in rankings.items():
        if set(system) != set(queries):
            raise ValueError(f"{name}: missing or extra test query")
        for q, ids in system.items():
            if not isinstance(ids, list) or len(ids) > SHOW or any(not isinstance(c, str) or not c for c in ids) or len(set(ids)) != len(ids) or q in ids:
                raise ValueError(f"invalid shown list for {name}/{q}")
            if q in missing and ids:
                raise ValueError(f"{name}: missing query {q} must have an empty list")


def lists() -> None:
    tq = test_queries()
    missing = missing_test_queries(tq)
    fam = families()
    a0, a1 = by_q(pl.read_parquet(B.RES)), by_q(pl.read_parquet(RES_L2))
    p0, p1 = by_q(pl.read_parquet(B.POOL)), by_q(pl.read_parquet(POOL_L2))
    for name, labels, pool in (("A0", a0, p0), ("A1", a1, p1)):
        for q in tq:
            if q in missing:
                continue
            if q not in pool or q not in labels or {r["cid"] for r in labels[q]} != {r["cid"] for r in pool[q]}:
                raise ValueError(f"{name}: incomplete pool/rerank for test query {q}")
    out = {"A0": {}, "A1": {}, "B0": {}, "B1": {}}
    for q in tq:
        if q in missing:
            for system in out.values():
                system[q] = []
            continue
        out["A0"][q] = order_scale(a0[q], fam)
        out["A1"][q] = order_scale(a1[q], fam)
        out["B0"][q] = first_per_family([r["cid"] for r in p0[q]], fam)
        out["B1"][q] = first_per_family([r["cid"] for r in p1[q]], fam)
    validate_lists(out, tq)
    write_json(LISTS, out)
    write_json(LISTS.with_suffix(".sources.json"), list_sources())
    print({s: {"nonempty": sum(bool(v) for v in x.values()), "shown": sum(len(v) for v in x.values())} for s, x in out.items()})
    print("union pairs", len({(q, c) for x in out.values() for q, v in x.items() for c in v}))


def judge_params(ctx: dict, q: str, c: str) -> dict:
    body = f"CANDIDATE 1 (semester {ctx['sem'][c]}):\n{I.problem(ctx, c)}"
    return {"model": JUDGE, "max_tokens": 4000, "output_config": {"effort": "medium"}, "messages": [{"role": "user", "content": I.PROMPT.format(qs=ctx["sem"][q], q=I.problem(ctx, q), c=body)}]}


def load_j() -> dict[str, dict]:
    return {r["custom_id"]: r for r in raw_records(RAW_J).values() if r["ok"]}


def judge() -> None:
    if "--yes" not in sys.argv:
        sys.exit("refusing without --yes")
    L = read_lists(test_queries())
    ctx = I.load_ctx()
    pairs = sorted({(q, c) for x in L.values() for q, v in x.items() for c in v}, key=lambda p: I.hkey("judge", *p))  # the judge sees no system and no rank
    key = {f"p{I.hkey('jk', q, c)[:40]}": (q, c) for q, c in pairs}
    requests = [{"custom_id": k, "params": judge_params(ctx, *pair)} for k, pair in key.items()]
    done = run_batches(I.client(), requests, {"stage": "judge", "lists_sha256": file_hash(LISTS), "pairs": key,
                                            "text_a_sha256": file_hash(I.TEXT_A)},
                       RAW_J, OUT / "judge_state.json", JUDGE_PRICE, CAP_USD,
                       lambda k, text: I.parse_reply(text, 1) is not None)
    rows = []
    for k, r in done.items():
        q, c = key[k]
        got = I.parse_reply(r["text"], 1)
        rows.append({"qid": q, "cid": c, "skill": got["skill"], **got["rows"][1]})
    pl.DataFrame(rows).write_parquet(RES_J)
    print("judged", len(rows), "of", len(key), "USD including invalid replies", sum(r["usd"] for r in raw_records(RAW_J).values()))


def human_check(rankings: dict, rows: list[dict]) -> tuple[dict, dict]:
    pairs = sorted({(q, c) for system in rankings.values() for q, ids in system.items() for c in ids})
    reviews = sorted((r["qid"], r["cid"]) for r in rows if r["verdict"] == "review")
    sample = random.Random(0).sample(pairs, min(40, len(pairs)))
    manifest = {"schema": "idea_a_test_human_manifest_v1", "lists_sha256": file_hash(LISTS), "judge_sha256": file_hash(RES_J),
                "text_a_sha256": file_hash(I.TEXT_A),
                "seed": 0, "sample_pairs": sample, "review_pairs": reviews}
    path = OUT / "test_human_manifest.json"
    fingerprint = digest(manifest)
    if path.exists() and digest(json.loads(path.read_text(encoding="utf-8"))) != fingerprint:
        raise ValueError("human manifest source changed; keep the old review and create a separately audited evaluation")
    if not path.exists():
        write_json(path, manifest)
    answer_path = OUT / "answers" / "test_review.json"
    resolved, reviewer = {}, None
    if answer_path.exists():
        data = json.loads(answer_path.read_text(encoding="utf-8"))
        if (data.get("schema") != "idea_a_test_human_v1" or data.get("manifest_sha256") != fingerprint
                or data.get("source") != "user" or not isinstance(data.get("reviewer"), str) or not data["reviewer"].strip()):
            raise ValueError("human answers need a user receipt bound to the actual pair/source manifest")
        reviewer = data["reviewer"]
        required = set(sample) | set(reviews)
        for a in data["answers"]:
            key = (a["qid"], a["cid"])
            if key not in required or key in resolved or a.get("verdict") not in VERDICT_RU:
                raise ValueError("unknown, repeated or invalid human answer pair")
            if a.get("relation", "none") not in {*RELATION_RU, "none"} or (a["verdict"] in I.YES and a.get("relation") not in RELATION_RU):
                raise ValueError("positive human answers require an explicit relation")
            resolved[key] = a
    reviewed = {k for k, a in resolved.items() if a["verdict"] != "review"}
    checked = [k for k in sample if k in reviewed]
    original = {(r["qid"], r["cid"]): r for r in rows}
    n = len(checked)
    system_samples = {}
    for name, system in rankings.items():
        shown = {(q, c) for q, ids in system.items() for c in ids}
        included = [k for k in checked if k in shown]
        yes = sum(resolved[k]["verdict"] in I.YES for k in included)
        system_samples[name] = {"human_sample_checked": len(included), "human_sample_yes_count": yes,
                                "human_sample_yes_share": yes / len(included) if included else None}
    status = {"complete": len(sample) == 40 and set(sample).issubset(reviewed) and set(reviews).issubset(reviewed),
              "sample_required": 40, "sample_checked": n, "review_required": len(reviews),
              "reviews_resolved": len(set(reviews) & reviewed), "reviewer": reviewer,
              "manifest_path": str(path), "manifest_sha256": fingerprint, "answer_path": str(answer_path),
              "answer_schema": {"schema": "idea_a_test_human_v1", "source": "user", "reviewer": "<actual reviewer>",
                                "manifest_sha256": fingerprint, "answers": [{"qid": "<manifest qid>", "cid": "<manifest cid>",
                                                                              "verdict": "exact|ok|no|review", "relation": "copy|story|apply|none"}]},
              "human_yes_count": sum(resolved[k]["verdict"] in I.YES for k in checked),
              "human_yes_share_of_sample": sum(resolved[k]["verdict"] in I.YES for k in checked) / n if n else None,
              "judge_user_agreement_count": sum(resolved[k]["verdict"] == original[k]["verdict"] for k in checked),
              "judge_user_verdict_agreement": sum(resolved[k]["verdict"] == original[k]["verdict"] for k in checked) / n if n else None,
              "systems": system_samples,
              "scope": "User sample and review resolution; not a human label for every shown pair. Per-system rates use only checked random-sample pairs shown by that system; shared pairs count for each system, review-only pairs do not enter the sample."}
    return status, resolved


def judgements(review_as_no: bool, rows: list[dict], resolved: dict) -> tuple[dict, int]:
    out, n_rev = {}, 0
    for r in rows:
        k = (r["qid"], r["cid"])
        v, rel = r["verdict"], r["relation"]
        # The random user sample measures agreement; only unresolved judge labels are adjudicated.
        if v == "review" and k in resolved:
            v, rel = resolved[k]["verdict"], resolved[k].get("relation", "none")
        if v == "review":
            n_rev += 1
            if not review_as_no:
                continue
            v = "no"
        out[k] = {"verdict": VERDICT_RU[v], "relation": RELATION_RU.get(rel, "другое применение" if v in I.YES else None)}
    return out, n_rev


def score() -> None:
    tq = test_queries()
    L = read_lists(tq)
    rows = pl.read_parquet(RES_J).to_dicts()
    union = {(q, c) for system in L.values() for q, ids in system.items() for c in ids}
    if len(rows) != len(union) or {(r["qid"], r["cid"]) for r in rows} != union:
        raise ValueError("incomplete or duplicate judge results for shown pairs")
    for row in rows:
        if row["verdict"] not in VERDICT_RU or row["relation"] not in {*RELATION_RU, "none"} or (row["verdict"] in I.YES and row["relation"] not in RELATION_RU):
            raise ValueError("invalid judge verdict/relation")
    human, resolved = human_check(L, rows)
    J, n_rev = judgements(review_as_no=True, rows=rows, resolved=resolved)
    model = {"ready": False, "reason": "model provenance absent"}
    provenance = OUT / "test_model_provenance.json"
    if provenance.exists():
        recorded = json.loads(provenance.read_text(encoding="utf-8"))
        model = model_provenance(Path(recorded["folder"]))
        if {**model, "pool_sha256": file_hash(POOL_L2), "text_a_sha256": file_hash(I.TEXT_A)} != recorded:
            raise ValueError("model or test pool changed since pre-test binding")
    rep = {"provisional": n_rev > 0 or not human["complete"], "goal_complete": False, "human_check": human, "model": model,
           "judge_reviews_counted_as_no": n_rev, "comparisons": {}, "systems": {}, "query_count": len(tq),
           "input_support": {"text_a_sha256": file_hash(I.TEXT_A), "missing_query_ids": sorted(missing_test_queries(tq)),
                             "lists_source_bound": LISTS.with_suffix(".sources.json").exists(),
                             "rule": "Explicit missing queries remain in the fixed domain with empty lists and zero contribution."},
           "threshold_rule": "Current user goal is strictly >0.90; frozen comparison metrics are unchanged.",
           "judge_scope": "Automatic judge plus user-resolved reviews; automatic labels were not validated as human accuracy."}
    fam = families()
    for name, base, cand in (("main_A1_vs_A0", "A0", "A1"), ("second_B1_vs_B0", "B0", "B1"), ("third_A1_vs_B1", "B1", "A1")):
        rep["comparisons"][name] = evaluate_systems(tq, {base: L[base], cand: L[cand]}, J, baseline=base, candidate=cand, canonical_groups=fam)
    rng = random.Random(0)
    draws = np.asarray([rng.choices(range(len(tq)), k=len(tq)) for _ in range(10_000)])
    for s, ls in L.items():
        pairs = [(q, c) for q, v in ls.items() for c in v]
        yes = sum(J[p]["verdict"] in ("точно", "допустимо") for p in pairs)
        exact = sum(J[p]["verdict"] == "точно" for p in pairs)
        copies = sum(J[p]["relation"] == "числовая копия" for p in pairs)
        yes_copies = sum(J[p]["relation"] == "числовая копия" and J[p]["verdict"] != "нет" for p in pairs)
        counts = np.asarray([[sum(J[(q, c)]["verdict"] in ("точно", "допустимо") for c in ls[q]), len(ls[q])] for q in tq])
        totals = counts[draws].sum(axis=1)
        rates = totals[:, 0] / np.maximum(1, totals[:, 1])
        rep["systems"][s] = {**human["systems"][s], "shown": len(pairs), "yes_share_of_shown": round(yes / max(1, len(pairs)), 4), "mean_yes_at_5": round(yes / len(tq), 4), "mean_exact_at_5": round(exact / len(tq), 4),
                             "yes_share_of_shown_ci95": np.quantile(rates, [0.025, 0.975]).tolist(),
                             "coverage": round(sum(any(J[(q, c)]["verdict"] in ("точно", "допустимо") for c in cs) for q, cs in ls.items()) / len(tq), 4),
                             "shown_coverage": round(sum(bool(v) for v in ls.values()) / len(tq), 4),
                             "copy_share_of_shown": round(copies / max(1, len(pairs)), 4), "copy_share_of_yes": round(yes_copies / max(1, yes), 4),
                             "copy_cap_passed": copies / max(1, len(pairs)) <= 0.50,
                             "judge_threshold_exceeded": yes / max(1, len(pairs)) > 0.90, "target_90_reached": False}
    main = rep["comparisons"]["main_A1_vs_A0"]["comparison"]
    gate = main["quality_gate"]
    metric = "mean_yes_at_5" if rep["systems"]["A1"]["copy_cap_passed"] else "mean_noncopy_yes_at_5"
    quality_passed = (gate["contract_confidence_is_95_percent"] and main["metrics"][metric]["ci_low"] > 0
                      and gate["wrong_ci_high_le_0_05"] and gate["coverage_ci_low_ge_minus_0_05"])
    rep["acceptance"] = {"main_metric": metric, "passes_quality_gate": quality_passed,
                         "copy_cap_passed": rep["systems"]["A1"]["copy_cap_passed"],
                         "evaluation_ready": not rep["provisional"],
                         "trained_system_accepted": model["ready"] and not rep["provisional"] and quality_passed and rep["systems"]["A1"]["copy_cap_passed"]}
    rep["protocol_complete"] = not rep["provisional"] and model["ready"]
    rep["automatic_target_with_protocol_passed"] = bool(rep["acceptance"]["trained_system_accepted"] and model["ready"] and rep["systems"]["A1"]["judge_threshold_exceeded"])
    rep["goal_status"] = "pending_independent_goal_acceptance"
    rep["goal_scope"] = "Protocol acceptance and automatic judge precision do not certify the user's human-quality goal. Human sample counts are reported separately; target_90_reached is retained as a false legacy completion flag."
    rep["precision_interval_method"] = "Paired-query bootstrap, 10000 draws, seed 0, percentile 95%; zero shown in a draw has rate 0 by convention."
    write_json(REPORT, rep)
    print(json.dumps(rep["systems"], ensure_ascii=False, indent=0))
    for n, c in rep["comparisons"].items():
        print(n, json.dumps(c["comparison"]["quality_gate"], ensure_ascii=False)[:900])
    print("review counted as no", n_rev, "->", REPORT)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    c = sys.argv[1] if len(sys.argv) > 1 else ""
    if c == "pool_l2":
        pool_l2(sys.argv[2])
    elif c == "rerank_l2":
        rerank_l2()
    elif c == "lists":
        lists()
    elif c == "judge":
        judge()
    elif c == "score":
        score()
    else:
        sys.exit(__doc__)
