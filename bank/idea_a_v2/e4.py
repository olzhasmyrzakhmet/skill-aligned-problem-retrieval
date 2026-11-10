"""Experiment E4 of the master plan: a pair verifier on Qwen3-Reranker-0.6B, trained on Colab on the existing v3 labels.

python -m bank.idea_a_v2.e4 pack      data/colab/e4.zip, results/idea_a_v2/e4_pack.json; no network
python -m bank.idea_a_v2.e4 runner    prints the notebook cells
python -m bank.idea_a_v2.e4 score F   F = the scores file from Colab -> results/idea_a_v2/e4_dev.json

Training rows come from the conflict-filtered corpus. Every reserved query family, eval19 sets included, is removed from both sides. Labels are silver (the labeler failed its check).
Scored but never trained on: the owner's tune and check pairs, the blind adjudication pairs, the dev pools. eval19_v2_cal and eval19_v2_final are not in the package.
"""
import hashlib
import json
import random
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import polars as pl

from bank import idea_a as I
from bank import idea_a_bank as B
from bank.fetch import BANK
from bank.idea_a_train import RAW_DIR, families
from bank.idea_a_training import discover_exclusions
from pilot import config as C

ROOT = C.ROOT
ZIP = ROOT / "data" / "colab" / "e4.zip"
CORPUS = ROOT / "results" / "overnight_20261105" / "label_corpus" / "conflict_filtered" / "rerank_a_training_conflict_filtered_v1.parquet"
M6 = BANK / "idea_a_v2" / "m6"
REPORT = ROOT / "results" / "idea_a_v2" / "e4_dev.json"
YES = {"exact", "ok"}
SEED = 20261105
N_PER_CLASS = 12000
CAP_PER_QUERY = 4
INSTRUCTION = ("The Query is a school maths problem a teacher has just taught. Decide whether the Document fits as homework right after it: it must consolidate the same central skill, "
               "and any extra actions must be background the student already has. Shared story, formula shape or a stray step is not enough. A different technique under the same principle is fine.")


def h(*x: str) -> str:
    return hashlib.sha256("|".join((str(SEED),) + x).encode()).hexdigest()


def choose_training(rows: list[dict], n_per_class: int = N_PER_CLASS, cap: int = CAP_PER_QUERY) -> list[dict]:
    """Balanced classes, at most `cap` per class per query, in hash order, so no single query dominates."""
    by: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in rows:
        by[(r["qid"], int(r["verdict"] in YES))].append(r)
    picked: dict[int, list[dict]] = {0: [], 1: []}
    for (q, y), rs in by.items():
        picked[y] += sorted(rs, key=lambda r: h(r["qid"], r["cid"]))[:cap]
    out = []
    for y in (0, 1):
        out += sorted(picked[y], key=lambda r: h("c", r["qid"], r["cid"]))[:n_per_class]
    random.Random(SEED).shuffle(out)
    return out


def scored_pairs() -> dict[tuple[str, str], list[str]]:
    """Every pair scored for development, with the sets it belongs to."""
    out: dict[tuple[str, str], list[str]] = defaultdict(list)
    for name in ("tune", "check", "reserve", "h1"):
        for p in json.loads((I.OUT / f"{name}_pairs.json").read_text(encoding="utf-8")):
            out[(p["qid"], p["cid"])].append(name)
    manifest = json.loads((I.OUT / "test_human_manifest.json").read_text(encoding="utf-8"))
    for q, c in manifest["sample_pairs"] + manifest["review_pairs"]:
        out[(q, c)].append("eval17_sample")
    return out


def dev_pool() -> dict[str, list[str]]:
    qs = set(json.loads((BANK / "eval19_v2_dev" / "queries.json").read_text(encoding="utf-8")))
    out = {q: list(c) for q, c in B.pool_dict().items() if q in qs}
    for q, c in pl.read_parquet(M6 / "pool_b.parquet").sort(["qid", "z_rank"]).select("qid", "cid").iter_rows():
        if c not in out[q]:
            out[q].append(c)
    return out


def pack() -> None:
    items = pl.read_parquet(BANK / "items.parquet")
    fam = B.text_families(families(items, sorted(RAW_DIR.glob("*.parquet"))))
    held, _ = discover_exclusions(BANK)
    held_fam = {fam.get(i, i) for i in held}
    corpus = pl.read_parquet(CORPUS).select("qid", "cid", "verdict").to_dicts()
    clean = [r for r in corpus if r["verdict"] != "review" and fam.get(r["qid"], r["qid"]) not in held_fam and fam.get(r["cid"], r["cid"]) not in held_fam and fam.get(r["qid"], r["qid"]) != fam.get(r["cid"], r["cid"])]
    train = choose_training(clean)
    assert not {fam.get(i, i) for r in train for i in (r["qid"], r["cid"])} & held_fam
    pairs = scored_pairs()
    pool = dev_pool()
    for q, cs in pool.items():
        for c in cs:
            pairs[(q, c)].append("dev_pool")
    trained = {(r["qid"], r["cid"]) for r in train}
    assert not trained & set(pairs)  # nothing scored for development was trained on
    closed = set()
    for s in ("eval19_v2_cal", "eval19_v2_final"):
        closed |= set(json.loads((BANK / s / "queries.json").read_text(encoding="utf-8")))
    assert not {q for q, _ in pairs} & closed
    ctx = I.load_ctx()
    ids = sorted({i for r in train for i in (r["qid"], r["cid"])} | {i for p in pairs for i in p})
    texts = {i: I.problem(ctx, i) for i in ids}
    job = {"instruction": INSTRUCTION, "texts": texts, "train": [[r["qid"], r["cid"], int(r["verdict"] in YES)] for r in train], "score": [[q, c] for q, c in sorted(pairs)]}
    ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("job.json", json.dumps(job, ensure_ascii=False))
    (ROOT / "results" / "idea_a_v2" / "e4_pack.json").write_text(json.dumps({"corpus_rows": len(corpus), "after_exclusions": len(clean), "train": len(train), "train_yes": sum(x[2] for x in job["train"]), "train_queries": len({r["qid"] for r in train}), "scored_pairs": len(pairs), "texts": len(texts), "zip_mb": round(ZIP.stat().st_size / 1e6, 1), "zip_sha256": hashlib.sha256(ZIP.read_bytes()).hexdigest(), "instruction": INSTRUCTION, "corpus_silver": True}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.loads((ROOT / "results" / "idea_a_v2" / "e4_pack.json").read_text(encoding="utf-8")))


def auc(y: list[int], s: list[float]) -> float | None:
    """Probability that a random positive outranks a random negative; ties count half."""
    pos = [v for t, v in zip(y, s) if t]
    neg = [v for t, v in zip(y, s) if not t]
    if not pos or not neg:
        return None
    o = sorted((v, t) for v, t in zip(s, y))
    rank, i, total = {}, 0, 0.0
    while i < len(o):
        j = i
        while j < len(o) and o[j][0] == o[i][0]:
            j += 1
        for k in range(i, j):
            if o[k][1]:
                total += (i + j + 1) / 2
        i = j
    return round((total - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)), 4)


def curve(y: list[int], s: list[float], cuts=(0.25, 0.5, 0.75)) -> dict:
    """Share of yes among pairs kept when only the top share by score is kept."""
    order = sorted(range(len(s)), key=lambda k: -s[k])
    return {f"top_{int(c * 100)}": round(sum(y[k] for k in order[:max(1, int(len(order) * c))]) / max(1, int(len(order) * c)), 4) for c in cuts}


def load_gold() -> dict[str, dict[tuple[str, str], bool]]:
    gold: dict[str, dict[tuple[str, str], bool]] = {"owner_tune": {}, "owner_check": {}, "blind_adjudication": {}, "dev_silver": {}}
    for name, key in (("tune", "owner_tune"), ("check", "owner_check")):
        pairs = {r["pid"]: (r["qid"], r["cid"]) for r in json.loads((I.OUT / f"{name}_pairs.json").read_text(encoding="utf-8"))}
        for a in json.loads((I.OUT / "answers" / f"{name}.json").read_text(encoding="utf-8"))["answers"]:
            if a["verdict"] != "review":
                gold[key][pairs[a["pid"]]] = a["verdict"] in YES
    from bank.idea_a_adjudicate import load_answers
    for k, v in load_answers().items():
        if v["verdict"] != "review":
            gold["blind_adjudication"][k] = v["verdict"] in YES
    for name in ("z", "b"):
        for line in (M6 / name / "rerank_raw.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if not r.get("ok"):
                continue
            q = r["id"]
            cands = pools_for(name, q)
            got = I.parse_reply(r["text"], len(cands))
            if got is None:
                continue
            for k, cid in enumerate(cands, 1):
                v = got["rows"][k]["verdict"]
                if v != "review":
                    gold["dev_silver"].setdefault((q, cid), v in YES)
    return gold


_POOLS: dict[str, dict[str, list[str]]] = {}


def pools_for(name: str, q: str) -> list[str]:
    if name not in _POOLS:
        if name == "z":
            _POOLS[name] = B.pool_dict()
        else:
            out: dict[str, list[str]] = {}
            for a, c in pl.read_parquet(M6 / "pool_b.parquet").sort(["qid", "z_rank"]).select("qid", "cid").iter_rows():
                out.setdefault(a, []).append(c)
            _POOLS[name] = out
    return _POOLS[name][q]


def score(path: str) -> None:
    d = json.loads(zipfile.ZipFile(path).read("scores.json"))
    pairs = [tuple(p) for p in d["pairs"]]
    base, trained = dict(zip(pairs, d["base"])), dict(zip(pairs, d["trained"]))
    rep = {"kind": "Development only. Owner answers were used to write labeler prompts and came mostly from reviewed drafts; adjudication is a model. Not a final result.",
           "train": {k: d[k] for k in ("updates", "seen", "stopped", "train_s", "loss_first_200", "loss_last_200", "lr", "revision")}, "sets": {}}
    for name, g in load_gold().items():
        ks = [k for k in g if k in base]
        if not ks:
            continue
        y = [int(g[k]) for k in ks]
        b, t = [base[k] for k in ks], [trained[k] for k in ks]
        rep["sets"][name] = {"pairs": len(ks), "yes_share": round(sum(y) / len(y), 3), "auc_base": auc(y, b), "auc_trained": auc(y, t), "base": curve(y, b), "trained": curve(y, t)}
    REPORT.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    c = sys.argv[1] if len(sys.argv) > 1 else ""
    if c == "pack":
        pack()
    elif c == "score":
        score(sys.argv[2])
    else:
        sys.exit(__doc__)
