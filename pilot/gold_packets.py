"""P7 packaging: blind judge packets from the frozen pool (pilot.pools output), 해설-hidden subset, user spot-check, adversarial set.

python -m pilot.gold_packets      # needs data/pilot/tasks_gold.parquet (written once by pilot.pools); computes NO gold metric

Judges see only (pair_id, query, candidate, 해설 if any): no system, rank, method label or catalogue (asserted below).
"""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import polars as pl

from pilot import catalogue as K
from pilot import config as C
from pilot.pools import SYSTEMS, TASKS_GOLD, nbrs_path, sha256_file

GOLD = C.ROOT / "data" / "gold"
PACKET = 40
HIDDEN_SHARE = 0.20
N_SPOT = 8
MAX_SOL = 1500
NO_SOL = "(해설 없음)"

HEADER = """# Judge packet {name}

You are judging how similar practice problems are. For each pair below decide how similar the CANDIDATE problem is to the QUERY problem, as a Korean maths teacher choosing practice material would.
Similarity is GRADED. Order of importance: INTENTION (what the problem is meant to practise) first, then the decisive TECHNIQUE. Difficulty is NOT judged.

## Procedure per pair
1. From the QUERY problem text alone, note in one line its intention ("what skill is this testing?") and decisive step.
2. Do the same for the CANDIDATE.
3. If a 해설 (worked solution) is shown for either, read it and correct steps 1-2 if needed.
4. Assign a grade:

| grade | meaning |
|---|---|
| 3 | Same intention AND same decisive technique (a teacher would assign it as direct practice of the same idea). |
| 2 | Same intention, different technique; OR same decisive technique with a closely related intention (e.g. a discriminant condition used inside a word problem). |
| 1 | Same unit/topic only; technique and intention differ (would not help practise the query's idea). |
| 0 | Different topic, or the candidate is unusable (broken OCR, missing figure, answer-key page). |

## Rules
- Same story/context alone NEVER raises the grade (same story, addition vs speed x time -> grade <= 1).
- A different story with the same intention and technique is grade 3 (the same idea across different settings).
- Intention beats technique (a sequence-limit problem that uses the sum/product-of-roots trick is a 'limit' problem first).
- isomorph = 1 when the candidate is the same template as the query with different numbers (still grade 3).
- copy = 1 when the candidate is the same problem or a near-duplicate of the query (same text, identical numbers).
- Judge each pair on its own; do not compare pairs with each other.

## Required output
One line per pair, tab-separated, no header, no other text:
`pair_id<TAB>grade<TAB>isomorph(0/1)<TAB>copy(0/1)<TAB>short reason (English)`
Write exactly {n} lines (one for every pair_id below).

---
"""


def pair_id(qid: str, cid: str, prefix: str = "P") -> str:
    return prefix + hashlib.sha256(f"pair|{qid}|{cid}".encode()).hexdigest()[:8]


def hkey(tag: str, x: str) -> str:
    return hashlib.sha256(f"{tag}|{x}".encode()).hexdigest()


def load_texts() -> tuple[dict[str, str], dict[str, str]]:
    prob = dict(pl.read_parquet(C.PILOT_DIR / "ocr_prob.parquet").select("id", "text").iter_rows())
    e = K.eligible()
    sol = {i: (b if len(b) <= MAX_SOL else b[:MAX_SOL] + " ...[truncated]") for i, b in e.select("id", "block_text").iter_rows()}
    return prob, sol


def render(pairs: list[tuple[str, str, str]], prob: dict, sol: dict, name: str, hide_sol: bool = False) -> str:
    out = [HEADER.format(name=name, n=len(pairs))]
    for pid, q, c in pairs:
        qs = NO_SOL if hide_sol or q not in sol else sol[q]
        cs = NO_SOL if hide_sol or c not in sol else sol[c]
        out.append(f"## {pid}\n**Query problem:**\n{prob[q].strip()}\n\n**Query 해설:**\n{qs}\n\n"
                   f"**Candidate problem:**\n{prob[c].strip()}\n\n**Candidate 해설:**\n{cs}\n\n---\n")
    return "\n".join(out)


def write_packets(pairs, prob, sol, outdir: Path, prefix: str, hide_sol: bool = False) -> list[str]:
    outdir.mkdir(parents=True, exist_ok=True)
    names = []
    for k in range(0, len(pairs), PACKET):
        name = f"{prefix}{k // PACKET + 1:02d}"
        (outdir / f"{name}.md").write_text(render(pairs[k:k + PACKET], prob, sol, name, hide_sol), encoding="utf-8")
        names.append(name)
    return names


def assert_blind(text: str) -> None:
    banned = [s for s in SYSTEMS + ["M_cls", "catalogue", "L*"] if s in text]
    assert not banned, f"leak in packet: {banned}"


MATH_WORD = re.compile(r"방정식|이차|일차|다항|계수|상수|제곱|인수|전개|분해|정수|자연수|유리수|실수|조건|그래프|좌표|꼭짓점|서술|오른쪽|그림|다음|구하|판별|공식|치환|완전|대입|하는|있는|같은|위의|아래|문제|하나|부분|답하시오|물음|길잡|오답|동시|만족|일정|제외|(식|수|값|합|곱|근|항|해|개수|다|니|서|고|지|면|며|여|며|시키|으|인|한)$")


def adversarial(prob: dict, gold_ids: set[str], n_each: int = 20) -> tuple[list, list[dict]]:
    """Story = rare Hangul content words (document frequency <= 1.5% of all problems, math vocabulary removed); method = agreed labels_claude label."""
    lab = pl.read_parquet(C.PILOT_DIR / "labels_claude.parquet").filter(pl.col("agree") & (pl.col("method") != "기타"))
    method = {i: m for i, m in lab.select("id", "method").iter_rows() if i not in gold_ids and len(prob.get(i, "")) >= 40}
    tok = {i: {re.sub(r"[의을를이가은는에로과와도인한]$", "", w) for w in re.findall(r"[가-힣]{3,}", t)} for i, t in prob.items()}
    df = Counter(w for s in tok.values() for w in s)
    limit = 0.015 * len(tok)
    story = {i: {w for w in tok[i] if df[w] <= limit and len(w) >= 2 and not MATH_WORD.search(w)} for i in method}
    ids = sorted(method, key=lambda i: hkey("adv", i))
    same_story, diff_story = [], []
    used_s, used_s2, used_d = set(), set(), set()
    per_m: Counter = Counter()
    for a in ids:
        for b in ids:
            if a == b:
                continue
            sh = story[a] & story[b]
            if (len(same_story) < n_each and a not in used_s and b not in used_s2 and method[a] != method[b] and len(sh) >= 2
                    and len(sh) / max(1, len(story[a] | story[b])) <= 0.8):
                same_story.append((a, b, len(sh)))
                used_s.add(a); used_s2.add(b)
            if (len(diff_story) < n_each and a not in used_d and b not in used_d and method[a] == method[b] and not sh
                    and per_m[method[a]] < 3 and len(story[a]) >= 2 and len(story[b]) >= 2):
                diff_story.append((a, b, 0))
                used_d |= {a, b}
                per_m[method[a]] += 1
        if len(same_story) >= n_each and len(diff_story) >= n_each:
            break
    key = [{"pair_id": pair_id(a, b, "A"), "query_id": a, "cand_id": b, "kind": "same_story_diff_method", "expect": "grade<=1",
            "method_q": method[a], "method_c": method[b], "n_shared_story_tokens": n, "shared": sorted(story[a] & story[b])} for a, b, n in same_story]
    key += [{"pair_id": pair_id(a, b, "A"), "query_id": a, "cand_id": b, "kind": "diff_story_same_method", "expect": "grade==3",
             "method_q": method[a], "method_c": method[b], "n_shared_story_tokens": n} for a, b, n in diff_story]
    pairs = sorted(((k["pair_id"], k["query_id"], k["cand_id"]) for k in key), key=lambda p: hkey("advorder", p[0]))
    return pairs, key


def main() -> None:
    GOLD.mkdir(parents=True, exist_ok=True)
    prob, sol = load_texts()
    cands = json.loads(C.GOLD_CANDS.read_text(encoding="utf-8"))
    gold_ids = set(cands["in_unit"]) | set(cands["probes"])
    pool = pl.read_parquet(TASKS_GOLD).sort("order")
    # 1. tasks_gold (data/gold) with pair_id; sha256 of the L* neighbours file recorded
    pool = pool.with_columns(pl.struct("qid", "cid").map_elements(lambda s: pair_id(s["qid"], s["cid"]), return_dtype=pl.String).alias("pair_id"))
    assert pool["pair_id"].n_unique() == pool.height
    tg = pool.select(pl.col("qid").alias("query_id"), pl.col("cid").alias("cand_id"), "pair_id", "order")
    tg = tg.with_columns(pl.lit(sha256_file(nbrs_path("L_txt"))).alias("nbrs_L_txt_sha256"))
    tg.write_parquet(GOLD / "tasks_gold.parquet")
    pairs = [(r["pair_id"], r["query_id"], r["cand_id"]) for r in tg.iter_rows(named=True)]
    # 2. packets
    names = write_packets(pairs, prob, sol, GOLD / "packets", "g")
    # 3. 해설-hidden subset: 20% of all pairs, chosen by hash among pairs where either side has a 해설 (hiding is a no-op otherwise)
    with_sol = [p for p in pairs if p[1] in sol or p[2] in sol]
    n_hide = round(HIDDEN_SHARE * len(pairs))
    hidden = sorted(sorted(with_sol, key=lambda p: hkey("solhidden", p[0]))[:n_hide], key=lambda p: hkey("hshuffle", p[0]))
    (GOLD / "solhidden_ids.json").write_text(json.dumps({"rule": "sha256('solhidden|'+pair_id) order, first round(0.2*N) among pairs with a solution on either side",
                                                         "n_pairs": len(pairs), "n_with_sol": len(with_sol), "pair_ids": [p[0] for p in hidden]}, indent=1), encoding="utf-8")
    hnames = write_packets(hidden, prob, sol, GOLD / "packets_h", "h", hide_sol=True)
    # 4. user spot-check: 8 primary in-unit queries by hash order; union of L_txt and C_co top-5
    spot_q = sorted(cands["primary_36"], key=lambda q: hkey("spot", q))[:N_SPOT]
    pid = {(q, c): p for p, q, c in pairs}
    spot = []
    for q in spot_q:
        seen: list[str] = []
        for s in ("L_txt", "C_co"):
            top = pl.read_parquet(nbrs_path(s)).filter((pl.col("qid") == q) & (pl.col("rank") <= 5) & (pl.col("cid") != q)).sort("rank")
            seen += [c for c in top["cid"] if c not in seen]
        spot += [{"query_id": q, "cand_id": c, "pair_id": pid[(q, c)]} for c in seen]
    (GOLD / "user_spot.json").write_text(json.dumps(spot, indent=1), encoding="utf-8")
    # 5. adversarial
    apairs, akey = adversarial(prob, gold_ids)
    anames = write_packets(apairs, prob, sol, GOLD / "packets", "adv")
    assert anames == ["adv01"], anames
    (GOLD / "packets" / "adv01.md").replace(GOLD / "packets" / "adv.md")
    (GOLD / "adv_key.json").write_text(json.dumps(akey, indent=1, ensure_ascii=False), encoding="utf-8")
    for f in list((GOLD / "packets").glob("*.md")) + list((GOLD / "packets_h").glob("*.md")):
        assert_blind(f.read_text(encoding="utf-8"))
    print(json.dumps({"queries": tg["query_id"].n_unique(), "pairs": tg.height, "mean_pool": tg.height / tg["query_id"].n_unique(),
                      "packets": len(names), "hidden_pairs": len(hidden), "hidden_packets": len(hnames), "spot_pairs": len(spot),
                      "adv_pairs": len(akey), "adv_same_story": sum(k["kind"] == "same_story_diff_method" for k in akey),
                      "pairs_with_sol": len(with_sol)}))


if __name__ == "__main__":
    main()
