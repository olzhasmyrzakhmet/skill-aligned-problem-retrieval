"""Blind model adjudication, by the user's instruction 2026-11-05: "отмечай все сам, я не буду". Never written as the user's answers.

python -m bank.idea_a_adjudicate packet     shuffled anonymous chunks and the rule text for fresh agents; the id map stays outside the chunk folder
python -m bank.idea_a_adjudicate score      results/pilot/idea_a_adjudication.json

Pairs: check (the user's answers exist, this measures how well the adjudicator stands in for the user), the frozen 40 sample and open reviews, the H1 pairs, the reserve.
The evaluator's answer file answers/test_review.json stays absent, so its human check stays incomplete.
"""
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl

from bank import idea_a as I
from bank import idea_a_bank as B
from bank import idea_a_eval as E
from bank import idea_a_h1 as H
from bank.idea_a_metrics import evaluate_systems
from pilot import config as C

ROOT = C.ROOT
DIR = I.OUT / "adjudication"
PACKET = DIR / "packet"
MAP = DIR / "id_map.json"
REPORT = ROOT / "results" / "pilot" / "idea_a_adjudication.json"
CHUNK = 50
YES = {"exact", "ok"}
VERDICTS = {"exact", "ok", "no", "review"}
RELATIONS = {"copy", "story", "apply", "none"}


def norm_relation(verdict: str, relation: str) -> str:
    return relation if verdict in YES else "none"


def parse_answers(text: str) -> dict[str, dict]:
    """Lines: P001<TAB>verdict<TAB>relation<TAB>difficulty<TAB>reason. Unknown values raise, so nothing is silently dropped."""
    out = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        f = line.split("\t")
        if len(f) < 4 or not re.fullmatch(r"P\d{3}", f[0].strip()):
            raise ValueError(f"bad line: {line[:60]}")
        pid, v, r = f[0].strip(), f[1].strip(), f[2].strip()
        if v not in VERDICTS or r not in RELATIONS or pid in out:
            raise ValueError(f"bad values: {line[:60]}")
        if v in YES and r == "none":
            raise ValueError(f"yes without relation: {line[:60]}")
        out[pid] = {"verdict": v, "relation": norm_relation(v, r), "difficulty": f[3].strip(), "reason": "\t".join(f[4:]).strip()}
    return out


def kappa(a: list[bool], b: list[bool]) -> float:
    return I.kappa(a, b)


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if not n:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def packet() -> None:
    sets: dict[tuple[str, str], list[str]] = {}
    for p in json.loads((I.OUT / "check_pairs.json").read_text(encoding="utf-8")):
        sets.setdefault((p["qid"], p["cid"]), []).append("check")
    manifest = json.loads((E.OUT / "test_human_manifest.json").read_text(encoding="utf-8"))
    for q, c in manifest["sample_pairs"]:
        sets.setdefault((q, c), []).append("sample")
    for q, c in manifest["review_pairs"]:
        sets.setdefault((q, c), []).append("review")
    for p in json.loads((I.OUT / "h1_pairs.json").read_text(encoding="utf-8")):
        sets.setdefault((p["qid"], p["cid"]), []).append("h1")
    for p in json.loads((I.OUT / "reserve_pairs.json").read_text(encoding="utf-8")):
        sets.setdefault((p["qid"], p["cid"]), []).append("reserve")
    pairs = sorted(sets)
    random.Random(20261105).shuffle(pairs)
    ctx = I.load_ctx()
    ids = {p: f"P{k:03d}" for k, p in enumerate(pairs, 1)}
    PACKET.mkdir(parents=True, exist_ok=True)
    for k in range(0, len(pairs), CHUNK):
        lines = []
        for q, c in pairs[k:k + CHUNK]:
            lines.append(f"===== {ids[(q, c)]}\nTAUGHT PROBLEM (semester {ctx['sem'][q]}, unit {ctx['minor'][q]}; image {I.crop_path(q)}):\n{I.problem(ctx, q)}\n\nCANDIDATE (semester {ctx['sem'][c]}, unit {ctx['minor'][c]}; image {I.crop_path(c)}):\n{I.problem(ctx, c)}\n")
        (PACKET / f"chunk_{k // CHUNK + 1}.txt").write_text("\n".join(lines), encoding="utf-8")
    MAP.write_text(json.dumps([{"pid": ids[p], "qid": p[0], "cid": p[1], "sets": sets[p]} for p in pairs], indent=0), encoding="utf-8")
    # calibration: the user's own rulings on the tune set; never the check set, which this measures
    tune = {p["pid"]: p for p in json.loads((I.OUT / "tune_pairs.json").read_text(encoding="utf-8"))}
    ans = json.loads((I.OUT / "answers" / "tune.json").read_text(encoding="utf-8"))["answers"]
    cal = []
    for a in ans:
        p = tune[a["pid"]]
        cal.append(f"--- {a['verdict']} / {a.get('relation', 'none')}\nTAUGHT: {I.problem(ctx, p['qid'])[:700]}\nCANDIDATE: {I.problem(ctx, p['cid'])[:700]}\nOwner's comment: {a.get('comment', '')[:300]}\n")
    (PACKET / "calibration_owner_rulings.txt").write_text("\n".join(cal), encoding="utf-8")
    brain = (ROOT / "SOLUTION_BRAIN.md").read_text(encoding="utf-8")
    start, end = brain.index("### 6.2. Определение сходства для Идеи А"), brain.index("### 6.5. Выдача первой версии")
    rules = brain[start:end]
    leak = re.findall(r"\bC0\d\d\b", rules)
    if leak:
        raise SystemExit(f"check-set rulings in the rule text: {leak[:5]}")
    (PACKET / "rules.md").write_text(rules, encoding="utf-8")
    print("pairs", len(pairs), "chunks", math.ceil(len(pairs) / CHUNK), {s: sum(s in v for v in sets.values()) for s in ("check", "sample", "review", "h1", "reserve")})


def load_answers() -> dict[tuple[str, str], dict]:
    id_map = json.loads(MAP.read_text(encoding="utf-8"))
    got: dict[str, dict] = {}
    for f in sorted(DIR.glob("answers_*.tsv")):
        got |= parse_answers(f.read_text(encoding="utf-8"))
    lost = [m["pid"] for m in id_map if m["pid"] not in got]
    if lost:
        raise SystemExit(f"{len(lost)} pairs unanswered, for example {lost[:5]}")
    return {(m["qid"], m["cid"]): got[m["pid"]] for m in id_map}


def compare(set_name: str, answers: list[dict], pairs: list[dict], adj: dict) -> dict:
    by = {a["pid"]: a for a in answers}
    rows = [(by[p["pid"]]["verdict"], adj[(p["qid"], p["cid"])]["verdict"]) for p in pairs]
    sure = [(u, a) for u, a in rows if u != "review"]
    both = [(u, a) for u, a in sure if a != "review"]
    return {"set": set_name, "pairs": len(rows), "user_review": len(rows) - len(sure), "adjudicator_review_on_resolved": len(sure) - len(both),
            "kappa_yes_no": round(kappa([u in YES for u, a in sure], [a in YES for u, a in sure]), 3), "agree_yes_no": round(sum((u in YES) == (a in YES) for u, a in sure) / len(sure), 3),
            "kappa_exact": round(kappa([u == "exact" for u, a in sure], [a == "exact" for u, a in sure]), 3),
            "user_yes_share": round(sum(u in YES for u, a in sure) / len(sure), 3), "adjudicator_yes_share": round(sum(a in YES for u, a in sure) / len(sure), 3)}


def score() -> None:
    adj = load_answers()
    check = json.loads((I.OUT / "check_pairs.json").read_text(encoding="utf-8"))
    user_check = json.loads((I.OUT / "answers" / "check.json").read_text(encoding="utf-8"))["answers"]
    independent = [a for a in user_check if a["pid"] not in ("C018", "C021", "C048", "C064")]
    rep = {"kind": "Blind model adjudication by fresh Claude agents, delegated by the user. Not a human check.",
           "agreement_with_user_check": compare("check", user_check, check, adj)}
    # systems: frozen sample
    L = json.loads(E.LISTS.read_text(encoding="utf-8"))
    tq = E.test_queries()
    manifest = json.loads((E.OUT / "test_human_manifest.json").read_text(encoding="utf-8"))
    sample = {tuple(p) for p in manifest["sample_pairs"]}
    rep["sample_by_system"] = {}
    for s, ls in L.items():
        ps = [(q, c) for q, v in ls.items() for c in v if (q, c) in sample]
        y = sum(adj[p]["verdict"] in YES for p in ps)
        rep["sample_by_system"][s] = {"pairs": len(ps), "yes": y, "share": round(y / max(1, len(ps)), 4), "wilson95": wilson(y, len(ps))}
    all_sample = sorted(sample)
    y = sum(adj[p]["verdict"] in YES for p in all_sample)
    rep["sample_all"] = {"pairs": len(all_sample), "yes": y, "share": round(y / len(all_sample), 4), "wilson95": wilson(y, len(all_sample))}
    # H1: every adjudicated pair of A1's exact-only lists
    labels = {(r["qid"], r["cid"]): r for r in pl.read_parquet(E.RES_L2).iter_rows(named=True)}
    exact = H.exact_only(L["A1"], labels)
    ps = [(q, c) for q, v in exact.items() for c in v if (q, c) in adj]
    y = sum(adj[p]["verdict"] in YES for p in ps)
    ex = sum(adj[p]["verdict"] == "exact" for p in ps)
    rep["h1_A1_exact_only"] = {"pairs": len(ps), "of_shown": sum(len(v) for v in exact.values()), "yes": y, "adjudicator_exact": ex, "no": sum(adj[p]["verdict"] == "no" for p in ps), "review": sum(adj[p]["verdict"] == "review" for p in ps),
                               "share": round(y / max(1, len(ps)), 4), "wilson95": wilson(y, len(ps)), "reached_0_90": y / max(1, len(ps)) >= 0.90, "lower_bound_reached_0_90": wilson(y, len(ps))[0] >= 0.90}
    # the same review of the kept system's exact-only lists, and query-level intervals: the pairs of one query are not independent
    a0_labels = {(r["qid"], r["cid"]): r for r in pl.read_parquet(B.RES).iter_rows(named=True)}
    a0_exact = H.exact_only(L["A0"], a0_labels)
    ps0 = [(q, c) for q, v in a0_exact.items() for c in v if (q, c) in adj]
    y0 = sum(adj[p]["verdict"] in YES for p in ps0)
    rep["h1_A0_exact_only"] = {"pairs": len(ps0), "of_shown": sum(len(v) for v in a0_exact.values()), "yes": y0, "share": round(y0 / max(1, len(ps0)), 4), "wilson95": wilson(y0, len(ps0)), "shared_with_A1_pairs": len(set(ps0) & set(ps))}
    for name, pairs_ in (("h1_A1_exact_only", ps), ("h1_A0_exact_only", ps0)):
        qs = {q for q, _ in pairs_}
        all_yes = sum(all(adj[p]["verdict"] in YES for p in pairs_ if p[0] == q) for q in qs)
        rep[name] |= {"queries": len(qs), "query_level_wilson95": wilson(all_yes, len(qs))}
    # judge against adjudicator on the same pairs
    judge = {(r["qid"], r["cid"]): r for r in pl.read_parquet(E.RES_J).iter_rows(named=True)}
    common = [p for p in adj if p in judge and adj[p]["verdict"] != "review"]
    rep["judge_vs_adjudicator"] = {"pairs": len(common), "kappa_yes_no": round(kappa([judge[p]["verdict"] in YES for p in common], [adj[p]["verdict"] in YES for p in common]), 3),
                                   "agree": round(sum((judge[p]["verdict"] in YES) == (adj[p]["verdict"] in YES) for p in common) / max(1, len(common)), 3)}
    # the reserve: labeler v3, blind, against the adjudicator
    res = json.loads((I.OUT / "reserve_pairs.json").read_text(encoding="utf-8"))
    lab = {}
    for x in (I.OUT / "reserve_label_haiku_low.jsonl").read_text(encoding="utf-8").splitlines():
        if x.strip():
            r = json.loads(x)
            lab[r["pid"]] = r
    pairs = [(p, adj[(p["qid"], p["cid"])]["verdict"], lab[p["pid"]]["verdict"]) for p in res]
    sure = [(a, l) for _, a, l in pairs if a != "review"]
    rep["reserve_labeler_v3_vs_adjudicator"] = {"pairs": len(pairs), "adjudicator_review": len(pairs) - len(sure), "kappa_yes_no": round(kappa([a in YES for a, l in sure], [l in YES for a, l in sure]), 3),
                                                "labeler_exact_precision": round(sum(a in YES for a, l in sure if l == "exact") / max(1, sum(l == "exact" for a, l in sure)), 3), "labeler_exact_n": sum(l == "exact" for a, l in sure),
                                                "labeler_yes_precision": round(sum(a in YES for a, l in sure if l in YES) / max(1, sum(l in YES for a, l in sure)), 3), "labeler_yes_n": sum(l in YES for a, l in sure)}
    # frozen comparison with judge reviews resolved by the adjudicator, instead of counted as no
    rows = pl.read_parquet(E.RES_J).to_dicts()
    J = {}
    for r in rows:
        k = (r["qid"], r["cid"])
        v, rel = r["verdict"], r["relation"]
        if v == "review":
            v, rel = adj[k]["verdict"], adj[k]["relation"]
            if v == "review":
                v, rel = "no", "none"
        J[k] = {"verdict": E.VERDICT_RU[v], "relation": E.RELATION_RU.get(rel)}
    fam = E.families()
    rep["comparisons_reviews_resolved_by_adjudicator"] = {}
    for name, base, cand in (("main_A1_vs_A0", "A0", "A1"), ("second_B1_vs_B0", "B0", "B1")):
        c = evaluate_systems(tq, {base: L[base], cand: L[cand]}, J, baseline=base, candidate=cand, canonical_groups=fam)["comparison"]
        rep["comparisons_reviews_resolved_by_adjudicator"][name] = {"mean_yes_at_5": c["metrics"]["mean_yes_at_5"], "gate": c["quality_gate"]}
    rep["systems_yes_share_reviews_resolved"] = {s: round(sum(J[(q, c)]["verdict"] in ("точно", "допустимо") for q, v in ls.items() for c in v) / max(1, sum(len(v) for v in ls.values())), 4) for s, ls in L.items()}
    REPORT.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    c = sys.argv[1] if len(sys.argv) > 1 else ""
    if c == "packet":
        packet()
    elif c == "score":
        score()
    else:
        sys.exit(__doc__)
