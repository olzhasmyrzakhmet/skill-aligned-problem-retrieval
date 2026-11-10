"""Simulated-student transfer test: a similarity check that does not use a grading rubric (deviation 102).

Does seeing the worked solution of A raise a weak solver's chance of answering B correctly, compared with the worked solution of a random
problem from B's own unit? The ground truth is the database answer of B. No judge is involved.

python -m bank.transfer_test pairs      # judged pairs of the development sets, usable answers, controls
python -m bank.transfer_test baseline   # no-hint accuracy only: checks the solver is not at its ceiling, before any uplift exists
python -m bank.transfer_test run        # worked solutions, hint conditions
python -m bank.transfer_test report     # results/pilot/transfer_test.json
"""
import hashlib
import json
import re
import sys

import numpy as np
import polars as pl

from bank import eval as ev
from bank import rerank
from bank.fetch import BANK
from bank.precision_fix import EVAL4, category, dev_frame, judged_lookup, load_queries
from pilot import config as C

OUT = BANK / "transfer"
RES = C.ROOT / "results" / "pilot" / "transfer_test.json"
ev.EVAL = OUT
ev.USAGE = OUT / "usage.jsonl"
ev.CAP_USD = 4.0
ev.EST_USD |= {"student": 0.0001, "solve": 0.0006}
MODEL = rerank.MODEL
REPS = 3
UNITS = ["cm²", "cm³", "km²", "m²", "mm²", "km/h", "m/s", "kg", "cm", "km", "mm", "m", "g", "L", "mL", "개", "명", "원", "살", "번", "cm", "분", "초", "시간", "일", "%", "°", "도", "가지", "쪽", "권", "마리", "자루", "배"]
SOLVE = "다음 중학교 수학 문제를 간결하게 풀이하세요. 핵심 단계만 120단어 이내로 쓰고 마지막 줄에 답을 쓰세요.\n\n문제:\n{p}"
ASK = ("다음 수학 문제의 최종 답만 쓰세요. 풀이나 설명은 쓰지 마세요. 객관식이면 정답 번호만 쓰세요.\n\n문제:\n{b}")
ASK_HINT = ("먼저 아래 풀이 예시를 읽으세요.\n\n예시 문제:\n{a}\n\n예시 풀이:\n{s}\n\n이제 다음 수학 문제의 최종 답만 쓰세요. 풀이나 설명은 쓰지 마세요. 객관식이면 정답 번호만 쓰세요.\n\n문제:\n{b}")


def h(*x: str) -> str:
    return hashlib.sha256("|".join(x).encode()).hexdigest()


def norm(s: str | None) -> str:
    """Comparable form of a single short answer."""
    if not s:
        return ""
    s = s.strip().splitlines()[-1] if s.strip() else ""
    s = s.replace("$", "").replace(" ", "").replace("\\,", "").replace("\\left", "").replace("\\right", "").replace("\\dfrac", "\\frac")
    s = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"√\1", s)
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", s)
    s = s.replace("\\ge", "≥").replace("\\le", "≤").replace("\\pi", "π").replace("\\times", "×").replace("−", "-").replace("^2", "²").replace("^3", "³")
    s = re.sub(r"^(답|정답)[:：]?", "", s).rstrip(".")
    for _ in range(2):
        for u in sorted(UNITS, key=len, reverse=True):
            if s.endswith(u) and re.search(r"[\d)π]", s[: -len(u)] or ""):
                s = s[: -len(u)]
                break
    if s.startswith("(") and s.endswith(")") and s.count("(") == 1:
        s = s[1:-1]
    s = re.sub(r"^[a-zA-Z]=", "", s)
    return s.lower()


def mcq_digit(s: str | None) -> str:
    if not s:
        return ""
    circled = "①②③④⑤"
    for ch in s:
        if ch in circled:
            return str(circled.index(ch) + 1)
    m = re.search(r"[1-5]", s)
    return m.group(0) if m else ""


def usable_answer(ans: str | None, typ: str | None) -> tuple[str, str] | None:
    """(kind, normalised) for a single checkable answer; None for multi-part answers, lists and essays."""
    if not ans:
        return None
    a = ans.strip()
    m = re.fullmatch(r"\[MCQ([1-5])\]", a)
    if m:
        return ("mcq", m.group(1))
    if a in "①②③④⑤" and len(a) == 1:
        return ("mcq", str("①②③④⑤".index(a) + 1))
    if typ == "ESSAY" or a.startswith("(1)") or "," in a or "MCQ" in a or len(a) > 40 or "\n" in a:
        return None
    n = norm(a)
    return ("short", n) if n else None


def reply_text(reply: str) -> str:
    """The solver answers in one JSON field, so it cannot reason before answering."""
    try:
        return str(json.loads(reply)["answer"])
    except (ValueError, KeyError, TypeError):
        return reply


def correct(reply: str, key: tuple[str, str]) -> bool:
    reply = reply_text(reply)
    return mcq_digit(reply) == key[1] if key[0] == "mcq" else norm(reply) == key[1]


def build_pairs() -> dict:
    items = pl.read_parquet(BANK / "items.parquet")
    keys = {r["id"]: usable_answer(r["answer"], r["type"]) for r in items.select("id", "answer", "type").iter_rows(named=True)}
    unit = dict(items.select("id", "minorUnit").iter_rows())
    dup = dict(items.select("id", "dup_group").iter_rows())
    text, nbrs = rerank.load_inputs(None)
    d = dev_frame()
    rows = [{"qid": r["qid"], "cid": r["cid"], "cat": r["cat"], "final": r["final"], "set": r["set"]} for r in d.iter_rows(named=True)]
    lists = json.loads((EVAL4 / "rankings.json").read_text(encoding="utf-8"))
    J = judged_lookup(ev.pairs_of(lists), [EVAL4 / "judg" / "test"])
    seen = {(r["qid"], r["cid"]) for r in rows}
    for q in load_queries():
        for s in ("R20", "R20+D"):
            for c in lists[s].get(q, []):
                if (q, c) not in seen and (q, c) in J:
                    seen.add((q, c))
                    rows.append({"qid": q, "cid": c, "cat": category(J[(q, c)]["final"], J[(q, c)]["y_or"]), "final": J[(q, c)]["final"], "set": "eval4"})
    by_unit: dict[str, list[str]] = {}
    for i in text:
        if keys.get(i) is not None and unit.get(i):
            by_unit.setdefault(unit[i], []).append(i)
    out, skipped = [], {"no_key": 0, "same_answer": 0, "no_control": 0, "copy": 0}
    for r in rows:
        q, c = r["qid"], r["cid"]
        if keys.get(c) is None or q not in text or c not in text:
            skipped["no_key"] += 1
            continue
        if dup.get(q) is not None and dup.get(q) == dup.get(c):
            skipped["copy"] += 1
            continue
        if keys.get(q) == keys[c] and keys[c][0] == "short":
            skipped["same_answer"] += 1
            continue
        near = {x for x, _ in nbrs.get(c, [])} | {x for x, _ in nbrs.get(q, [])}
        pool = sorted((x for x in by_unit.get(unit.get(c), []) if x not in near and x not in (q, c) and (dup.get(x) is None or dup.get(x) != dup.get(c))),
                      key=lambda x: h("ctrl", q, c, x))
        if not pool:
            skipped["no_control"] += 1
            continue
        out.append(r | {"ctrl": pool[0], "kind": keys[c][0], "key": keys[c][1]})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pairs.json").write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
    cats = {k: sum(x["cat"] == k for x in out) for k in ("good", "template", "wrong")}
    print("rows", len(rows), "usable", len(out), cats, "kinds", {k: sum(x["kind"] == k for x in out) for k in ("mcq", "short")}, "skipped", skipped)
    return {"pairs": out}


def params(prompt: str, max_tokens: int = 60, thinking: bool = False) -> dict:
    p = {"model": MODEL, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}], "output_config": {"effort": "low"}}
    if not thinking:  # the solver: no thinking, one JSON field, so the answer comes at once
        p["thinking"] = {"type": "disabled"}
        p["output_config"]["format"] = {"type": "json_schema", "schema": {"type": "object", "properties": {"answer": {"type": "string"}},
                                                                         "required": ["answer"], "additionalProperties": False}}
    return p


def load_pairs() -> list[dict]:
    return json.loads((OUT / "pairs.json").read_text(encoding="utf-8"))


def merge_raw(name: str, got: dict) -> dict:
    f = OUT / f"{name}.json"
    old = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    old.update({k: v["text"] for k, v in got.items()})
    f.write_text(json.dumps(old, ensure_ascii=False), encoding="utf-8")
    return old


def baseline() -> None:
    pairs = load_pairs()
    text, _ = rerank.load_inputs(None)
    targets = sorted({p["cid"] for p in pairs})
    cl = ev.client()
    reqs = {f"b{t.replace('-', '')}_{k}": ("student", params(ASK.format(b=text[t]))) for t in targets for k in range(REPS)}
    ev.guard("student", len(reqs))
    raw = merge_raw("baseline", ev.run_batch(cl, reqs, "baseline"))
    key = {p["cid"]: (p["kind"], p["key"]) for p in pairs}
    acc = {t: np.mean([correct(raw.get(f"b{t.replace('-', '')}_{k}", ""), key[t]) for k in range(REPS)]) for t in targets}
    for kind in ("mcq", "short"):
        v = [a for t, a in acc.items() if key[t][0] == kind]
        print(kind, len(v), "mean accuracy", round(float(np.mean(v)), 3))
    print("all", len(acc), round(float(np.mean(list(acc.values()))), 3))


def run() -> None:
    pairs = load_pairs()
    text, _ = rerank.load_inputs(None)
    cl = ev.client()
    src = sorted({p["qid"] for p in pairs} | {p["ctrl"] for p in pairs})
    f = OUT / "solutions.json"
    have = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    reqs = {f"s{i.replace('-', '')}": ("solve", params(SOLVE.format(p=text[i]), 2500, thinking=True)) for i in src if f"s{i.replace('-', '')}" not in have}
    ev.guard("solve", len(reqs))
    sol = merge_raw("solutions", ev.run_batch(cl, reqs, "solutions"))
    reqs = {}
    for n, p in enumerate(pairs):
        for cond, a in (("A", p["qid"]), ("C", p["ctrl"])):
            s = sol.get(f"s{a.replace('-', '')}")
            if s:
                for k in range(REPS):
                    reqs[f"p{n}_{cond}_{k}"] = ("student", params(ASK_HINT.format(a=text[a], s=s, b=text[p["cid"]])))
    ev.guard("student", len(reqs))
    merge_raw("hinted", ev.run_batch(cl, reqs, "hinted"))


def boot_ci(per_q: dict[str, list[float]], n: int = 10000, seed: int = 0) -> list[float]:
    qs = sorted(per_q)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(qs), (n, len(qs)))
    vals = [np.concatenate([per_q[qs[i]] for i in row]).mean() for row in idx[:2000]]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def report() -> dict:
    pairs = load_pairs()
    base = json.loads((OUT / "baseline.json").read_text(encoding="utf-8"))
    hint = json.loads((OUT / "hinted.json").read_text(encoding="utf-8"))
    rows = []
    for n, p in enumerate(pairs):
        key = (p["kind"], p["key"])
        t = p["cid"].replace("-", "")
        acc = {c: [correct(hint[f"p{n}_{c}_{k}"], key) for k in range(REPS) if f"p{n}_{c}_{k}" in hint] for c in "AC"}
        b = [correct(base[f"b{t}_{k}"], key) for k in range(REPS) if f"b{t}_{k}" in base]
        if acc["A"] and acc["C"] and b:
            rows.append(p | {"a": float(np.mean(acc["A"])), "c": float(np.mean(acc["C"])), "b": float(np.mean(b))})
    out: dict = {"n_pairs": len(rows), "baseline_accuracy": float(np.mean([r["b"] for r in rows])), "by_category": {}}
    diffs: dict[str, dict[str, list[float]]] = {}
    for cat in ("good", "template", "wrong"):
        g = [r for r in rows if r["cat"] == cat]
        per: dict[str, list[float]] = {}
        for r in g:
            per.setdefault(r["qid"], []).append(r["a"] - r["c"])
        diffs[cat] = {q: np.array(v) for q, v in per.items()}
        out["by_category"][cat] = {"n": len(g), "queries": len(per), "no_hint": float(np.mean([r["b"] for r in g])), "control_hint": float(np.mean([r["c"] for r in g])),
                                   "a_hint": float(np.mean([r["a"] for r in g])), "delta_a_minus_control": float(np.mean([r["a"] - r["c"] for r in g])), "ci95": boot_ci(diffs[cat])}
    rng = np.random.default_rng(1)
    qs_g, qs_w = sorted(diffs["good"]), sorted(diffs["wrong"])
    samples = []
    for _ in range(4000):
        a = np.concatenate([diffs["good"][qs_g[i]] for i in rng.integers(0, len(qs_g), len(qs_g))]).mean()
        b = np.concatenate([diffs["wrong"][qs_w[i]] for i in rng.integers(0, len(qs_w), len(qs_w))]).mean()
        samples.append(a - b)
    out["good_minus_wrong"] = {"delta": out["by_category"]["good"]["delta_a_minus_control"] - out["by_category"]["wrong"]["delta_a_minus_control"],
                               "ci95": [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))]}
    bc = out["baseline_accuracy"]
    gc = out["by_category"]["good"]
    out["rule"] = {"baseline_in_range": 0.25 <= bc <= 0.85, "good_ci_above_0": gc["ci95"][0] > 0, "good_minus_wrong_ci_above_0": out["good_minus_wrong"]["ci95"][0] > 0}
    out["rule"]["valid_measure"] = all(out["rule"].values())
    out["usd"] = round(ev.spent_usd(), 3)
    RES.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return out


if __name__ == "__main__":
    {"pairs": build_pairs, "baseline": baseline, "run": run, "report": report}[sys.argv[1]]()
