"""POST HOC, EXPLORATORY: mini acceptance set for a two-method contrast (identity/coefficient comparison vs sum-and-product).

python -m bank.acceptance_set     keyword candidates -> Opus confirms the decisive step -> top-5 of R20 and Z_txt judged -> JSON

Not pre-registered. Queries are chosen by KEYWORD SEARCH over the bank OCR text, which is a selection bias: only problems that
announce their method in words are found, and the bank is middle school (중1-3), where 근과 계수의 관계 is rarely taught, so the
합·곱 side is mostly sums/products of two numbers or roots. The bank may hold fewer confirmed queries than the target (15 per side).
Opus sees only the problem text (OCR plus figure description), one problem per request. Candidates of a query are labelled by the same
independent prompt WITHOUT the query and without knowing which system (R20 = bank/rerank.parquet new_rank, Z_txt = nbrs_Z_txt) returned them,
so the judgement is blind to the system. Same side = candidate label equals the query label.
"""
import json
import re

import polars as pl

from bank.fetch import BANK
from bank.ocr_compare import OUT_DIR, h, run_batch, spent
from pilot import config as C

MODEL = "claude-opus-5-5"
PRICE = {MODEL: (2.0, 10.0)}  # batch $/1M input, output
CAP_USD = 2.7  # shared spend log across both tasks; whole task budget is $3
RESULT = C.RES_DIR / "acceptance_set.json"
TARGET = 15
TOP = 5
SEED = "acceptance_v1"
KW_IDENT = r"항등식|향등식|계수를 비교|계수비교|관계없이|모든 x에|항\s*상\s*성립|항\s*상\s*참"
KW_SUMPROD = r"두 근의 합|두 근의 곱|근의 합|근의 곱|합과 곱|근과 계수|합이.{0,20}곱이|ab=|αβ|α\+β"
PAIR_SUM = re.compile(r"[xamp]\s*[+\-]\s*[ybnq]\s*=")  # "x+y=..", "a-b=.."
PAIR_PROD = re.compile(r"(xy|ab|mn|pq)\s*=")  # "xy=.."
LABELS = ("IDENT", "SUMPROD", "NEITHER", "UNCLEAR")

PROMPT = """You are an expert Korean middle/high-school math teacher. Below is ONE problem (OCR text, possibly with small OCR slips).
Decide what the DECISIVE STEP of its standard solution is. Choose exactly one label:
- IDENT: the problem is solved by treating an equation as an identity in x (holds for every x, 항등식) and comparing/equating the coefficients of like terms (or by choosing x values that make it hold for all x).
- SUMPROD: the problem is solved by using the SUM and PRODUCT of two roots or two numbers (근과 계수의 관계, or known a+b and ab used via an identity such as a^2+b^2=(a+b)^2-2ab, or finding numbers from a given sum and product) instead of solving for each one separately.
- NEITHER: the decisive step is something else. This includes: solving the equation and adding or multiplying the roots afterwards, factoring, completing the square, classifying which equations are identities without solving for coefficients, and so on.
- UNCLEAR: the text is too damaged or too ambiguous to tell the decisive step.
Think about the actual solution, not about keywords in the text.

Return exactly one line and nothing else:
LABEL<TAB>one of IDENT, SUMPROD, NEITHER, UNCLEAR<TAB>reason in English, max 20 words, no tabs

PROBLEM:
{q}
"""
LINE = re.compile(r"^LABEL\t(IDENT|SUMPROD|NEITHER|UNCLEAR)\t(.*)$")


# ---------- pure functions ----------
def sum_and_product_given(text: str) -> bool:
    """Text states a sum (or difference) AND a product of two letters, e.g. 'x+y=7, xy=-4' (곱셈공식 변형 style)."""
    return bool(PAIR_SUM.search(text) and PAIR_PROD.search(text))


def parse_label(text: str) -> tuple[str, str] | None:
    for ln in text.splitlines():
        m = LINE.match(ln.strip())
        if m:
            return m[1], m[2]
    return None


def side_counts(query_label: str, cand_labels: list[str]) -> dict[str, int]:
    """same / other / neither for one query's top-k. 'other' = the opposite side of the case; NEITHER and UNCLEAR count as neither."""
    opp = {"IDENT": "SUMPROD", "SUMPROD": "IDENT"}[query_label]
    return {"same": sum(c == query_label for c in cand_labels), "other": sum(c == opp for c in cand_labels),
            "neither": sum(c not in (query_label, opp) for c in cand_labels), "unclear": sum(c == "UNCLEAR" for c in cand_labels)}


def summarise(per_query: list[dict], system: str) -> dict:
    n = len(per_query)
    tot = {k: sum(q[system][k] for q in per_query) for k in ("same", "other", "neither", "unclear")}
    k = sum(tot[x] for x in ("same", "other", "neither"))
    return {"queries": n, "slots": k, **tot, "mean_same_per_query": round(tot["same"] / n, 2) if n else None,
            "queries_with_any_same": sum(q[system]["same"] > 0 for q in per_query),
            "queries_with_any_other": sum(q[system]["other"] > 0 for q in per_query)}


def candidates(ocr: pl.DataFrame, items: pl.DataFrame, qids: set[str]) -> list[str]:
    """Keyword hits (OCR >= 20 chars, in R20 queries), one per duplicate group, in hash order."""
    t = ocr.filter((pl.col("n_chars") >= 20) & pl.col("id").is_in(list(qids)))
    kw = t.filter(pl.col("text").str.contains(KW_IDENT) | pl.col("text").str.contains(KW_SUMPROD))["id"].to_list()
    pair = [i for i, x in t.select("id", "text").iter_rows() if sum_and_product_given(x or "")]
    dg = dict(items.select("id", "dup_group").iter_rows())
    seen, out = set(), []
    for i in sorted(set(kw) | set(pair), key=lambda i: h(i, SEED)):
        if dg[i] not in seen:
            seen.add(dg[i])
            out.append(i)
    return out


# ---------- pipeline ----------
def request(pid: str, text: str) -> dict:
    return {"custom_id": pid, "params": {"model": MODEL, "max_tokens": 2500, "output_config": {"effort": "low"},
                                         "messages": [{"role": "user", "content": PROMPT.format(q=text)}]}}


def label_all(ids: list[str], texts: dict[str, str], raw_name: str) -> dict[str, tuple[str, str]]:
    raw = run_batch([request(i, texts[i]) for i in ids], PRICE, OUT_DIR / raw_name, CAP_USD, valid=lambda t: parse_label(t) is not None)
    return {i: p for i in ids if (p := parse_label(raw.get(i, "")))}


def main() -> None:
    ocr = pl.read_parquet(BANK / "ocr_prob.parquet")
    items = pl.read_parquet(BANK / "items.parquet")
    rr = pl.read_parquet(BANK / "rerank.parquet")
    nb = pl.read_parquet(BANK / "nbrs_Z_txt.parquet")
    fig = pl.read_parquet(BANK / "figures.parquet")
    idea = dict(rr.group_by("qid").agg(pl.col("idea").first()).iter_rows())
    desc = {r["id"]: r["description"] for r in fig.iter_rows(named=True) if r["has_figure"]}
    texts = {i: (t or "")[:1200] + (f"\n[그림] {desc[i][:600]}" if i in desc else "") for i, t in ocr.select("id", "text").iter_rows()}
    cands = candidates(ocr, items, set(rr["qid"].unique()))
    print("keyword candidates", len(cands), flush=True)

    labelled = label_all(cands, texts, "acc_stepA.jsonl")
    confirmed = {s: [i for i in cands if i in labelled and labelled[i][0] == s] for s in ("IDENT", "SUMPROD")}
    print({s: len(v) for s, v in confirmed.items()}, "label counts", {k: sum(1 for v in labelled.values() if v[0] == k) for k in LABELS}, flush=True)
    queries = {s: v[:TARGET] for s, v in confirmed.items()}

    r20 = {q: g.sort("new_rank")["cid"].to_list()[:TOP] for (q,), g in rr.filter(pl.col("new_rank") <= TOP).group_by("qid")}
    z = {q: g.sort("rank")["cid"].to_list()[:TOP] for (q,), g in nb.filter(pl.col("rank") <= TOP).group_by("qid")}
    qs = [q for v in queries.values() for q in v]
    need = sorted({c for q in qs for c in r20[q] + z[q]} - set(labelled), key=lambda i: h(i, SEED))
    print("candidate results needing a label", len(need), flush=True)
    labelled.update(label_all(need, texts, "acc_stepB.jsonl"))

    per_query = []
    for side, v in queries.items():
        for q in v:
            row = {"qid": q, "side": side, "idea": idea.get(q)}
            for name, lst in (("R20", r20[q]), ("Z_txt", z[q])):
                labs = [labelled.get(c, ("UNCLEAR", "unparsed"))[0] for c in lst]
                row[name] = side_counts(side, labs)
                row[f"{name}_top"] = [{"id": c, "label": lb, "text": texts[c][:200].replace("\n", " ")} for c, lb in zip(lst, labs)]
            per_query.append(row)
    summary = {side: {sys: summarise([q for q in per_query if q["side"] == side], sys) for sys in ("R20", "Z_txt")} for side in queries}
    examples = {side: [{"qid": q["qid"], "text": texts[q["qid"]][:250].replace("\n", " "), "decisive_step_label": q["side"],
                        "label_reason": labelled[q["qid"]][1], "R20_top3": q["R20_top"][:3], "Z_txt_top3": q["Z_txt_top"][:3],
                        "R20_counts_top5": q["R20"], "Z_txt_counts_top5": q["Z_txt"]}
                       for q in per_query if q["side"] == side][:3] for side in queries}
    out = {
        "status": "POST HOC, EXPLORATORY: keyword-selected queries (selection bias), single Opus pass, not pre-registered",
        "judge": MODEL, "keywords": {"IDENT": KW_IDENT, "SUMPROD": KW_SUMPROD, "SUMPROD_pair_rule": "text has a letter sum/difference equation AND xy=/ab= (regex)"},
        "keyword_candidates_after_dedup": len(cands),
        "candidate_label_counts": {k: sum(1 for i in cands if labelled.get(i, ("",))[0] == k) for k in LABELS},
        "confirmed_total_in_bank": {s: len(v) for s, v in confirmed.items()},
        "queries_used": {s: len(v) for s, v in queries.items()}, "target_per_side": TARGET,
        "same_side_available_per_query_upper_bound": {s: max(0, len(v) - 1) for s, v in confirmed.items()},
        "summary_top5": summary, "per_query": [{k: v for k, v in q.items() if not k.endswith("_top")} for q in per_query],
        "examples_for_slide": examples, "spent_usd_total_both_tasks": round(spent(), 3),
        "caveats": ["keyword selection: only problems that name the method in words; the bank is middle school, so 합·곱 mostly = sum/product of two numbers or roots",
                    "same-side items available in the whole bank are only the keyword-confirmed ones (see upper bound), so the same-side share is capped",
                    "top-5 candidates are labelled from text only by an independent per-problem prompt; they were not pre-screened by keyword",
                    "decisive-step labels come from one LLM pass, no human check; UNCLEAR counted as neither"],
    }
    RESULT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("keyword_candidates_after_dedup", "candidate_label_counts", "confirmed_total_in_bank", "summary_top5", "spent_usd_total_both_tasks")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
