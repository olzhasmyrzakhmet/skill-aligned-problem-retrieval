"""P3: split OCR'd solution pages into numbered blocks, verify them against the DB answer, link, classify.

    python -m pilot.blocks            # -> data/pilot/blocks.parquet, results/pilot/blocks.json, data/pilot/tasks_link.parquet
Rules: plan section 6 (answer verification, linking, reasoning-content rule). Extends solcheck_eval by import.
"""
import json
import random
import re

import polars as pl

from pilot import config as C
import solcheck_eval
from solcheck_eval import norm as _norm0, split_blocks  # repo-root module

# solcheck's NUM_LINE allows 1-3 digits; the pilot workbooks use 4-digit running numbers ("0403 ..."). Widen it
# in-process so the imported split_blocks handles them (logged in results/pilot/deviations.md).
solcheck_eval.NUM_LINE = re.compile(r"^\s*(?:\[?\s*)?(\d{1,4}(?:\s*-\s*\d{1,2})?)\s*(?:[.)\]]|번|\s|$)")

LABEL_FREE_WB = "c6b39475"  # answer-only workbook (prefix)
OFFSETS = (0, 1)
RUBRIC = re.compile(r"^\s*[①-⑨]\s*(.{2,30}?)\s*(\d+\s*점)?\s*$")
HANGUL = re.compile(r"[가-힣]")
MIN_REST_CHARS, MIN_REASON_LINES = 40, 2
LINKED = ("linked", "linked_answer_only")


_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹×÷≤≥", "0123456789*/  ")


def norm(s: str) -> str:
    """solcheck norm + unicode superscripts (a² == a^2), × ÷, and ≤ ≥ (the LaTeX commands are already dropped)."""
    return _norm0(s.translate(_SUP)).replace(" ", "")


def num_key(s: str) -> str:
    return re.sub(r"\s", "", s).lstrip("0") or "0"


def _mcq_ks(answer: str) -> list[int]:
    return [int(k) for k in re.findall(r"\[MCQ(\d)\]", answer)]


def verify(answer: str | None, block: str, tokens_len2: bool = True) -> str:
    """strict | tokens | mcq | none (first that passes)."""
    if not answer:
        return "none"
    nb = norm(block)
    na = norm(answer)
    ks = _mcq_ks(answer)
    if na and not ks and na in nb:
        return "strict"
    if ks:
        lines = [ln for ln in block.splitlines() if ln.strip()]
        head = "\n".join(lines[:2])
        if all(chr(0x245F + k) in head for k in ks):
            return "mcq"
        # deviation: the choice may close the worked solution ("... = 11 ①"): exact circled set on the last line
        tail = {c for c in lines[-1] if "①" <= c <= "⑨"} if lines else set()
        return "mcq" if tail == {chr(0x245F + k) for k in ks} else "none"
    a = re.sub(r"^\s*\$?\s*x\s*=", "", answer.strip())
    toks = [t for t in (norm(t) for t in re.split(r"또는|,|및|\(\d\)", a)) if t]
    if toks and all(t in nb for t in toks) and (not tokens_len2 or any(len(t) >= 2 for t in toks)):
        return "tokens"
    return "none"


def rubric_steps(block: str) -> list[str]:
    out = []
    for ln in block.splitlines():
        m = RUBRIC.match(ln)
        if m and "=" not in ln and re.search(r"(하기|구하기|점)\s*$", ln.strip()):
            out.append(m.group(1))
    return out


def reasoning_ok(block: str, answer: str | None) -> bool:
    """Plan section 6: after dropping the first line and the answer string, >= 40 chars or >= 2 reasoning lines."""
    rest = "\n".join(block.splitlines()[1:])
    for a in {answer or "", (answer or "").strip("$ ")}:
        if a:
            rest = rest.replace(a, "")
    rest = re.sub(r"\[정답\]|정답", "", rest)
    if len(re.sub(r"\s", "", rest)) >= MIN_REST_CHARS:
        return True
    n = sum(1 for ln in rest.splitlines() if "=" in ln or len(HANGUL.findall(ln)) >= 3 or RUBRIC.match(ln))
    return n >= MIN_REASON_LINES


def sol_url(inst: str, wb: str, n: int) -> str:
    return C.BASE_URL.format(inst=inst, wb=wb, kind="solution", n=n)


def _cands(it: dict, ocr: dict, num: str, offsets, tokens_len2: bool) -> list[tuple]:
    out = []  # (offset, side, text, verify)
    for off in offsets:
        page = ocr.get(sol_url(it["inst"], it["workbookId"], it["solPage"] + off), {})
        for side in ("L", "R"):
            for n, blk in split_blocks(page.get(side, "")):
                if n == num:
                    out.append((off, side, blk, verify(it["answer"], blk, tokens_len2)))
    return out


def link_item(it: dict, ocr: dict, offsets=OFFSETS, tokens_len2: bool = True, parent: bool = True) -> dict:
    """Candidate blocks (same number, given offsets, halves L/R) -> one row for the item.
    Sub-numbered items ("1012-2") fall back to the parent block ("1012") when nothing verifies directly."""
    num = num_key(it["number"] or "")
    cands = _cands(it, ocr, num, offsets, tokens_len2)
    via_parent = False
    if parent and "-" in num and not any(c[3] != "none" for c in cands) and (_mcq_ks(it["answer"] or "")
                                                                               or len(norm(it["answer"] or "")) >= 2):
        pc = _cands(it, ocr, num.split("-")[0].lstrip("0") or "0", offsets, tokens_len2)
        if any(c[3] != "none" for c in pc):
            cands, via_parent = pc, True
    good = [c for c in cands if c[3] != "none"]
    row = dict(id=it["id"], offset=None, side=None, block_text=None, verify="none", n_same_number=len(cands),
               rubric_steps=[], answer_only=False, via_parent=via_parent)
    if not cands:
        row["status"] = "missing"
        return row
    if not good:
        c = cands[0]
        row.update(offset=c[0], side=c[1], block_text=c[2], status="unverified")
        return row
    texts = {re.sub(r"\s", "", c[2]) for c in good}
    pick = sorted(good, key=lambda c: (c[0] != 0, c[0]))[0]
    row.update(offset=pick[0], side=pick[1], block_text=pick[2], verify=pick[3], rubric_steps=rubric_steps(pick[2]))
    if len(good) == 1 or len(texts) == 1:
        ok = reasoning_ok(pick[2], it["answer"])
        row["status"] = "linked" if ok else "linked_answer_only"
        row["answer_only"] = not ok
    else:
        row["status"] = "ambiguous"
    return row


SCHEMA = {"id": pl.String, "offset": pl.Int64, "side": pl.String, "block_text": pl.String, "verify": pl.String,
          "n_same_number": pl.Int64, "status": pl.String, "rubric_steps": pl.List(pl.String),
          "answer_only": pl.Boolean, "via_parent": pl.Boolean, "label_eligible": pl.Boolean}


def build(offsets=OFFSETS, tokens_len2: bool = True, parent: bool = True) -> pl.DataFrame:
    items = pl.read_parquet(C.ITEMS_OUT).filter(pl.col("role") != "probe")
    ocr = json.loads((C.PILOT_DIR / "ocr_sol.json").read_text(encoding="utf-8"))
    rows = []
    for it in items.filter(pl.col("has_solution") & pl.col("solPage").is_not_null()).iter_rows(named=True):
        r = link_item(it, ocr, offsets, tokens_len2, parent)
        r["label_eligible"] = r["status"] == "linked" and not it["workbookId"].startswith(LABEL_FREE_WB)
        rows.append(r)
    return pl.DataFrame(rows, schema=SCHEMA)


def _stats(g: pl.DataFrame) -> dict:
    ok = g.filter(pl.col("ok"))
    st = {s: int((g["status"] == s).sum()) for s in ("missing", "unverified", "ambiguous", *LINKED)}
    lk = st["linked"] + st["linked_answer_only"]
    lkd = g.filter(pl.col("status").is_in(LINKED))
    ver = ["ambiguous", *LINKED]
    return dict(
        n_items=g.height, n_ok=ok.height, **st,
        verified_share_ok=round(int(ok["status"].is_in(ver).sum()) / max(ok.height, 1), 4),
        verified_share_all=round(int(g["status"].is_in(ver).sum()) / max(g.height, 1), 4),
        answer_only_share=round(st["linked_answer_only"] / lk, 4) if lk else None,
        verify_mix={v: int((lkd["verify"] == v).sum()) for v in ("strict", "tokens", "mcq")},
        rubric_share=round(int((lkd["rubric_steps"].list.len() >= 2).sum()) / lk, 4) if lk else None,
        label_eligible=int(g["label_eligible"].fill_null(False).sum()))


def funnel(blocks: pl.DataFrame, items: pl.DataFrame) -> dict:
    df = items.filter(pl.col("role") != "probe").join(blocks, on="id", how="left").with_columns(
        pl.col("status").fill_null("missing"),
        ok=pl.col("has_solution") & pl.col("answer").is_not_null() & ~pl.col("cross_copy"))
    out = {"ALL": _stats(df), "TRAIN": _stats(df.filter(pl.col("role") == "train")),
           "HELDOUT": _stats(df.filter(pl.col("role") == "heldout"))}
    for (w, r), g in df.group_by(["workbookId", "role"], maintain_order=True):
        out[f"{w[:8]}_{r}"] = _stats(g)
    return out


def make_link_tasks(blocks: pl.DataFrame, items: pl.DataFrame, n: int = 40) -> pl.DataFrame:
    gold = set(json.loads(C.GOLD_CANDS.read_text(encoding="utf-8"))["in_unit"])
    train = set(items.filter(pl.col("role") == "train")["id"].to_list())
    pool = sorted(i for i in blocks.filter(pl.col("label_eligible"))["id"].to_list() if i in train and i not in gold)
    random.Random(0).shuffle(pool)
    sel = pool[:n]
    return pl.DataFrame({"qid": sel, "cid": [None] * len(sel), "kind": ["link"] * len(sel), "order": list(range(len(sel)))},
                        schema={"qid": pl.String, "cid": pl.String, "kind": pl.String, "order": pl.Int64})


def main() -> None:
    items = pl.read_parquet(C.ITEMS_OUT)
    blocks = build()
    blocks.write_parquet(C.PILOT_DIR / "blocks.parquet")
    f = funnel(blocks, items)
    (C.RES_DIR / "blocks.json").write_text(json.dumps(f, ensure_ascii=False, indent=1), encoding="utf-8")
    tasks = make_link_tasks(blocks, items)
    tasks.write_parquet(C.PILOT_DIR / "tasks_link.parquet")
    for k, v in f.items():
        print(k, json.dumps(v, ensure_ascii=False))
    print("link tasks:", tasks.height)


if __name__ == "__main__":
    main()
