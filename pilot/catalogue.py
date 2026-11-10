"""P4 (local part): label-job inputs, free-label ingest, draft catalogue, pass-B ingest, user edit file.

    python -m pilot.catalogue prepA                 # -> data/kaggle/label_A_in (job.json) + data/pilot/link_rules.parquet
    python -m pilot.catalogue ingestA <out_dir>     # free_labels.json -> data/pilot/free_labels.parquet
    python -m pilot.catalogue build [--thr 0.6 --min-n 5]     # -> method_catalogue.json, results/pilot/catalogue.md, catalogue_edit.csv
    python -m pilot.catalogue apply <edit.csv>      # user edits (rename_to / merge_into / drop) -> method_catalogue.json
    python -m pilot.catalogue prepB [--tag X] [--catalogue F] [--ids F] [--out NAME]   # -> data/kaggle/<NAME or label_B>_in
    python -m pilot.catalogue ingestB <out_dir>     # labels_b.json -> data/pilot/labels.parquet
Everything is keyed by item id. Labels come only from status == 'linked' (asserted); link_rule is stored per item so a
later filter (e.g. strict/mcq only) needs no re-run.
"""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import polars as pl

from pilot import blocks as B
from pilot import config as C

KDATA = C.ROOT / "data" / "kaggle"
FREE = C.PILOT_DIR / "free_labels.parquet"
CAT = C.PILOT_DIR / "method_catalogue.json"
DRAFT27 = C.PILOT_DIR / "method_catalogue_draft27.json"  # fine draft (27 entries); edit CSV numbers refer to it
MERGE12 = C.PILOT_DIR / "merge12.json"  # automatic coarsening map (kill-rule fallback)
LABELS = C.PILOT_DIR / "labels.parquet"
RULES = C.PILOT_DIR / "link_rules.parquet"
EDIT_CSV = C.RES_DIR / "catalogue_edit.csv"
OTHER = "기타"
UNPARSED = "__UNPARSED__"
STEP_HINT = re.compile(r"(?:underline|uwave)\{(?:\\text\{)?\s*(\d)(?:st|nd|rd|th)\s*\}")


def step_hints(block: str) -> list[str]:
    """Real step-name pattern seen in the OCR text: '1st <step sentence>' headers (a few workbooks only)."""
    out = []
    for ln in block.splitlines():
        m = STEP_HINT.search(ln)
        if m:
            rest = re.sub(r"\\\(.*?\\\)|\\underline\{.*?\}|\\uwave\{.*?\}", "", ln[m.end():]).strip(" }\\)")
            tail = ln.split("}", 3)[-1].strip() if not rest else rest
            if len(tail) >= 4:
                out.append(tail[:60])
    return out[:4]


def link_rules() -> pl.DataFrame:
    """Per label-eligible item: which verification rule linked it (strict / normalised / mcq-circled / tokens /
    parent-fallback / ambiguous-resolved)."""
    import json as _j
    from solcheck_eval import norm as norm0
    items = pl.read_parquet(C.ITEMS_OUT).filter(pl.col("role") != "probe")
    blk = pl.read_parquet(C.PILOT_DIR / "blocks.parquet")
    ocr = _j.loads((C.PILOT_DIR / "ocr_sol.json").read_text(encoding="utf-8"))
    j = items.join(blk, on="id").filter(pl.col("status") == "linked")
    rows = []
    for r in j.iter_rows(named=True):
        it = {k: r[k] for k in ("inst", "workbookId", "solPage", "number", "answer")}
        num = B.num_key(it["number"] or "")
        if r["via_parent"]:
            num = num.split("-")[0].lstrip("0") or "0"
        good = [c for c in B._cands(it, ocr, num, B.OFFSETS, True) if c[3] != "none"]
        texts = {re.sub(r"\s", "", c[2]) for c in good}
        if r["via_parent"]:
            rule = "parent-fallback"
        elif len(good) > 1 and len(texts) == 1:
            rule = "ambiguous-resolved"
        elif r["verify"] == "mcq":
            rule = "mcq-circled"
        elif r["verify"] == "tokens":
            rule = "tokens"
        else:
            raw_ok = norm0(r["answer"] or "").replace(" ", "") in norm0(r["block_text"]).replace(" ", "")
            rule = "strict" if raw_ok else "normalised"
        rows.append((r["id"], rule))
    return pl.DataFrame(rows, schema={"id": pl.String, "link_rule": pl.String}, orient="row")


_ANSWER_KEY_NO1 = re.compile(r"(?<!\d)\d{2,4}\s*\(1\)")
_ITEM_NO = re.compile(r"\(\d\)")


def is_answer_key(block: str) -> bool:
    """Whole-page / multi-item answer key (no single worked solution): >= 3 'NN(1)' item starts, or >= 8 '(k)' item numbers.
    Real multi-part solutions have <= 7 '(k)' markers and at most 1-2 'NN(1)' (checked on all 1277 linked blocks)."""
    return len(_ANSWER_KEY_NO1.findall(block)) >= 3 or len(_ITEM_NO.findall(block)) >= 8


def eligible(drop_answer_keys: bool = True) -> pl.DataFrame:
    """Label-eligible items: status == 'linked' only (never linked_answer_only, never the answer-only workbook),
    and (default) not a multi-item answer-key block."""
    items = pl.read_parquet(C.ITEMS_OUT).filter(pl.col("role") != "probe")
    blk = pl.read_parquet(C.PILOT_DIR / "blocks.parquet")
    df = items.select("id", "workbookId", "role", "number", "segment").join(blk, on="id").filter(pl.col("label_eligible"))
    assert (df["status"] == "linked").all(), "non-linked item in label set"
    assert not df["answer_only"].any()
    assert not df["workbookId"].str.starts_with(B.LABEL_FREE_WB).any(), "c6b39475 in label set"
    if drop_answer_keys:
        df = df.filter(~pl.col("block_text").map_elements(is_answer_key, return_dtype=pl.Boolean))
    prob = pl.read_parquet(C.PILOT_DIR / "ocr_prob.parquet").select("id", pl.col("text").alias("prob"))
    return df.join(prob, on="id", how="left").with_columns(pl.col("prob").fill_null(""))


def job_items(df: pl.DataFrame) -> list[dict]:
    return [{"id": r["id"], "prob": r["prob"], "block": r["block_text"], "steps": step_hints(r["block_text"])}
            for r in df.iter_rows(named=True)]


def _write_job(name: str, job: dict) -> Path:
    d = KDATA / f"{name}_in"
    d.mkdir(parents=True, exist_ok=True)
    (d / "job.json").write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    return d


def prep_a() -> None:
    df = eligible()
    link_rules().write_parquet(RULES)
    items = job_items(df)
    d = _write_job("label_A", {"pass": "A", "items": items})
    nh = sum(1 for i in items if i["steps"])
    print(f"{len(items)} items -> {d}; step-name hint (1st/2nd headers) present in {nh}")
    print(pl.read_parquet(RULES).group_by("link_rule").len().sort("len", descending=True))


def ingest_a(out: str) -> None:
    f = next(Path(out).rglob("free_labels.json"))
    d = json.loads(f.read_text(encoding="utf-8"))
    df = eligible().select("id", "role", "workbookId")
    rows = [(i, d[i]["method"], [str(x) for x in d[i]["steps"]], d[i]["raw"]) for i in df["id"] if i in d]
    fl = pl.DataFrame(rows, schema={"id": pl.String, "free_label": pl.String, "steps": pl.List(pl.String),
                                    "raw": pl.String}, orient="row")
    fl.write_parquet(FREE)
    print(f"free labels: {fl.height}, null: {fl['free_label'].is_null().sum()}")


def _name(members: list[str]) -> str:
    return Counter(members).most_common(1)[0][0]


def cluster(labels: list[str], thr: float, min_n: int = 5) -> list[dict]:
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.feature_extraction.text import TfidfVectorizer
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3)).fit_transform(labels).toarray()
    cl = AgglomerativeClustering(n_clusters=None, distance_threshold=thr, metric="cosine", linkage="average").fit(X)
    groups: dict[int, list[str]] = {}
    for lab, c in zip(labels, cl.labels_):
        groups.setdefault(int(c), []).append(lab)
    ents = [{"name": _name(m), "members": sorted(set(m)), "n": len(m)} for m in groups.values() if len(m) >= min_n]
    ents.sort(key=lambda e: -e["n"])
    dup = Counter(e["name"] for e in ents)
    for e in ents:  # unique names
        if dup[e["name"]] > 1:
            e["name"] = f"{e['name']} ({e['members'][0]})" if e["members"][0] != e["name"] else e["name"] + " (2)"
    return ents


def build(thr: float, min_n: int) -> None:
    fl = pl.read_parquet(FREE).join(eligible().select("id", "role", "prob"), on="id").filter(
        (pl.col("role") == "train") & pl.col("free_label").is_not_null())
    labels = fl["free_label"].to_list()
    ents = cluster(labels, thr, min_n)
    cov = sum(e["n"] for e in ents) / len(labels)
    cat = {"threshold": thr, "n_train_labels": len(labels), "coverage": round(cov, 4),
           "entries": [{**e, "description": ""} for e in ents]}
    CAT.write_text(json.dumps(cat, ensure_ascii=False, indent=1), encoding="utf-8")
    where = {lab: i for i, e in enumerate(ents) for lab in e["members"]}
    ex: dict[int, list[tuple[str, str]]] = {}
    for r in fl.iter_rows(named=True):
        k = where.get(r["free_label"])
        if k is not None and len(ex.setdefault(k, [])) < 2:
            ex[k].append((r["id"], re.sub(r"\s+", " ", r["prob"])[:70]))
    C.RES_DIR.mkdir(parents=True, exist_ok=True)
    with EDIT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["entry", "name", "description_variants", "count", "example_1_id", "example_1_problem",
                    "example_2_id", "example_2_problem", "auto_coarse_group", "rename_to", "merge_into", "drop(x)"])
        for k, e in enumerate(ents):
            vs = " | ".join(e["members"][:6])
            e1, e2 = (ex.get(k, []) + [("", ""), ("", "")])[:2]
            grp = json.loads(MERGE12.read_text(encoding="utf-8")).get(e["name"], "(dropped: rarely chosen)") if MERGE12.exists() else ""
            w.writerow([k + 1, e["name"], vs, e["n"], e1[0], e1[1], e2[0], e2[1], grp, "", "", ""])
    md = [f"# Draft method catalogue (threshold {thr}, {len(ents)} entries, coverage {cov:.1%} of {len(labels)} train labels)",
          "", "Edit `catalogue_edit.csv` (rename_to / merge_into = entry number or name / drop = x).", ""]
    for k, e in enumerate(ents):
        md.append(f"{k + 1}. **{e['name']}** (n={e['n']}): " + " | ".join(e["members"][:8]))
    (C.RES_DIR / "catalogue.md").write_text("\n".join(md), encoding="utf-8")
    print(f"thr={thr} entries={len(ents)} coverage={cov:.3f}")
    for e in ents[:12]:
        print(e["n"], e["name"])


def apply_edits(path: str) -> None:
    cat = json.loads(DRAFT27.read_text(encoding="utf-8"))  # edit file refers to the fine draft's entry numbers
    ents = cat["entries"]
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    by_no = {str(i + 1): e for i, e in enumerate(ents)}
    target = {}
    for r in rows:
        e = by_no[r["entry"]]
        if r["drop(x)"].strip().lower() == "x":
            target[r["entry"]] = None
        elif r["merge_into"].strip():
            target[r["entry"]] = r["merge_into"].strip()
        else:
            target[r["entry"]] = r["entry"]
    names = {r["entry"]: (r["rename_to"].strip() or by_no[r["entry"]]["name"]) for r in rows}
    out: dict[str, dict] = {}
    for no, tg in target.items():
        if tg is None:
            continue
        tg_no = tg if tg in by_no else next((k for k, e in by_no.items() if e["name"] == tg), no)
        nm = names[tg_no]
        d = out.setdefault(nm, {"name": nm, "members": [], "n": 0, "description": ""})
        d["members"] += by_no[no]["members"]
        d["n"] += by_no[no]["n"]
    cat["entries"] = sorted(out.values(), key=lambda e: -e["n"])
    cat["edited"] = True
    CAT.write_text(json.dumps(cat, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"catalogue edited: {len(cat['entries'])} entries")


def prompt_entries(cat: dict) -> dict:
    """Per-class prompt lines from a v3 catalogue: 'definition 단서: cue → 아님: not-this' + the tie-break text."""
    ents = [{"name": e["name"], "line": f"{e['description']} 단서: {e['cue']}. → 아님: {e['not_this']}."}
            for e in cat["entries"] if "cue" in e]
    if not ents:
        return {}
    return {"entries": ents, "priority": cat["tie_break"], "other_line": cat.get("other", {}).get("description", "")}


def prep_b(tag: str, catalogue: str | None = None, ids: str | None = None, out: str = "label_B") -> None:
    cat = json.loads(Path(catalogue or CAT).read_text(encoding="utf-8"))
    names = [e["name"] for e in cat["entries"]]
    df = eligible()
    if ids:
        keep = set(json.loads(Path(ids).read_text(encoding="utf-8")))
        full = eligible(drop_answer_keys=False)
        df = full.filter(pl.col("id").is_in(list(keep)))  # validation set: all gold items, answer-key blocks included
        assert df.height == len(keep), (df.height, len(keep))
    job = {"pass": "B", "tag": tag, "catalogue": names, "items": job_items(df), **prompt_entries(cat)}
    d = _write_job(out, job)
    print(f"{df.height} items, {len(names)} classes, definitions={'entries' in job} -> {d}")


def ingest_b(out: str) -> None:
    f = next(Path(out).rglob("labels_b.json"))
    lb = json.loads(f.read_text(encoding="utf-8"))
    df = eligible().select("id", "role", "workbookId")
    fl = pl.read_parquet(FREE).select("id", "free_label")
    rules = pl.read_parquet(RULES)
    res = df.join(fl, on="id", how="left").join(rules, on="id", how="left").with_columns(
        raw0=pl.col("id").map_elements(lambda i: lb["0"].get(i, UNPARSED), return_dtype=pl.String),
        raw1=pl.col("id").map_elements(lambda i: lb["1"].get(i, UNPARSED), return_dtype=pl.String),
        label_src=pl.lit("llm"))
    # unparseable answers are kept as a flag (unparsed_*), the label itself falls back to 기타 for downstream code
    res = res.with_columns(
        unparsed=pl.col("raw0") == UNPARSED, unparsed_b=pl.col("raw1") == UNPARSED,
        method=pl.when(pl.col("raw0") == UNPARSED).then(pl.lit(OTHER)).otherwise(pl.col("raw0")),
        method_b=pl.when(pl.col("raw1") == UNPARSED).then(pl.lit(OTHER)).otherwise(pl.col("raw1")))
    res = res.with_columns(agree=(pl.col("method") == pl.col("method_b")) & ~pl.col("unparsed") & ~pl.col("unparsed_b")).select(
        "id", "free_label", "method", "method_b", "agree", "label_src", "role", "link_rule", "unparsed", "unparsed_b")
    res.write_parquet(LABELS)
    print(f"labels: {res.height}, agree={res['agree'].mean():.3f}, unparsed prompt0/1 = "
          f"{int(res['unparsed'].sum())}/{int(res['unparsed_b'].sum())}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepA", "ingestA", "build", "apply", "prepB", "ingestB"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--thr", type=float, default=0.6)
    ap.add_argument("--min-n", type=int, default=5)
    ap.add_argument("--tag", default="")
    ap.add_argument("--catalogue")
    ap.add_argument("--ids")
    ap.add_argument("--out", default="label_B")
    a = ap.parse_args()
    {"prepA": prep_a, "ingestA": lambda: ingest_a(a.arg), "build": lambda: build(a.thr, a.min_n),
     "apply": lambda: apply_edits(a.arg), "prepB": lambda: prep_b(a.tag, a.catalogue, a.ids, a.out), "ingestB": lambda: ingest_b(a.arg)}[a.cmd]()


if __name__ == "__main__":
    main()
