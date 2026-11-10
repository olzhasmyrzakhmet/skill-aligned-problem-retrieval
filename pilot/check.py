"""Step checks: python -m pilot.check P0|P1 -> PASS/FAIL line, non-zero exit on FAIL."""
import json
import sys

import polars as pl

from pilot import config as C

EXPECT = {"items": 3512, "heldout": 1087, "train": 2425}


def p0() -> str:
    df = pl.read_parquet(C.ITEMS_OUT)
    pages = pl.read_parquet(C.PAGES_OUT)
    wbs = df.filter(pl.col("role") != "probe")
    n_tr = wbs.filter(pl.col("role") == "train")["workbookId"].n_unique()
    n_he = wbs.filter(pl.col("role") == "heldout")["workbookId"].n_unique()
    probes = df.filter(pl.col("role") == "probe")
    got = {"items": wbs.height, "heldout": wbs.filter(pl.col("role") == "heldout").height,
           "train": wbs.filter(pl.col("role") == "train").height}
    npp = pages.filter(pl.col("kind") == "problem").height
    nsp = pages.filter(pl.col("kind") == "solution").height
    errs = []
    if (n_tr, n_he) != (5, 3):
        errs.append(f"workbooks train/held={n_tr}/{n_he}, expected 5/3")
    for k, exp in EXPECT.items():
        if abs(got[k] - exp) / exp > 0.02:
            errs.append(f"{k}={got[k]} vs {exp} (>2%)")
    if not 569 <= npp <= 575:
        errs.append(f"problem_pages={npp} not in 569..575")
    if nsp > 341:
        errs.append(f"solution_pages={nsp} > 341")
    if probes.height != 6 or probes["minorUnit"].n_unique() != 6 or (probes["minorUnit"] == C.UNIT).any():
        errs.append("probes wrong")
    if df["id"].n_unique() != df.height:
        errs.append("dup ids")
    if errs:
        raise SystemExit("FAIL P0 " + "; ".join(errs))
    return (f"PASS P0 workbooks={n_tr + n_he} items={df.height} (non-probe {got['items']}, train {got['train']}) "
            f"problem_pages={npp} solution_pages={nsp} heldout_items={got['heldout']} probes={probes.height}")


def p1() -> str:
    f = json.loads(C.FETCH_JSON.read_text(encoding="utf-8"))
    qc = pl.read_parquet(C.CROP_QC)
    fetched = f["fetched_share"]
    inb = qc["in_bounds"].mean()
    crops_ok = qc.filter(pl.col("in_bounds") & ~pl.col("qc_flag")).height / qc.height
    worst = qc.group_by("workbookId").agg(r=pl.col("in_bounds").mean())["r"].min()
    errs = []
    if fetched < 0.98:
        errs.append(f"fetched={fetched:.4f}")
    if inb < 0.99:
        errs.append(f"inbounds={inb:.4f}")
    if crops_ok < 0.97:
        errs.append(f"crops_ok={crops_ok:.4f}")
    if worst < 0.95:
        errs.append(f"workbook inbounds min={worst:.3f}<0.95")
    if errs:
        raise SystemExit("FAIL P1 " + "; ".join(errs))
    return f"PASS P1 fetched={fetched:.4f} inbounds={inb:.4f} crops_ok={crops_ok:.4f} min_wb_inbounds={worst:.3f}"


def p2() -> str:
    sol = json.loads((C.PILOT_DIR / "ocr_sol.json").read_text(encoding="utf-8"))
    halves = [t for page in sol.values() for t in page.values()]
    sol_ne = sum(1 for t in halves if t.strip()) / len(halves)
    qc = pl.read_parquet(C.CROP_QC).filter(~pl.col("page_missing"))
    prob = pl.read_parquet(C.PILOT_DIR / "ocr_prob.parquet")
    got = qc.join(prob, on="id", how="left")
    prob_ne = got.filter(pl.col("text").fill_null("").str.strip_chars() != "").height / qc.height
    tp = json.loads((C.RES_DIR / "throughput.json").read_text(encoding="utf-8"))
    errs = []
    if sol_ne < 0.97:
        errs.append(f"sol_halves_nonempty={sol_ne:.4f}")
    if prob_ne < 0.97:
        errs.append(f"prob_nonempty={prob_ne:.4f}")
    if errs:
        raise SystemExit("FAIL P2 " + "; ".join(errs))
    return (f"PASS P2 sol_halves_nonempty={sol_ne:.4f} prob_nonempty={prob_ne:.4f} crops_per_s={tp['crops_per_s']} "
            f"halves_per_s={tp['halves_per_s']} s_per_page={tp['s_per_page']}")


def p3() -> str:
    from label_ui.server import effective
    items = pl.read_parquet(C.ITEMS_OUT)
    blocks = pl.read_parquet(C.PILOT_DIR / "blocks.parquet")
    f = json.loads((C.RES_DIR / "blocks.json").read_text(encoding="utf-8"))
    tr = f["TRAIN"]
    share = tr["verified_share_ok"]
    linked_train = tr["linked"]
    judg = [r for r in effective(C.ROOT / "data" / "gold" / "judgments.jsonl") if r["kind"] == "link"]
    n_j = len(judg)
    prec = sum(r["grade"] == "y" for r in judg) / n_j if n_j else None
    errs = []
    if share < 0.50:
        errs.append(f"verified_train_share={share:.4f}<0.50")
    if linked_train < 600:
        errs.append(f"linked_train={linked_train}<600")
    if prec is not None and n_j >= 40 and prec < 0.90:
        errs.append(f"link_precision={prec:.3f}<0.90")
    if errs:
        raise SystemExit("FAIL P3 " + "; ".join(errs))
    ao = {k: v["answer_only_share"] for k, v in f.items() if k not in ("ALL", "TRAIN", "HELDOUT")}
    pr = "PENDING_USER_AUDIT(%d/40)" % n_j if n_j < 40 else f"{prec:.3f}"
    return (f"PASS P3{' (auto part; user audit pending)' if n_j < 40 else ''} verified_train_share={share:.4f}>=0.50 "
            f"link_precision={pr} linked_train={linked_train} (+answer_only {tr['linked_answer_only']}) "
            f"label_eligible_train={tr['label_eligible']} answer_only_share={tr['answer_only_share']} per_wb={ao}")


def p4() -> str:
    """SC2: classes 8..30, coverage >= 0.80, agree >= 0.75, audit_acc >= 0.80 (user, 60 labels), no answer-only rows."""
    from label_ui.server import effective
    lab = pl.read_parquet(C.PILOT_DIR / "labels.parquet")
    blk = pl.read_parquet(C.PILOT_DIR / "blocks.parquet")
    cat = json.loads((C.PILOT_DIR / "method_catalogue.json").read_text(encoding="utf-8"))
    bad = lab.join(blk, on="id").filter((pl.col("status") != "linked") | pl.col("answer_only"))
    tr = lab.filter(pl.col("role") == "train")
    classes = len(cat["entries"])
    coverage = tr.filter(pl.col("method") != "기타").height / tr.height
    agree = lab["agree"].mean()
    judg = [r for r in effective(C.ROOT / "data" / "gold" / "judgments.jsonl") if r["kind"] == "method"]
    acc = sum(r["grade"] == "y" for r in judg) / len(judg) if judg else None
    errs = []
    if bad.height:
        errs.append(f"{bad.height} label rows from non-linked/answer-only blocks")
    if not 8 <= classes <= 30:
        errs.append(f"classes={classes} not in 8..30")
    if coverage < 0.80:
        errs.append(f"coverage={coverage:.3f}<0.80")
    if agree < 0.75:
        errs.append(f"agree={agree:.3f}<0.75")
    if acc is not None and len(judg) >= 40 and acc < 0.80:
        errs.append(f"audit_acc={acc:.3f}<0.80")
    if errs:
        raise SystemExit("FAIL P4 " + "; ".join(errs))
    pa = f"{acc:.3f}" if acc is not None and len(judg) >= 40 else f"PENDING_USER_AUDIT({len(judg)}/60)"
    return (f"PASS P4{' (auto part; user audit pending)' if pa.startswith('PENDING') else ''} classes={classes} "
            f"coverage={coverage:.3f}>=0.80 agree={agree:.3f}>=0.75 audit_acc={pa} labelled_train={tr.height}")


def p5() -> str:
    """Label-independent P5 acceptance: systems built, rows<=50, no same-cluster / near-copy rows. method-P@5 = pending|PROVISIONAL."""
    import numpy as np
    from pilot import baselines as B
    df = B.load()
    sib = dict(zip(df["id"], df["sib_cluster"]))
    dup = dict(zip(df["id"], df["dup_group"]))
    nc = pl.read_parquet(C.PILOT_DIR / "near_copies.parquet")
    near = {(a, b) for a, b in zip(nc["a"], nc["b"])} | {(b, a) for a, b in zip(nc["a"], nc["b"])}
    errs, built, rows_max, same, ncr = [], 0, 0, 0, 0
    for s in ["B_tag", "BM25", "Z_img", "Z_txt", "Z_txt06", "C_co_pre", "C_co"]:
        p = C.PILOT_DIR / f"nbrs_{s}.parquet"
        if not p.exists():
            errs.append(f"missing nbrs_{s}")
            continue
        d = pl.read_parquet(p)
        built += 1
        rows_max = max(rows_max, d.group_by("qid").len()["len"].max())
        same += sum(sib[q] == sib[c] or dup[q] == dup[c] or q == c for q, c in zip(d["qid"], d["cid"]))
        ncr += sum((q, c) in near for q, c in zip(d["qid"], d["cid"]))
    if rows_max > 50:
        errs.append(f"rows_per_query={rows_max}>50")
    if same or ncr:
        errs.append(f"same_cluster_rows={same} near_copy_rows={ncr}")
    if errs:
        raise SystemExit("FAIL P5 " + "; ".join(errs))
    ae = sorted(C.RES_DIR.glob("auto_eval_*.json"))
    mp = "method_p5=pending"
    if ae:
        j = json.loads(ae[-1].read_text(encoding="utf-8"))
        mp = f"method_p5[{j['tag']}]=" + ",".join(f"{k}:{v['method_p5']:.3f}" for k, v in j["systems"].items())
    return f"PASS P5 (label-independent part) systems={built} rows_per_query<={rows_max} same_cluster_rows={same} near_copy_rows={ncr} {mp}"


def p5b() -> str:
    """P5b, L_txt only (L_img dropped, deviation 46): smoke training finished, loss < 0.2 x initial, finite, adapter fp32, written before 11-02 20:00."""
    import datetime as dt
    f = C.RES_DIR / "train_smoke.json"
    if not f.exists():
        raise SystemExit("FAIL P5b train_smoke.json missing")
    j = json.loads(f.read_text(encoding="utf-8"))
    ok = [a for a in j["attempts"] if "error" not in a]
    errs = []
    if not ok:
        raise SystemExit("FAIL P5b no successful attempt: " + "; ".join(a.get("error", "")[:200] for a in j["attempts"]))
    a = ok[0]
    if not a["overfit_ok"]:
        errs.append(f"overfit_ok_txt=False loss_ratio={a['loss_ratio']:.3f}")
    if not (a["all_finite"] and a["embed_finite_after_train"]):
        errs.append("non-finite loss/embedding")
    if a["trainable_dtype_after_cast"] != ["torch.float32"]:
        errs.append(f"adapter dtype {a['trainable_dtype_after_cast']}")
    done = dt.datetime.fromtimestamp(f.stat().st_mtime)
    if done >= dt.datetime(2026, 11, 2, 20, 0):
        errs.append(f"written {done:%m-%d %H:%M} >= 11-02 20:00")
    if errs:
        raise SystemExit("FAIL P5b " + "; ".join(errs))
    gc = next((x for x in ok if x["grad_checkpointing"]), None)
    return (f"PASS P5b overfit_ok_txt=True loss_ratio={a['loss_ratio']:.3f} peak_gb_txt={a['peak_alloc_gb']} "
            f"step_s={a['step_s_mean']:.2f} batch={a['batch_size']} grad_ckpt={a['grad_checkpointing']}"
            + (f" peak_gb_gc={gc['peak_alloc_gb']} step_s_gc={gc['step_s_mean']:.2f}" if gc else ""))


MERGED = {"인수분해 공식 적용", "묶음·정리 후 인수분해", "공식을 이용한 수의 계산"}
MERGED_NAME = "인수분해·공식 적용(통합)"
SC2_THRESHOLD = 0.85
AUDIT_DIRS = ("method_audit60", "method_audit60b")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return c - h, c + h


def audit_consensus(annot_a: list[dict], b_lines: list[str]) -> dict[str, str]:
    """{id: class} where blind annotators A and B agree (after mapping the 3 merged classes to the merged name)."""
    norm = lambda m: MERGED_NAME if m in MERGED else m
    b = {}
    for ln in b_lines:
        if ln.strip():
            n, m = ln.strip().split(None, 1)
            b[int(n)] = norm(m.strip())
    return {x["id"]: norm(x["method"]) for x in annot_a if b.get(x["n"]) == norm(x["method"])}


def sc2() -> str:
    """SC2 on the labels actually used: agreement of labels_claude with the A-and-B consensus of both blind audits >= 0.85."""
    lab = dict(zip(*pl.read_parquet(C.PILOT_DIR / "labels_claude.parquet").select("id", "method").to_dict(as_series=False).values()))
    cons: dict[str, str] = {}
    for d in AUDIT_DIRS:
        base = C.PILOT_DIR / "claude_audit" / d
        a = json.loads((base / "annot_A.json").read_text(encoding="utf-8"))
        b = (base / "annot_B_methods.txt").read_text(encoding="utf-8").splitlines()
        cons |= audit_consensus(a, b)
    missing = [i for i in cons if i not in lab]
    if missing:
        raise SystemExit(f"FAIL SC2 {len(missing)} audited ids missing from labels_claude")
    k = sum(lab[i] == m for i, m in cons.items())
    n = len(cons)
    lo, hi = wilson(k, n)
    errs = [(lab[i], m) for i, m in cons.items() if lab[i] != m]
    msg = f"SC2 labels_claude agreement with A&B consensus = {k}/{n} = {k / n:.3f} (Wilson 95% {lo:.3f}-{hi:.3f}) threshold {SC2_THRESHOLD}; errors={errs[:12]}"
    if k / n < SC2_THRESHOLD:
        raise SystemExit("FAIL " + msg)
    return "PASS " + msg


def main() -> None:
    print({"P0": p0, "P1": p1, "P2": p2, "P3": p3, "P4": p4, "P5": p5, "P5b": p5b, "SC2": sc2}[sys.argv[1]]())


if __name__ == "__main__":
    main()
