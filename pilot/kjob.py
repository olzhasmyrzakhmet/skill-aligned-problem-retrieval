"""Kaggle job wrapper: python -m pilot.kjob push|status|pull <job> [--inputs DIR]

Token: ~/.kaggle/kaggle.json["key"] -> env KAGGLE_API_TOKEN (never printed). Datasets/kernels are always private.
Ledger: results/gpu_ledger.jsonl.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import polars as pl

from pilot import config as C

USER = os.getenv("KAGGLE_USER", "KAGGLE_USER")
KDIR = C.ROOT / "kaggle"
DATA = C.ROOT / "data" / "kaggle"
LEDGER = C.ROOT / "results" / "gpu_ledger.jsonl"
KERNEL_SRC = '''import glob, os, sys
d = os.path.dirname(glob.glob("/kaggle/input/**/job.json", recursive=True)[0])
sys.path.insert(0, d)
import {job}
{job}.main()
'''


def kaggle(*args: str) -> subprocess.CompletedProcess:
    cred = json.loads((Path.home() / ".kaggle" / "kaggle.json").read_text())
    env = {**os.environ, "KAGGLE_API_TOKEN": cred["key"], "PYTHONIOENCODING": "utf-8"}
    return subprocess.run(["uvx", "--from", "kaggle", "--with", "six", "kaggle", *args], env=env,
                          capture_output=True, text=True, encoding="utf-8")


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def prepare_ocr(indir: Path) -> None:
    """Pilot solution pages + problem crops -> indir (+ job.json manifest)."""
    pages = pl.read_parquet(C.PAGES_OUT).filter(pl.col("kind") == "solution")
    sol = []
    for r in pages.iter_rows(named=True):
        src = C.ROOT / r["local_path"]
        if src.exists() and src.stat().st_size > 0:
            rel = f"sol/{r['inst'][:8]}_{r['wb'][:8]}_{r['n']:04d}.webp"
            _link(src, indir / rel)
            sol.append({"url": r["url"], "path": rel})
    ids = pl.read_parquet(C.CROP_QC).filter(~pl.col("page_missing"))["id"].to_list()
    crops = []
    for i in ids:
        src = C.CROP_DIR / f"{i}.webp"
        if src.exists():
            _link(src, indir / "crops" / f"{i}.webp")
            crops.append({"id": i, "path": f"crops/{i}.webp"})
    (indir / "job.json").write_text(json.dumps({"sol": sol, "crops": crops}), encoding="utf-8")
    print(f"prepared ocr inputs: {len(sol)} solution pages, {len(crops)} crops")


INSTRUCTION = "Instruct: Given a math problem, retrieve problems solved with the same method\nQuery: "
RERANK_TASK = "Given a math problem, retrieve problems solved with the same method"


def prepare_embed(indir: Path) -> None:
    """All pilot items: OCR problem text + crops -> Z_img / Z_txt / Z_txt06 inputs (P5)."""
    items = pl.read_parquet(C.ITEMS_OUT).select("id")
    ocr = pl.read_parquet(C.PILOT_DIR / "ocr_prob.parquet").select("id", "text")
    df = items.join(ocr, on="id", how="left").with_columns(pl.col("text").fill_null(""))
    ids = pl.read_parquet(C.CROP_QC).filter(~pl.col("page_missing"))["id"].to_list()
    crops = []
    for i in ids:
        src = C.CROP_DIR / f"{i}.webp"
        if src.exists():
            _link(src, indir / "crops" / f"{i}.webp")
            crops.append({"id": i, "path": f"crops/{i}.webp"})
    (indir / "job.json").write_text(json.dumps({
        "mode": "embed", "ids": df["id"].to_list(), "texts": df["text"].to_list(), "crops": crops,
        "instruction": INSTRUCTION}), encoding="utf-8")
    print(f"prepared embed inputs: {df.height} texts, {len(crops)} crops")


def prepare_rerank(indir: Path) -> None:
    """(qid, cid) pairs + texts. Pairs: data/pilot/rerank_pairs_co24_todo.parquet if env KJOB_PAIRS=co24 (only pairs not
    yet in rerank_scores.json), else data/pilot/rerank_pairs.parquet (built by pilot.baselines)."""
    which = "rerank_pairs_co24_todo" if os.getenv("KJOB_PAIRS") == "co24" else "rerank_pairs"
    pairs = pl.read_parquet(C.PILOT_DIR / f"{which}.parquet")
    ocr = pl.read_parquet(C.PILOT_DIR / "ocr_prob.parquet")
    need = set(pairs["qid"]) | set(pairs["cid"])
    texts = {i: t for i, t in zip(ocr["id"], ocr["text"]) if i in need}
    (indir / "job.json").write_text(json.dumps({
        "mode": "rerank", "pairs": pairs.select("qid", "cid").rows(), "texts": texts,
        "instruction": RERANK_TASK}), encoding="utf-8")
    print(f"prepared rerank inputs: {pairs.height} pairs")


def prepare_solemb(indir: Path) -> None:
    """Label-eligible (linked, non-answer-key) solution block texts -> S_sol (P5 add-on, F_sol)."""
    from pilot.catalogue import eligible
    df = eligible()
    (indir / "job.json").write_text(json.dumps({
        "mode": "solemb", "ids": df["id"].to_list(), "texts": df["block_text"].to_list()}), encoding="utf-8")
    print(f"prepared solemb inputs: {df.height} solution blocks")


def smoke_subset(t: pl.DataFrame, n: int = 64) -> pl.DataFrame:
    """n triplets, round-robin over methods (smallest aid first inside a method) so every method is present."""
    groups = {m: g.sort("aid").to_dicts() for m, g in t.group_by("method", maintain_order=True)}
    out, k = [], 0
    while len(out) < n and any(k < len(g) for g in groups.values()):
        out += [g[k] for g in groups.values() if k < len(g)]
        k += 1
    return pl.DataFrame(out[:n])


def prepare_train(indir: Path) -> None:
    """P5b smoke: 64 L_txt triplets (data/pilot/triplets.parquet, train labels_v3m only), planned batch size min(32, n_methods)."""
    t = smoke_subset(pl.read_parquet(C.PILOT_DIR / "triplets.parquet"))
    bs = min(32, t["method"].n_unique())
    (indir / "job.json").write_text(json.dumps({
        "mode": "smoke", "n_steps": 60, "batch_size": bs, "also_gc": True, "also_gc_steps": 12,
        "triplets": t.select("anchor", "positive", "negative", "method").to_dicts()}), encoding="utf-8")
    print(f"prepared train smoke: {t.height} triplets, {t['method'].n_unique()} methods, batch {bs}")


def prepare_p6(indir: Path) -> None:
    """P6: ALL L_txt triplets (data/pilot/triplets.parquet, built from labels_claude TRAIN items only, 기타 excluded), 64-triplet
    and every pilot item's OCR text for the post-training embedding. 3 epochs, batch 8 (v2: no in-kernel guard)."""
    t = pl.read_parquet(C.PILOT_DIR / "triplets.parquet")
    assert t.height >= 600, f"only {t.height} triplets (< 600)"
    items = pl.read_parquet(C.ITEMS_OUT).select("id")
    ocr = pl.read_parquet(C.PILOT_DIR / "ocr_prob.parquet").select("id", "text")
    df = items.join(ocr, on="id", how="left").with_columns(pl.col("text").fill_null(""))
    cols = ("anchor", "positive", "negative", "method")
    (indir / "job.json").write_text(json.dumps({
        "mode": "p6", "epochs": 3, "batch_size": 8, "triplets": t.select(*cols).to_dicts(),
        "ids": df["id"].to_list(), "texts": df["text"].to_list(), "instruction": INSTRUCTION}), encoding="utf-8")
    print(f"prepared p6: {t.height} triplets, {t['method'].n_unique()} methods, {df.height} items to embed")


PREPARE = {"ocr": prepare_ocr, "embed": prepare_embed, "rerank": prepare_rerank, "solemb": prepare_solemb, "train": prepare_train,
           "p6": prepare_p6}


def _wait_dataset(ds: str, timeout_s: int = 900) -> None:
    t = time.time()
    while time.time() - t < timeout_s:
        r = kaggle("datasets", "status", ds)
        if "ready" in (r.stdout + r.stderr).lower():
            return
        time.sleep(15)
    raise SystemExit(f"dataset {ds} not ready after {timeout_s}s")


def push(job: str, inputs: str | None) -> None:
    indir = DATA / f"{job}_in"
    if inputs:
        shutil.rmtree(indir, ignore_errors=True)
        shutil.copytree(inputs, indir)
    else:
        shutil.rmtree(indir, ignore_errors=True)
        indir.mkdir(parents=True)
        PREPARE[job](indir)
    for f in (C.ROOT / "pilot" / "kernels").glob("*.py"):
        shutil.copy2(f, indir / f.name)
    ds = f"{USER}/spr-{job}-in"
    (indir / "dataset-metadata.json").write_text(json.dumps(
        {"title": f"spr {job} in", "id": ds, "licenses": [{"name": "other"}], "isPrivate": True}), encoding="utf-8")
    exists = kaggle("datasets", "status", ds)
    if "ready" in (exists.stdout + exists.stderr).lower():
        r = kaggle("datasets", "version", "-p", str(indir), "-m", job, "--dir-mode", "zip")
    else:
        r = kaggle("datasets", "create", "-p", str(indir), "--dir-mode", "zip")
    print(r.stdout[-600:], r.stderr[-600:])
    if r.returncode:
        raise SystemExit(f"dataset upload failed ({r.returncode})")
    time.sleep(10)
    _wait_dataset(ds)
    kd = KDIR / job
    kd.mkdir(parents=True, exist_ok=True)
    (kd / "kernel.py").write_text(KERNEL_SRC.format(job=job), encoding="utf-8")
    (kd / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/spr-{job}", "title": f"spr-{job}", "code_file": "kernel.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [ds]}, indent=1), encoding="utf-8")
    r = kaggle("kernels", "push", "-p", str(kd), "--accelerator", "NvidiaTeslaT4")
    print(r.stdout[-600:], r.stderr[-600:])
    if r.returncode:
        raise SystemExit(f"kernel push failed ({r.returncode})")
    print(f"pushed spr-{job}")


def status(job: str) -> str:
    r = kaggle("kernels", "status", f"{USER}/spr-{job}")
    out = (r.stdout + r.stderr).strip()
    print(out)
    return out


def pull(job: str) -> None:
    out = DATA / f"{job}_out"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    r = kaggle("kernels", "output", f"{USER}/spr-{job}", "-p", str(out))
    print(r.stdout[-600:], r.stderr[-600:])
    run = next(out.rglob("run.json"), None)
    if run is None:
        raise SystemExit("no run.json in output")
    rj = json.loads(run.read_text(encoding="utf-8"))
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"host": "kaggle-T4", "job": rj.get("tag", job), "wall_h": round(rj["wall_total_s"] / 3600, 3),
                            "ts": time.strftime("%Y-%m-%d %H:%M")}) + "\n")
    print("pulled", out, "wall_s", rj["wall_total_s"])
    if job == "ocr":
        ingest_ocr(run.parent, rj)
    elif job == "train":
        C.RES_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(run.parent / "train_smoke.json", C.RES_DIR / "train_smoke.json")
        print("ingested train_smoke.json")
    elif job == "p6":
        ingest_p6(run.parent)
    elif job in ("embed", "rerank", "solemb"):
        ingest_embed(run.parent, rj, job)


def ingest_p6(d: Path) -> None:
    """train_full.json -> results/pilot (suffix _vN if present); L_txt(.q).npy -> data/pilot/emb; adapter -> models/pilot/L_txt."""
    emb = C.PILOT_DIR / "emb"
    status = json.loads((d / "train_full.json").read_text(encoding="utf-8")).get("status")
    if status != "ok":
        raise SystemExit(f"P6 kernel status is {status!r}, not 'ok': nothing ingested (see {d / 'train_full.json'})")
    ids = (d / "ids.txt").read_text(encoding="utf-8")
    assert ids == (emb / "ids.txt").read_text(encoding="utf-8"), "P6 ids.txt differs from the Z_txt row order"
    for f in ("L_txt.npy", "L_txt.q.npy"):
        shutil.copy2(d / f, emb / f)
    dst = C.RES_DIR / "train_full.json"
    n = 1
    while dst.exists():
        n += 1
        dst = C.RES_DIR / f"train_full_v{n}.json"
    shutil.copy2(d / "train_full.json", dst)
    if (d / "adapter").exists():
        shutil.copytree(d / "adapter", C.ROOT / "models" / "pilot" / "L_txt", dirs_exist_ok=True)
    print("ingested p6 ->", dst.name)


def ingest_embed(d: Path, rj: dict, job: str) -> None:
    emb = C.PILOT_DIR / "emb"
    emb.mkdir(parents=True, exist_ok=True)
    for f in d.glob("*.npy"):
        shutil.copy2(f, emb / f.name)
    for f in d.glob("ids*.txt"):
        shutil.copy2(f, emb / f.name)
    if (d / "rerank.json").exists():  # merge: new pairs added, existing scores kept (never overwritten)
        dst = C.PILOT_DIR / "rerank_scores.json"
        merged = json.loads(dst.read_text(encoding="utf-8")) if dst.exists() else {}
        new = json.loads((d / "rerank.json").read_text(encoding="utf-8"))
        merged.update({k: v for k, v in new.items() if k not in merged})
        dst.write_text(json.dumps(merged), encoding="utf-8")
    C.RES_DIR.mkdir(parents=True, exist_ok=True)
    (C.RES_DIR / f"p5_{job}_run.json").write_text(json.dumps(rj, indent=1, ensure_ascii=False), encoding="utf-8")
    print("ingested", job, json.dumps(rj.get("info"), ensure_ascii=False)[:600])


def ingest_ocr(d: Path, rj: dict) -> None:
    """ocr_sol.json -> data/pilot/ocr_sol.json; ocr_prob.json -> ocr_prob.parquet; throughput -> results/pilot."""
    shutil.copy2(d / "ocr_sol.json", C.PILOT_DIR / "ocr_sol.json")
    prob = json.loads((d / "ocr_prob.json").read_text(encoding="utf-8"))
    pl.DataFrame({"id": list(prob), "text": list(prob.values()), "n_chars": [len(t) for t in prob.values()]}
                 ).write_parquet(C.PILOT_DIR / "ocr_prob.parquet")
    tp = {k: rj[k] for k in ("gpu", "vllm", "n_pages", "n_halves", "n_crops", "sol_s", "prob_s", "halves_per_s",
                              "crops_per_s", "wall_total_s", "failed_sol", "failed_prob")}
    tp["s_per_page"] = round(rj["sol_s"] / rj["n_pages"], 2)
    tp["s_per_crop"] = round(rj["prob_s"] / rj["n_crops"], 3)
    C.RES_DIR.mkdir(parents=True, exist_ok=True)
    (C.RES_DIR / "throughput.json").write_text(json.dumps(tp, indent=1), encoding="utf-8")
    print("ingested", tp)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["push", "status", "pull"])
    ap.add_argument("job")
    ap.add_argument("--inputs")
    a = ap.parse_args()
    {"push": lambda: push(a.job, a.inputs), "status": lambda: status(a.job), "pull": lambda: pull(a.job)}[a.cmd]()


if __name__ == "__main__":
    main()
