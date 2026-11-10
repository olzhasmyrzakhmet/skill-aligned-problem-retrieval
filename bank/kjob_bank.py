"""Kaggle jobs for the MVP bank, kjob-style but separate from pilot behaviour.

python -m bank.kjob_bank push|status|pull bankocr|bankemb
Datasets/kernels are private. Ledger: results/gpu_ledger.jsonl (same format as pilot.kjob).
T4 budget for the whole bank OCR: 4.0 h (kernel stops itself, see bank/kernels/bankocr.py).
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import polars as pl

from pilot import config as C
from pilot import kjob as K

BANK = C.ROOT / "data" / "bank"
KSRC = C.ROOT / "bank" / "kernels"
T4_BUDGET_H = 4.0
SAFETY_H = 0.4  # model download + vllm install + startup + last-shard overshoot
INSTRUCTION = K.INSTRUCTION  # pilot Z_txt query instruction


def spent_h(job: str) -> float:
    if not K.LEDGER.exists():
        return 0.0
    rows = [json.loads(x) for x in K.LEDGER.read_text(encoding="utf-8").splitlines() if x.strip()]
    return sum(r["wall_h"] for r in rows if str(r.get("job", "")).startswith(job))


def budget_s(job: str, spent: float | None = None, total: float = T4_BUDGET_H) -> float:
    """Kernel-side wall-time budget in seconds: total T4 hours minus already spent minus a safety margin."""
    left = total - (spent_h(job) if spent is None else spent) - SAFETY_H
    if left <= 0.25:
        raise SystemExit(f"T4 budget exhausted for {job}: {total} h total")
    return left * 3600


def prepare_bankocr(indir: Path) -> None:
    """Crops of bank items only (no solution pages). Skips ids already in data/bank/ocr_parts (resume across pushes)."""
    qc = pl.read_parquet(BANK / "crop_qc.parquet").filter(~pl.col("page_missing") & (pl.col("area") > 0))
    have = {p.stem for p in (BANK / "ocr_parts").glob("*.txt")} if (BANK / "ocr_parts").exists() else set()
    crops = []
    for i in qc["id"].to_list():
        src = BANK / "crops" / f"{i}.webp"
        if i not in have and src.exists():
            K._link(src, indir / "crops" / f"{i}.webp")
            crops.append({"id": i, "path": f"crops/{i}.webp"})
    b = budget_s("bankocr")
    (indir / "job.json").write_text(json.dumps({"crops": crops, "budget_s": b, "shard": 1056}), encoding="utf-8")
    print(f"prepared bankocr: {len(crops)} crops ({len(have)} already done), kernel budget {b / 3600:.2f} h")


def prepare_bankemb(indir: Path) -> None:
    """All bank items in items.parquet order: OCR text -> Z_txt docs + queries (pilot instruction)."""
    items = pl.read_parquet(BANK / "items.parquet").select("id")
    ocr = pl.read_parquet(BANK / "ocr_prob.parquet").select("id", "text")
    df = items.join(ocr, on="id", how="left").with_columns(pl.col("text").fill_null(""))
    (indir / "job.json").write_text(json.dumps({
        "mode": "embed", "systems": ["Z_txt"], "ids": df["id"].to_list(), "texts": df["text"].to_list(), "crops": [],
        "instruction": INSTRUCTION}), encoding="utf-8")
    print(f"prepared bankemb: {df.height} texts")


ZFIG_PATH = BANK / "emb" / "zfig"


def zfig_text(text: str | None, desc: str) -> str:
    """Z_fig document: the OCR text as Z_txt embeds it, plus a '[그림] description' line where a figure exists."""
    return (text or "") + "\n[그림] " + desc


def prepare_bankzfig(indir: Path) -> None:
    """Only items with a figure description: without one the Z_fig text equals the Z_txt text, so Z_txt rows are reused."""
    fig = pl.read_parquet(BANK / "figures.parquet").filter(pl.col("has_figure") & (pl.col("description").str.len_chars() > 0))
    ocr = pl.read_parquet(BANK / "ocr_prob.parquet").select("id", "text")
    df = fig.join(ocr, on="id", how="inner").sort("id")
    texts = [zfig_text(t, d) for t, d in zip(df["text"].to_list(), df["description"].to_list())]
    (indir / "job.json").write_text(json.dumps({
        "mode": "embed", "systems": ["Z_txt"], "ids": df["id"].to_list(), "texts": texts, "crops": [],
        "instruction": INSTRUCTION}), encoding="utf-8")
    print(f"prepared bankzfig: {df.height} texts with a figure description")


def prepare_bankcard(indir: Path) -> None:
    """Breakthrough experiment: card channels, ids are 'id|CHANNEL'."""
    c = pl.read_parquet(BANK / "bt" / "cards.parquet")
    ids, texts = [], []
    for r in c.iter_rows(named=True):
        for ch, t in (("KEY", r["KEY"]), ("DEEP", " ".join((r["GOAL"], r["KEY"], r["PLAN"], r["TRIGGER"]))), ("SKEL", r["SKELETON"])):
            ids.append(f"{r['id']}|{ch}")
            texts.append(t)
    for r in pl.read_parquet(BANK / "bt" / "planted_cards.parquet").iter_rows(named=True):
        for ch, t in (("TXT", r["text"]), ("KEY", r["KEY"]), ("DEEP", " ".join((r["GOAL"], r["KEY"], r["PLAN"], r["TRIGGER"]))), ("SKEL", r["SKELETON"])):
            ids.append(f"PL|{r['qid']}|{r['kind']}|{ch}")
            texts.append(t)
    (indir / "job.json").write_text(json.dumps({"mode": "embed", "systems": ["Z_txt"], "ids": ids, "texts": texts, "crops": [],
                                                "instruction": INSTRUCTION}), encoding="utf-8")
    print(f"prepared bankcard: {len(ids)} texts")


CARD_PATH = BANK / "emb" / "card"
PREPARE = {"bankocr": prepare_bankocr, "bankemb": prepare_bankemb, "bankzfig": prepare_bankzfig, "bankcard": prepare_bankcard}


def push(job: str) -> None:
    indir = K.DATA / f"{job}_in"
    shutil.rmtree(indir, ignore_errors=True)
    indir.mkdir(parents=True)
    PREPARE[job](indir)
    for f in list((C.ROOT / "pilot" / "kernels").glob("*.py")) + list(KSRC.glob("*.py")):
        shutil.copy2(f, indir / f.name)
    ds = f"{K.USER}/spr-{job}-in"
    (indir / "dataset-metadata.json").write_text(json.dumps(
        {"title": f"spr {job} in", "id": ds, "licenses": [{"name": "other"}], "isPrivate": True}), encoding="utf-8")
    exists = K.kaggle("datasets", "status", ds)
    if "ready" in (exists.stdout + exists.stderr).lower():
        r = K.kaggle("datasets", "version", "-p", str(indir), "-m", job, "--dir-mode", "zip")
    else:
        r = K.kaggle("datasets", "create", "-p", str(indir), "--dir-mode", "zip")
    print(r.stdout[-600:], r.stderr[-600:])
    if r.returncode:
        raise SystemExit(f"dataset upload failed ({r.returncode})")
    time.sleep(10)
    K._wait_dataset(ds)
    kd = K.KDIR / job
    kd.mkdir(parents=True, exist_ok=True)
    (kd / "kernel.py").write_text(K.KERNEL_SRC.format(job=job), encoding="utf-8")
    (kd / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{K.USER}/spr-{job}", "title": f"spr-{job}", "code_file": "kernel.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [ds]}, indent=1), encoding="utf-8")
    r = K.kaggle("kernels", "push", "-p", str(kd), "--accelerator", "NvidiaTeslaT4")
    print(r.stdout[-600:], r.stderr[-600:])
    if r.returncode:
        raise SystemExit(f"kernel push failed ({r.returncode})")
    print(f"pushed spr-{job}")


def ingest_bankocr(d: Path, rj: dict) -> None:
    """shards -> data/bank/ocr_parts/{id}.txt (kept across pulls) -> data/bank/ocr_prob.parquet (id, text, n_chars)."""
    parts = BANK / "ocr_parts"
    parts.mkdir(parents=True, exist_ok=True)
    n = 0
    for s in sorted(d.rglob("prob_*.json")):
        for i, t in json.loads(s.read_text(encoding="utf-8")).items():
            (parts / f"{i}.txt").write_text(t, encoding="utf-8")
            n += 1
    ids = pl.read_parquet(BANK / "items.parquet")["id"].to_list()
    got = {i: (parts / f"{i}.txt").read_text(encoding="utf-8") for i in ids if (parts / f"{i}.txt").exists()}
    pl.DataFrame({"id": list(got), "text": list(got.values()), "n_chars": [len(t) for t in got.values()]},
                 schema={"id": pl.String, "text": pl.String, "n_chars": pl.Int64}).write_parquet(BANK / "ocr_prob.parquet")
    print(f"ingested {n} texts; ocr_prob.parquet has {len(got)}/{len(ids)} items; complete={rj.get('complete')}")
    if not rj.get("complete"):
        print("INCOMPLETE: re-run `push bankocr` (only missing crops are re-sent), then pull again")


def ingest_bankemb(d: Path, rj: dict) -> None:
    emb = BANK / "emb"
    emb.mkdir(parents=True, exist_ok=True)
    for f in list(d.glob("*.npy")) + list(d.glob("ids*.txt")):
        shutil.copy2(f, emb / f.name)
    print("ingested bankemb", json.dumps(rj.get("info"), ensure_ascii=False)[:400])


def ingest_bankzfig(d: Path, rj: dict) -> None:
    """Kept apart from emb/Z_txt*: files go to emb/zfig/ (ids.txt, Z_txt.npy = Z_fig documents, Z_txt.q.npy = queries)."""
    ZFIG_PATH.mkdir(parents=True, exist_ok=True)
    for f in list(d.glob("*.npy")) + [d / "ids.txt"]:
        shutil.copy2(f, ZFIG_PATH / f.name)
    print("ingested bankzfig into", ZFIG_PATH, json.dumps(rj.get("info"), ensure_ascii=False)[:300])


def ingest_bankcard(d: Path, rj: dict) -> None:
    CARD_PATH.mkdir(parents=True, exist_ok=True)
    for f in list(d.glob("*.npy")) + [d / "ids.txt"]:
        shutil.copy2(f, CARD_PATH / f.name)
    print("ingested bankcard", json.dumps(rj.get("info"), ensure_ascii=False)[:300])


def pull(job: str) -> None:
    out = K.DATA / f"{job}_out"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    r = K.kaggle("kernels", "output", f"{K.USER}/spr-{job}", "-p", str(out))
    print(r.stdout[-600:], r.stderr[-600:])
    run = next(out.rglob("run.json"), None)
    if run is None:
        raise SystemExit("no run.json in output (kernel not finished or failed)")
    rj = json.loads(run.read_text(encoding="utf-8"))
    with K.LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"host": "kaggle-T4", "job": job if job in ("bankzfig", "bankcard") else rj.get("tag", job), "wall_h": round(rj["wall_total_s"] / 3600, 3),
                            "ts": time.strftime("%Y-%m-%d %H:%M")}) + "\n")
    print("pulled", out, "wall_s", rj["wall_total_s"])
    {"bankocr": ingest_bankocr, "bankemb": ingest_bankemb, "bankzfig": ingest_bankzfig, "bankcard": ingest_bankcard}[job](run.parent, rj)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["push", "status", "pull"])
    ap.add_argument("job", choices=list(PREPARE))
    a = ap.parse_args()
    {"push": lambda: push(a.job), "status": lambda: K.status(a.job), "pull": lambda: pull(a.job)}[a.cmd]()


if __name__ == "__main__":
    main()
