"""Second Idea A training run, hypothesis H4 in research/idea_a_hypotheses_20261105.md: more steps, and a variant trained on "exact" positives only.

python -m bank.idea_a_train2 build     data/kaggle/idea_a_lora2_in from the approved first package; no network
python -m bank.idea_a_train2 push      uploads and starts the private Kaggle job (spends T4 hours)
python -m bank.idea_a_train2 pull      outputs and GPU ledger

Nothing of the first package changes. Train and validation rows, held-out families, text and instruction are copied from it, so its leakage checks still hold.
The first kernel reads one training list, so the staged copy reads a per-variant list when the job has one.
"""
import json
import shutil
import sys
import time
from pathlib import Path

import polars as pl

from bank.fetch import BANK
from pilot import config as C
from pilot import kjob as K

JOB = "idea_a_lora2"
SLUG = "spr-idea-a-lora2"
KDATA = C.ROOT / "data" / "kaggle"
SRC = KDATA / "idea_a_lora_in"
IN = KDATA / f"{JOB}_in"
OUT = KDATA / f"{JOB}_out"
STEPS = 1200
BUDGET_S = 9000
VARIANTS = [{"name": "C", "margin": 0.15, "mweight": 5.0, "lr": 1e-4}, {"name": "D", "margin": 0.15, "mweight": 5.0, "lr": 1e-4}]
KERNEL_OLD = 'ex = job["train"]'
KERNEL_NEW = 'ex = job.get("train_" + vname, job["train"])'


def exact_only(train: list[dict], ids: list[dict], verdict: dict[tuple[str, str], str]) -> list[dict]:
    """The job's rows whose positive the labeler called exact. train and ids are parallel lists."""
    if len(train) != len(ids):
        raise ValueError("job and split rows differ")
    return [t for t, e in zip(train, ids) if verdict[(e["qid"], e["pos"])] == "exact"]


def patch_kernel(src: str) -> str:
    if src.count(KERNEL_OLD) != 1:
        raise ValueError("kernel line not found once")
    return src.replace(KERNEL_OLD, KERNEL_NEW)


def build() -> None:
    job = json.loads((SRC / "job.json").read_text(encoding="utf-8"))
    split = json.loads((SRC / "split_manifest.json").read_text(encoding="utf-8"))
    verdict = {(q, c): v for q, c, v in pl.read_parquet(BANK / "idea_a" / "rerank_a.parquet").select("qid", "cid", "verdict").iter_rows()}
    text = dict(pl.read_parquet(BANK / "idea_a" / "text_a.parquet").select("id", "text").iter_rows())
    for t, e in zip(job["train"], split["train"]):  # the two lists must describe the same examples, in the same order
        if t["anchor"] != job["instruction"] + text[e["qid"]] or t["positive"] != text[e["pos"]]:
            raise ValueError("job and split rows are not parallel")
    job["train_D"] = exact_only(job["train"], split["train"], verdict)
    job |= {"variants": VARIANTS, "steps": STEPS, "train_budget_s": BUDGET_S}
    shutil.rmtree(IN, ignore_errors=True)
    IN.mkdir(parents=True)
    (IN / "job.json").write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    for f in ("common_k.py", "idea_a_model.py", "split_manifest.json"):
        shutil.copy2(SRC / f, IN / f)
    (IN / "idea_a_lora.py").write_text(patch_kernel((SRC / "idea_a_lora.py").read_text(encoding="utf-8")), encoding="utf-8")
    print("train C", len(job["train"]), "train D", len(job["train_D"]), "val", len(job["val"]), "steps", STEPS, "budget_s", BUDGET_S)


def push() -> None:
    if not (IN / "job.json").exists():
        sys.exit("run build first")
    ds = f"{K.USER}/{SLUG}-in"
    (IN / "dataset-metadata.json").write_text(json.dumps({"title": "spr idea a lora2 in", "id": ds, "licenses": [{"name": "other"}], "isPrivate": True}), encoding="utf-8")
    exists = K.kaggle("datasets", "status", ds)
    r = K.kaggle("datasets", "version", "-p", str(IN), "-m", JOB, "--dir-mode", "zip") if "ready" in (exists.stdout + exists.stderr).lower() else K.kaggle("datasets", "create", "-p", str(IN), "--dir-mode", "zip")
    print(r.stdout[-300:], r.stderr[-300:])
    if r.returncode:
        sys.exit("dataset upload failed")
    time.sleep(10)
    K._wait_dataset(ds)
    kd = K.KDIR / JOB
    kd.mkdir(parents=True, exist_ok=True)
    (kd / "kernel.py").write_text(K.KERNEL_SRC.format(job="idea_a_lora"), encoding="utf-8")
    (kd / "kernel-metadata.json").write_text(json.dumps({"id": f"{K.USER}/{SLUG}", "title": SLUG, "code_file": "kernel.py", "language": "python", "kernel_type": "script",
                                                         "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [ds]}, indent=1), encoding="utf-8")
    r = K.kaggle("kernels", "push", "-p", str(kd), "--accelerator", "NvidiaTeslaT4")
    print(r.stdout[-300:], r.stderr[-300:])
    if r.returncode:
        sys.exit("kernel push failed")
    print("pushed", SLUG, time.strftime("%H:%M:%S"))


def pull() -> None:
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    r = K.kaggle("kernels", "output", f"{K.USER}/{SLUG}", "-p", str(OUT))
    print(r.stdout[-200:], r.stderr[-200:])
    run = next(OUT.rglob("run.json"), None)
    if run is None:
        sys.exit("no run.json: not finished or failed")
    rj = json.loads(run.read_text(encoding="utf-8"))
    n = max(1, rj.get("n_gpu", 1))
    with K.LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"host": "kaggle-T4", "job": JOB, "wall_h": round(rj["wall_total_s"] * n / 3600, 3), "ts": time.strftime("%Y-%m-%d %H:%M"), "note": f"{n} T4, wall {rj['wall_total_s']} s"}) + "\n")
    for name in ("C", "D"):
        res = json.loads(next(OUT.rglob(f"{name}/result.json")).read_text(encoding="utf-8"))
        print(name, res.get("status"), res.get("steps_done"), {k: res.get("val", {}).get(k) for k in ("ndcg5_L2", "ndcg5_Z_txt", "delta")})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    c = sys.argv[1] if len(sys.argv) > 1 else ""
    if c == "build":
        build()
    elif c == "push":
        push()
    elif c == "pull":
        pull()
    else:
        sys.exit(__doc__)
