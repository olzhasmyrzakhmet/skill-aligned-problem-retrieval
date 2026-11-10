"""Idea A training: LoRA on Qwen3-Embedding-4B through the isolated bank/kernels/idea_a_lora.py kernel. Norm: SOLUTION_BRAIN.md 6.9.

python -m bank.idea_a_train build [--labels FILE]   data/kaggle/idea_a_lora_in/job.json + a report; no network
python -m bank.idea_a_train push                    uploads and starts the private Kaggle job (spends T4 hours)
python -m bank.idea_a_train status | pull           state; outputs and GPU ledger

Training labels are the Idea A labeler's verdicts on the top-20 pool. Every reserved evaluation/review endpoint and its connected duplicate
family is excluded. Validation candidate families are also excluded from training. Positive: exact or ok. Negative: no. Review: dropped.
These are experimental automatic labels, not validated human truth. Old grades and the L2 examples are never read.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
import uuid

import polars as pl

from bank.fetch import BANK
from pilot import config as C

JOB = "idea_a_lora"
KDATA = C.ROOT / "data" / "kaggle"
LABELS = BANK / "idea_a" / "rerank_a.parquet"
RAW_DIR = C.ROOT / "data" / "raw" / "problems"
INSTRUCTION = "Instruct: Given a math problem, retrieve problems solved with the same method\nQuery: "  # = Z_txt, so the comparison changes only the training
VARIANTS = [{"name": "A", "margin": 0.05, "mweight": 5.0, "lr": 1e-4}, {"name": "B", "margin": 0.15, "mweight": 5.0, "lr": 1e-4}]
BATCH = 6
STEPS = 750
TRAIN_BUDGET_S = 5400  # the last L2 run took about 7 s per step on a T4
SCALE = 20.0
MAX_POS_PER_Q = 3
MAX_COPY_SHARE = 0.25
N_VAL = 150
MIN_TRAIN = 500


def h(*x: str) -> str:
    return hashlib.sha256("|".join(("idea-a-train",) + x).encode()).hexdigest()


def held_ids(bank=None) -> set[str]:
    from bank.idea_a_training import discover_exclusions
    return discover_exclusions(BANK if bank is None else bank)[0]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temp, path)


def conflicting_label_blocks(rows: list[dict], fam: dict[str, str]) -> set[tuple[str, str]]:
    """Directed query-family/candidate-family blocks with both automatic yes and no; review is neither."""
    signs: dict[tuple[str, str], int] = {}
    for row in rows:
        sign = 1 if row["verdict"] in ("exact", "ok") else 2 if row["verdict"] == "no" else 0
        key = (fam[row["qid"]], fam[row["cid"]])
        signs[key] = signs.get(key, 0) | sign
    return {key for key, value in signs.items() if value == 3}


def examples(rows: list[dict], held_fam: set[str], fam: dict[str, str], val_fam: set[str]) -> tuple[list[dict], dict]:
    """rows: labels of one or many queries. Returns training triplets as ids, and counts. Every endpoint outside held and validation families."""
    conflicts = conflicting_label_blocks(rows, fam)
    all_positive_families: dict[str, set[str]] = {}
    for row in rows:
        if row["verdict"] in ("exact", "ok"):
            all_positive_families.setdefault(fam[row["qid"]], set()).add(fam[row["cid"]])
    clean = [row for row in rows if (fam[row["qid"]], fam[row["cid"]]) not in conflicts]
    by: dict[str, list[dict]] = {}
    for r in clean:
        by.setdefault(r["qid"], []).append(r)
    out, n = [], {"q_seen": 0, "q_no_pos": 0, "q_no_neg": 0, "q_used": 0, "copy_dropped": 0,
                  "conflict_blocks_removed": len(conflicts), "conflict_rows_removed": len(rows) - len(clean)}
    banned = held_fam | val_fam
    for q, cs in sorted(by.items(), key=lambda kv: h("q", kv[0])):
        n["q_seen"] += 1
        if fam[q] in banned:
            continue
        ok = [c for c in cs if fam[c["cid"]] not in banned and fam[c["cid"]] != fam[q]]
        pos = [c for c in ok if c["verdict"] in ("exact", "ok")]
        positive_families = all_positive_families.get(fam[q], set())
        neg = sorted((c for c in ok if c["verdict"] == "no" and fam[c["cid"]] not in positive_families),
                     key=lambda c: c["z_rank"])  # Exclude every positive family, including positives outside the selected top three.
        if not pos:
            n["q_no_pos"] += 1
            continue
        if not neg:
            n["q_no_neg"] += 1
            continue
        # prefer exact, then the positives the text search ranks lowest: those are what the training has to lift
        pos.sort(key=lambda c: (c["verdict"] != "exact", -c["z_rank"]))
        n["q_used"] += 1
        for i, c in enumerate(pos[:MAX_POS_PER_Q]):
            na = neg[min(i, len(neg) - 1)]
            nb = neg[min(i + 1, len(neg) - 1)]
            if fam[na["cid"]] in positive_families or fam[nb["cid"]] in positive_families:
                raise ValueError("negative family conflicts with an automatic positive for this query family")
            out.append({"qid": q, "pos": c["cid"], "neg_a": na["cid"], "neg_b": nb["cid"], "relation": c["relation"], "flag": int(na["failed"] in (5, 7))})
    copies = [e for e in out if e["relation"] == "copy"]
    others = [e for e in out if e["relation"] != "copy"]
    cap = int(MAX_COPY_SHARE / (1 - MAX_COPY_SHARE) * len(others))
    if len(copies) > cap:
        n["copy_dropped"] = len(copies) - cap
        copies = sorted(copies, key=lambda e: h("copy", e["qid"], e["pos"]))[:cap]
    res = others + copies
    random.Random(17).shuffle(res)
    return res, n


def families(items: pl.DataFrame, raw_paths=None) -> dict[str, str]:
    """Full parent-edge closure touching bank IDs, without materializing the entire raw table as Python objects."""
    from bank.idea_a_training import family_components
    paths = sorted(RAW_DIR.glob("*.parquet")) if raw_paths is None else list(raw_paths)
    if not paths:
        raise ValueError("raw parentProblemId metadata required")
    columns = [c for c in ("id", "dup_group", "parentProblemId") if c in items.columns]
    base = items.select(columns).to_dicts()
    known = set(items["id"].to_list()) | {r["parentProblemId"] for r in base if r.get("parentProblemId")}
    edges: set[tuple[str, str]] = set()
    while True:
        before = len(known)
        for path in paths:
            relevant = (pl.scan_parquet(path).select("id", "parentProblemId")
                        .filter(pl.col("parentProblemId").is_not_null())
                        .filter(pl.col("id").is_in(list(known)) | pl.col("parentProblemId").is_in(list(known)))
                        .collect())
            for child, parent in relevant.iter_rows():
                edges.add((child, parent))
                known.update((child, parent))
        if len(known) == before:
            break
    return family_components(base, ({"id": child, "parentProblemId": parent} for child, parent in sorted(edges)))


def build(labels_path=LABELS) -> None:
    """Validate and stage a new package. A failed attempt preserves the old bytes but disables submission."""
    from bank.idea_a_training import discover_exclusions
    from bank import idea_a_bank as B
    labels_path = Path(labels_path)
    status_path = KDATA / f"{JOB}_build_status.json"
    write_json(status_path, {"status": "building"})
    try:
        raw_paths = sorted(RAW_DIR.glob("*.parquet"))
        source_paths = [labels_path, BANK / "items.parquet", BANK / "idea_a" / "text_a.parquet", B.DUPS] + raw_paths
        sources = [{"path": str(p.resolve()), "sha256": sha256(p)} for p in source_paths]
        labels = pl.read_parquet(labels_path)
        items = pl.read_parquet(BANK / "items.parquet")
        ta = pl.read_parquet(BANK / "idea_a" / "text_a.parquet")
        text = dict(ta.select("id", "text").iter_rows())
        missing = set(ta.filter(pl.col("status") == "missing")["id"].to_list())
        usable = {i for i, t in text.items() if isinstance(t, str) and t.strip() and i not in missing}
        fam = B.text_families(families(items, raw_paths))
        held, exclusion_sources = discover_exclusions(BANK)
        held_fam = {fam[i] for i in held if i in fam}
        rows = labels.select("qid", "cid", "z_rank", "verdict", "relation", "failed").to_dicts()
        item_ids = set(items["id"].to_list())
        if any(r[k] not in item_ids for r in rows for k in ("qid", "cid")):
            raise ValueError("label endpoint not in bank")
        if any(r["verdict"] not in {"exact", "ok", "no", "review"} for r in rows):
            raise ValueError("unknown Idea A verdict")
        if len({(r["qid"], r["cid"]) for r in rows}) != len(rows):
            raise ValueError("duplicate directed label pair")
        original_n = len(rows)
        conflicts = conflicting_label_blocks(rows, fam)
        conflict_rows = sum((fam[r["qid"]], fam[r["cid"]]) in conflicts for r in rows)
        rows = [r for r in rows if (fam[r["qid"]], fam[r["cid"]]) not in conflicts
                and r["verdict"] != "review" and r["qid"] in usable and r["cid"] in usable
                and fam[r["qid"]] not in held_fam and fam[r["cid"]] not in held_fam and fam[r["qid"]] != fam[r["cid"]]]
        by_q: dict[str, list[dict]] = {}
        for r in rows:
            by_q.setdefault(r["qid"], []).append(r)
        val_rows, val_fam = {}, set()
        for q in sorted(by_q, key=lambda q: h("val", q)):
            if len(val_rows) == N_VAL:
                break
            if fam[q] in val_fam:
                continue
            candidates, seen = [], set()
            for r in sorted(by_q[q], key=lambda r: r["z_rank"]):
                if fam[r["cid"]] not in seen:
                    candidates.append(r)
                    seen.add(fam[r["cid"]])
            if not any(r["verdict"] in ("exact", "ok") for r in candidates) or not any(r["verdict"] == "no" for r in candidates):
                continue
            val_rows[q] = candidates
            val_fam.update({fam[q]} | seen)
        if len(val_rows) < N_VAL:
            raise ValueError(f"only {len(val_rows)} usable validation queries, require {N_VAL}")
        train, counts = examples(rows, held_fam, fam, val_fam)
        if len(train) < MIN_TRAIN:
            raise ValueError(f"only {len(train)} examples, {counts}: refusing to build")
        used = {i for e in train for i in (e["qid"], e["pos"], e["neg_a"], e["neg_b"])}
        val_ids = set(val_rows) | {r["cid"] for cs in val_rows.values() for r in cs}
        assert not {fam[i] for i in used} & (held_fam | val_fam)
        assert not {fam[i] for i in val_ids} & held_fam
        gain = {"exact": 2, "ok": 1, "no": 0}
        val = [{"q": text[q], "cands": [{"text": text[c["cid"]], "gain": gain[c["verdict"]], "z_rank": c["z_rank"]} for c in cs]}
               for q, cs in val_rows.items()]
        # Encoding reserved queries is inference only. Their labels/content are absent from train/validation above.
        q_ids = sorted(set(labels["qid"].to_list()) | (held & item_ids))
        job = {"mode": "l2", "train": [{"anchor": INSTRUCTION + text[e["qid"]], "positive": text[e["pos"]], "neg_a": text[e["neg_a"]], "neg_b": text[e["neg_b"]], "flag": e["flag"]} for e in train],
               "val": val, "ids": items["id"].to_list(), "texts": [text.get(i) or "" for i in items["id"].to_list()],
               "q_ids": q_ids, "q_texts": [text.get(i) or "" for i in q_ids], "instruction": INSTRUCTION,
               "variants": VARIANTS, "batch_size": BATCH, "steps": STEPS, "train_budget_s": TRAIN_BUDGET_S, "scale": SCALE}
        split = {"train": train, "validation": val_rows, "held_ids": sorted(held), "held_families": sorted(held_fam),
                 "validation_families": sorted(val_fam), "exclusion_sources": exclusion_sources}
        report = {"examples": len(train), "relations": {r: sum(e["relation"] == r for e in train) for r in ("copy", "story", "apply")},
                  "flagged": sum(e["flag"] for e in train), "counts": counts, "val_queries": len(val), "held_ids": len(held),
                  "validation_endpoints": len(val_ids), "train_endpoints": len(used), "filtered_label_rows": original_n - len(rows),
                  "conflict_blocks_removed": len(conflicts), "conflict_rows_removed": conflict_rows,
                  "conflict_policy": "Remove every row of directed (query_family, candidate_family) blocks containing both exact/ok and no before train/validation selection.",
                  "builder_sha256": sha256(Path(__file__)),
                  "missing_or_empty_items": len(item_ids - usable), "labels_file": str(labels_path), "labels_sha256": sources[0]["sha256"],
                  "steps": STEPS, "batch": BATCH, "variants": VARIANTS, "source_files": sources,
                  "note": "Experimental automatic Idea A labels: labeler validation failed. This is not human-verified training truth.",
                  "input_representation": "Repaired plain text, matching A0 embeddings; figure descriptions are not appended. Semantic completeness is not established."}
        if any(sha256(Path(s["path"])) != s["sha256"] for s in sources) or discover_exclusions(BANK)[1] != exclusion_sources:
            raise ValueError("inputs changed during build; rebuild from a stable snapshot")
        indir = KDATA / f"{JOB}_in"
        stage = KDATA / f".{JOB}_build_{uuid.uuid4().hex}"
        archive = KDATA / f"{JOB}_in_archive" / uuid.uuid4().hex
        if any(not p.resolve().is_relative_to(C.ROOT.resolve()) or not p.resolve().is_relative_to(KDATA.resolve())
               for p in (indir, stage, archive)):
            raise ValueError("package move outside workspace/KDATA refused")
        stage.mkdir(parents=True)
        write_json(stage / "job.json", job)
        write_json(stage / "split_manifest.json", split)
        write_json(stage / "build_report.json", report)
        source_root = Path(__file__).resolve().parents[1]
        for f in (source_root / "pilot" / "kernels" / "common_k.py", source_root / "bank" / "kernels" / "idea_a_lora.py",
                  source_root / "bank" / "idea_a_model.py"):
            shutil.copy2(f, stage / f.name)
        package = {p.name: sha256(p) for p in stage.iterdir()}
        if indir.exists():
            archive.parent.mkdir(parents=True, exist_ok=True)
            os.replace(indir, archive)
        try:
            os.replace(stage, indir)
        except BaseException:
            if archive.exists() and not indir.exists():
                os.replace(archive, indir)
            raise
        write_json(status_path, {"status": "ready", "package_files": package, "exclusion_sources": exclusion_sources})
        write_json(BANK / "idea_a" / "train_report.json", report)
        print(json.dumps(report, ensure_ascii=False)[:1200])
    except BaseException as error:
        write_json(status_path, {"status": "failed", "error": str(error)[:1000]})
        raise


def check_ready_package() -> dict:
    """Refuse a stale/partially replaced build, including newly reserved evaluation sets."""
    from bank.idea_a_training import discover_exclusions
    status_path = KDATA / f"{JOB}_build_status.json"
    if not status_path.exists():
        raise ValueError("run build first: no ready package receipt")
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if status.get("status") != "ready":
        raise ValueError("build is not ready (building or failed)")
    indir = KDATA / f"{JOB}_in"
    for name, expected in status["package_files"].items():
        path = indir / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"package hash changed: {name}")
    if discover_exclusions(BANK)[1] != status["exclusion_sources"]:
        raise ValueError("evaluation reservations changed: rebuild before submission")
    report = json.loads((indir / "build_report.json").read_text(encoding="utf-8"))
    for source in report["source_files"]:
        path = Path(source["path"])
        if not path.is_file() or sha256(path) != source["sha256"]:
            raise ValueError(f"source changed since build: {path}")
    return status


def push() -> None:
    from pilot import kjob as K
    check_ready_package()
    indir = KDATA / f"{JOB}_in"
    if not (indir / "job.json").exists():
        sys.exit("run build first")
    ds = f"{K.USER}/spr-{JOB.replace('_', '-')}-in"
    (indir / "dataset-metadata.json").write_text(json.dumps({"title": f"spr {JOB} in".replace("_", " "), "id": ds, "licenses": [{"name": "other"}], "isPrivate": True}), encoding="utf-8")
    exists = K.kaggle("datasets", "status", ds)
    r = K.kaggle("datasets", "version", "-p", str(indir), "-m", JOB, "--dir-mode", "zip") if "ready" in (exists.stdout + exists.stderr).lower() else K.kaggle("datasets", "create", "-p", str(indir), "--dir-mode", "zip")
    print(r.stdout[-300:], r.stderr[-300:])
    if r.returncode:
        sys.exit("dataset upload failed")
    time.sleep(10)
    K._wait_dataset(ds)
    kd = K.KDIR / JOB
    kd.mkdir(parents=True, exist_ok=True)
    (kd / "kernel.py").write_text(K.KERNEL_SRC.format(job="idea_a_lora"), encoding="utf-8")
    slug = f"spr-{JOB.replace('_', '-')}"
    (kd / "kernel-metadata.json").write_text(json.dumps({"id": f"{K.USER}/{slug}", "title": slug, "code_file": "kernel.py", "language": "python", "kernel_type": "script",
                                                         "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [ds]}, indent=1), encoding="utf-8")
    check_ready_package()  # Reservations or repaired inputs may have changed while the dataset uploaded.
    r = K.kaggle("kernels", "push", "-p", str(kd), "--accelerator", "NvidiaTeslaT4")
    print(r.stdout[-300:], r.stderr[-300:])
    if r.returncode:
        sys.exit("kernel push failed")
    print("pushed", slug, time.strftime("%H:%M:%S"))


def pull() -> None:
    from pilot import kjob as K
    slug = f"spr-{JOB.replace('_', '-')}"
    out = KDATA / f"{JOB}_out"
    # Never clear the last downloaded model on a network failure or partial download.
    pending = KDATA / f".{JOB}_download_{uuid.uuid4().hex}"
    pending.mkdir(parents=True)
    r = K.kaggle("kernels", "output", f"{K.USER}/{slug}", "-p", str(pending))
    print(r.stdout[-300:], r.stderr[-300:])
    if r.returncode:
        sys.exit("output download failed; previous artifacts preserved")
    run = next(pending.rglob("run.json"), None)
    if run is None:
        sys.exit("no run.json: not finished or failed")
    rj = json.loads(run.read_text(encoding="utf-8"))
    print(json.dumps({k: v for k, v in rj.items() if k not in ("log",)}, ensure_ascii=False)[:1200])
    run_id = sha256(run)
    record_gpu_run(K.LEDGER, rj, run_id)
    # A zero exit code in the historical kernel is insufficient: worker exceptions were caught.
    successful = []
    for variant in VARIANTS:
        result_path = run.parent / variant["name"] / "result.json"
        if not result_path.exists():
            continue
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if (result.get("status") != "ok" or result.get("steps_done", 0) <= 0 or result.get("nan", 1) != 0
                or result.get("adapter_changed") is not True):
            continue
        import numpy as np
        folder = result_path.parent
        paths = [folder / n for n in ("lora_state.pt", "ids.txt", "q_ids.txt", "L2.npy", "L2.q.npy")]
        if not all(p.is_file() for p in paths):
            continue
        docs, queries = None, None
        try:
            docs, queries = np.load(folder / "L2.npy", mmap_mode="r"), np.load(folder / "L2.q.npy", mmap_mode="r")
            if docs.ndim != 2 or queries.ndim != 2 or docs.shape[1] != queries.shape[1] or not np.isfinite(docs).all() or not np.isfinite(queries).all():
                continue
            if len((folder / "ids.txt").read_text(encoding="utf-8").splitlines()) != len(docs) or len((folder / "q_ids.txt").read_text(encoding="utf-8").splitlines()) != len(queries):
                continue
            successful.append(variant["name"])
        finally:
            # Windows cannot rename a directory containing an open memory-mapped file.
            for array in (docs, queries):
                if isinstance(array, np.memmap):
                    array._mmap.close()
    if not successful:
        sys.exit(f"no successful trained variant; diagnostics retained in {pending}; previous artifacts preserved")
    from bank.kernels.idea_a_lora import select_variant
    selected = select_variant(run.parent, successful)
    selection_file = run.parent / "selected_model.json"
    if not selection_file.is_file():
        sys.exit("missing pre-test model selection receipt; previous artifacts preserved")
    original_selection = json.loads(selection_file.read_text(encoding="utf-8"))
    if (original_selection.get("variant") != selected["variant"]
            or original_selection.get("artifact_sha256") != selected["artifact_sha256"]
            or original_selection.get("reload_smoke_sha256") != selected["reload_smoke_sha256"]):
        sys.exit("model selection/adapter integrity mismatch; previous artifacts preserved")
    relative_run = run.relative_to(pending)
    # Resolved paths are checked before directory moves; all archives stay in the workspace.
    paths = [pending, out]
    archive = KDATA / f"{JOB}_out_archive" / f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    paths.append(archive)
    if any(not p.resolve().is_relative_to(C.ROOT.resolve()) or not p.resolve().is_relative_to(KDATA.resolve()) for p in paths):
        raise ValueError("artifact move outside workspace/KDATA refused")
    if out.exists():
        existing = next(out.rglob("run.json"), None)
        if existing is not None and sha256(existing) == run_id:
            print("already pulled", existing.parent, "; duplicate download retained at", pending)
            return
        archive.parent.mkdir(parents=True, exist_ok=True)
        os.replace(out, archive)
    try:
        os.replace(pending, out)
    except BaseException:
        if archive.exists() and not out.exists():
            os.replace(archive, out)
        raise
    write_json(out / "pull_receipt.json", {"run_id": run_id, "successful_variants": [c["variant"] for c in selected["candidates"]],
                                          "selected": selected, "run_file": str(relative_run), "artifact_ready": True,
                                          "benchmark_goal_complete": False})
    print("pulled", (out / relative_run).parent)


def record_gpu_run(ledger: Path, run: dict, run_id: str) -> bool:
    """Charge each downloaded run once; even a failed training attempt consumed allocation time."""
    wall = float(run["wall_total_s"])
    cards = int(run.get("allocated_cards", run.get("n_gpu", 0)))
    if not math.isfinite(wall) or wall < 0 or cards < 0:
        raise ValueError("invalid GPU allocation duration")
    entries = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()] if ledger.exists() else []
    if any(e.get("job") == JOB and e.get("receipt_id") == run_id for e in entries):
        return False
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"host": "kaggle-T4", "job": JOB, "receipt_id": run_id, "wall_h": round(wall * cards / 3600, 6),
                            "allocated_cards": cards, "ts": time.strftime("%Y-%m-%d %H:%M"),
                            "note": "Allocated visible GPUs times observed worker-wall duration; idempotent by run.json SHA256."}) + "\n")
    return True


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    c = sys.argv[1] if len(sys.argv) > 1 else ""
    if c == "build":
        from pathlib import Path
        build(Path(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[2] == "--labels" else LABELS)
    elif c == "push":
        push()
    elif c == "status":
        from pilot import kjob as K
        K.status(f"{JOB.replace('_', '-')}")
    elif c == "pull":
        pull()
    else:
        sys.exit(__doc__)
