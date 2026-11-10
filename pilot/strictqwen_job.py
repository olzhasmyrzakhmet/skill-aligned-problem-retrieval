"""Isolated private Kaggle probe; label-blind inputs and bounded GPU usage.

python -m pilot.strictqwen_job prepare|launch|status|pull
No production ranking is changed. launch refuses a repeated submission.
"""
import argparse
from contextlib import contextmanager
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
JOB = "strictqwen_probe_20261104"
SLUG = "spr-strictqwen-probe-20261104"
REVISION = "22e683669bc0f0bd69640a1354a6d0aebcfeede5"
INDIR = ROOT / "data/kaggle" / f"{JOB}_in"
KDIR = ROOT / "kaggle" / JOB
OUTDIR = ROOT / "data/kaggle" / f"{JOB}_out"
MANIFEST = ROOT / "results/pilot/strictqwen_submission.json"


def pack_problem(statement: str, dna: dict) -> dict:
    profile = "\n".join(f"{label}: {dna.get(field) or ''}" for label, field in
                        [("Intention", "intent"), ("Decisive move", "move"), ("Plan", "plan"), ("Surface", "surface")])
    return {"statement": statement or "", "profile": profile}


def validate_job(job: dict) -> int:
    if job.get("model_id") != "Qwen/Qwen3-Reranker-4B" or not re.fullmatch("[a-f0-9]{40}", job.get("model_revision", "")):
        raise ValueError("model and exact revision must be fixed")
    if not 1 <= job.get("budget_s", 0) <= 1500:
        raise ValueError("kernel budget exceeds the reserved server timeout")
    if job.get("modes") != ["statement_profile", "profile_only"] or job.get("heads") != ["strict", "method", "clone"]:
        raise ValueError("fixed instruction heads and modes required")
    seen = set()
    for pair in job["pairs"]:
        if set(pair) != {"pair_id", "qid", "cid", "query", "candidate"}:
            raise ValueError("unexpected pair fields")
        if pair["pair_id"] in seen:
            raise ValueError("duplicate pair id")
        seen.add(pair["pair_id"])
        for key in ("query", "candidate"):
            if set(pair[key]) != {"statement", "profile"} or not all(isinstance(v, str) for v in pair[key].values()):
                raise ValueError("unexpected model-input fields; labels and answers are not allowed")
    return len(seen) * len(job["modes"]) * len(job["heads"])


def parse_gpu_quota(raw: str) -> dict:
    match = re.search(r"^GPU\s+([0-9.]+)h\s+([0-9.]+)h\s+([0-9.]+)h", raw, re.M)
    if not match:
        raise ValueError("GPU quota could not be verified")
    return dict(zip(("used_h", "remaining_h", "total_h"), map(float, match.groups())))


def private_metadata(owner: str, slug: str) -> tuple[dict, dict]:
    dataset = {"title": f"{slug} in", "id": f"{owner}/{slug}-in", "licenses": [{"name": "other"}], "isPrivate": True}
    kernel = {"id": f"{owner}/{slug}", "title": slug, "code_file": "kernel.py", "language": "python",
              "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
              "dataset_sources": [dataset["id"]]}
    return dataset, kernel


def validate_upload_files(input_dir: Path, kernel_dir: Path) -> None:
    for directory, allowed in [(Path(input_dir), {"job.json", "strictqwen.py", "dataset-metadata.json"}),
                               (Path(kernel_dir), {"kernel.py", "kernel-metadata.json"})]:
        found = set(directory.iterdir())
        if {p.name for p in found} != allowed or any(not p.is_file() for p in found):
            raise ValueError(f"unexpected files in upload directory: {directory}")


def save_state(state: dict, name: str, **extra) -> None:
    state.update(state=name, **extra)
    MANIFEST.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare() -> None:
    import polars as pl
    from pilot import kjob as K
    from pilot.gold_packets import pair_id
    if MANIFEST.exists() and json.loads(MANIFEST.read_text(encoding="utf-8")).get("state") != "prepared":
        raise RuntimeError("existing submitted/saved job must be observed, not prepared again")
    bank = ROOT / "data/bank"
    rankings = json.loads((bank / "eval9/rankings_all.json").read_text(encoding="utf-8"))
    pairs = sorted({(q, c) for lists in rankings.values() for q, cs in lists.items() for c in cs})
    text = dict(pl.read_parquet(bank / "ocr_prob.parquet").select("id", "text").iter_rows())
    dna = {r["id"]: r for r in pl.read_parquet(bank / "dna/dna.parquet").to_dicts()}
    figures = {r["id"]: r for r in pl.read_parquet(bank / "figures.parquet").to_dicts()}
    def problem(i):
        statement = text[i] or ""
        figure = figures.get(i, {})
        if figure.get("has_figure") and figure.get("description"):
            statement += "\nFigure description (model-generated): " + figure["description"]
        return pack_problem(statement, dna[i])
    job = {"pairs": [{"pair_id": pair_id(q, c), "qid": q, "cid": c, "query": problem(q), "candidate": problem(c)} for q, c in pairs],
           "model_id": "Qwen/Qwen3-Reranker-4B", "model_revision": REVISION,
           "max_length": 1536, "batch_size": 2, "budget_s": 1500,
           "modes": ["statement_profile", "profile_only"], "heads": ["strict", "method", "clone"]}
    expected = validate_job(job)
    if len(pairs) != 564:
        raise ValueError("different old eval9 input snapshot")
    source = ROOT / "bank/kernels/strictqwen.py"
    if not source.is_file():
        raise FileNotFoundError("strictqwen worker is not ready")
    INDIR.mkdir(parents=True, exist_ok=True); KDIR.mkdir(parents=True, exist_ok=True)
    dataset, kernel = private_metadata(K.USER, SLUG)
    (INDIR / "job.json").write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    shutil.copy2(source, INDIR / "strictqwen.py")
    (INDIR / "dataset-metadata.json").write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    if {p.name for p in INDIR.iterdir()} != {"job.json", "strictqwen.py", "dataset-metadata.json"}:
        raise ValueError("input upload directory contains unexpected files")
    (KDIR / "kernel.py").write_text(K.KERNEL_SRC.format(job="strictqwen"), encoding="utf-8")
    (KDIR / "kernel-metadata.json").write_text(json.dumps(kernel, indent=2), encoding="utf-8")
    hashes = {str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in [*INDIR.iterdir(), *KDIR.iterdir()] if p.is_file()}
    state = {"dataset": dataset["id"], "kernel": kernel["id"], "pairs": len(pairs), "expected_predictions": expected,
             "input_hashes": hashes, "model_revision": REVISION, "server_timeout_s": 1800,
             "allocated_cards": 2, "reserved_card_hours": 1.0, "project_cap_h": 25,
             "input_scope": "old eval9 pairs; no label or DB-answer fields; no eval10", "notes": []}
    save_state(state, "prepared")
    print(json.dumps({k: state[k] for k in ("state", "dataset", "kernel", "pairs", "expected_predictions", "reserved_card_hours")}))


def sdk_probe(kind: str, owner: str, slug: str) -> None:
    # Same existing credential adapter as pilot.kjob; the value is never printed.
    cred = json.loads((Path.home() / ".kaggle/kaggle.json").read_text(encoding="utf-8"))
    os.environ["KAGGLE_API_TOKEN"] = cred["key"]
    from kaggle import api
    try:
        with api.build_kaggle_client() as client:
            if kind == "dataset":
                from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
                req = ApiGetDatasetRequest(); req.owner_slug = owner; req.dataset_slug = slug
                got = client.datasets.dataset_api_client.get_dataset(req)
                result = {"kind": kind, "ref": f"{owner}/{slug}", "exists": True, "is_private": got.is_private}
            else:
                from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
                req = ApiGetKernelRequest(); req.user_name = owner; req.kernel_slug = slug
                got = client.kernels.kernels_api_client.get_kernel(req).metadata
                result = {"kind": kind, "ref": f"{owner}/{slug}", "exists": True, "is_private": got.is_private,
                          "dataset_sources": list(got.dataset_data_sources)}
    except Exception as exc:
        code = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
        if code == 404 or re.search(r"\b404\b", str(exc)):
            result = {"kind": kind, "ref": f"{owner}/{slug}", "exists": False, "is_private": None, "http_status": 404}
        else:
            raise RuntimeError(f"remote lookup failed: {type(exc).__name__}, status {code}; absence not established") from None
    print(json.dumps(result))


def verify_remote(kind: str, ref: str, exists: bool = True) -> dict:
    owner, slug = ref.split("/", 1)
    cmd = ["uvx", "--from", "kaggle", "--with", "six", "python", "-B", "-X", "utf8", "-m", "pilot.strictqwen_job", "sdk-probe", "--kind", kind, "--owner", owner, "--slug", slug]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=90)
    if result.returncode:
        raise RuntimeError(f"remote {kind} privacy lookup failed (exit {result.returncode})")
    records = [json.loads(s) for s in result.stdout.splitlines() if s.startswith("{")]
    if len(records) != 1 or records[0].get("exists") is not exists:
        raise RuntimeError(f"remote {kind} existence does not match expected {exists}; do not overwrite a collision")
    if exists and records[0].get("is_private") is not True:
        raise RuntimeError(f"remote {kind} is not verified private")
    return records[0]


def inventory_absence(kind: str, ref: str) -> dict:
    """Owner inventories expose private objects; a missing exact GET can be 403."""
    from pilot import kjob as K
    group = "datasets" if kind == "dataset" else "kernels"
    owner = ref.split("/", 1)[0]
    sentinel = f"{owner}/spr-bankco24" + ("-in" if kind == "dataset" else "")
    verify_remote(kind, sentinel)  # Authentication must expose a known private object.
    seen, pages = set(), []
    for page in range(1, 101):
        result = K.kaggle(group, "list", "--mine", "--csv", "--page-size", "100", "--page", str(page))
        if result.returncode:
            raise RuntimeError("owner inventory observation failed; absence not established")
        rows = list(csv.DictReader(io.StringIO(result.stdout)))
        refs = {r["ref"] for r in rows if r.get("ref")}
        if rows and not refs:
            raise ValueError("unrecognized owner inventory response")
        if any(not r.startswith(owner + "/") for r in refs):
            raise ValueError("owner inventory returned a different owner")
        pages.append({"page": page, "refs": len(refs)})
        if not refs:
            if sentinel not in seen or ref in seen:
                raise RuntimeError("new reference absent/private-owner proof failed or slug already exists")
            return {"kind": kind, "ref": ref, "exists": False, "evidence": "complete_owner_inventory",
                    "pages": pages, "owned_objects": len(seen), "known_private_sentinel_verified": True}
        if refs & seen:
            raise RuntimeError("inventory pagination repeated objects; absence not established")
        seen |= refs
    raise RuntimeError("inventory pagination not exhausted")


@contextmanager
def submission_lock(path: Path):
    path = Path(path)
    try:
        lock = path.open("x", encoding="utf-8")
    except FileExistsError:
        raise RuntimeError("another launcher holds a lock; inspect its process and remote handle before retry") from None
    try:
        lock.write(str(os.getpid())); lock.flush(); os.fsync(lock.fileno())
        yield
    finally:
        lock.close()
        path.unlink()


def launch() -> None:
    with submission_lock(MANIFEST.with_suffix(".lock")):
        _launch_locked()


def _launch_locked() -> None:
    from pilot import kjob as K
    state = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if state["state"] != "prepared":
        raise RuntimeError("job already has a submission state; inspect it instead of resubmitting")
    validate_upload_files(INDIR, KDIR)
    for p, expected in state["input_hashes"].items():
        if hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != expected:
            raise ValueError(f"prepared input changed: {p}")
    quota_result = K.kaggle("quota")
    if quota_result.returncode:
        raise RuntimeError("could not read current provider quota")
    quota = parse_gpu_quota(quota_result.stdout)
    ledger = [json.loads(s) for s in K.LEDGER.read_text(encoding="utf-8").splitlines() if s.strip()]
    used = max(sum(r["wall_h"] for r in ledger), quota["used_h"])
    if min(state["project_cap_h"] - used, quota["remaining_h"]) < state["reserved_card_hours"]:
        raise RuntimeError("insufficient verified GPU allowance")
    missing_dataset = inventory_absence("dataset", state["dataset"])
    missing_kernel = inventory_absence("kernel", state["kernel"])
    validate_upload_files(INDIR, KDIR)
    save_state(state, "dataset_upload_intent", quota_before=quota, ledger_used_h=sum(r["wall_h"] for r in ledger),
               preflight_absence={"dataset": missing_dataset, "kernel": missing_kernel})
    result = K.kaggle("datasets", "create", "-p", str(INDIR), "--dir-mode", "zip")
    if result.returncode:
        raise RuntimeError("dataset create uncertain/failed; inspect manifest and remote state, do not retry blindly")
    started = time.monotonic()
    while True:
        status = K.kaggle("datasets", "status", state["dataset"])
        if status.returncode == 0 and "ready" in (status.stdout + status.stderr).lower():
            break
        if time.monotonic() - started > 300:
            raise RuntimeError("dataset readiness observation expired; inspect existing dataset")
        time.sleep(5)
    save_state(state, "dataset_private_verified", dataset_readback=verify_remote("dataset", state["dataset"]))
    validate_upload_files(INDIR, KDIR)
    save_state(state, "kernel_save_intent")
    result = K.kaggle("kernels", "push", "-p", str(KDIR), "--no-run", "--accelerator", "NvidiaTeslaT4", "--timeout", "1800")
    if result.returncode:
        raise RuntimeError("kernel save uncertain/failed; inspect remote state")
    remote = verify_remote("kernel", state["kernel"])
    if state["dataset"] not in remote.get("dataset_sources", []):
        raise RuntimeError("private kernel input source mismatch")
    save_state(state, "kernel_private_verified", kernel_readback=remote)
    validate_upload_files(INDIR, KDIR)
    save_state(state, "gpu_submit_intent")
    result = K.kaggle("kernels", "push", "-p", str(KDIR), "--accelerator", "NvidiaTeslaT4", "--timeout", "1800")
    if result.returncode:
        raise RuntimeError("GPU submission uncertain/failed; inspect this exact kernel, do not retry blindly")
    save_state(state, "submitted", submitted_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    print(json.dumps({"state": state["state"], "kernel": state["kernel"], "quota_before": quota}))


def terminal_status(raw: str) -> str | None:
    match = re.search(r'has status [\"\x27](?:KernelWorkerStatus\.)?(complete|error)[\"\x27]', raw, re.I)
    return match.group(1).lower() if match else None


def log_gpu_usage(state: dict, run: dict | None, ledger_path: Path) -> float:
    ledger_path = Path(ledger_path)
    previous = [json.loads(s) for s in ledger_path.read_text(encoding="utf-8").splitlines() if s.strip()] if ledger_path.exists() else []
    matches = [r for r in previous if r.get("kernel") == state["kernel"]]
    if matches:
        return matches[0]["wall_h"]
    elapsed = run.get("wall_total_s") if run else None
    if isinstance(elapsed, (float, int)) and math.isfinite(elapsed) and elapsed >= 0:
        card_h = state["allocated_cards"] * elapsed / 3600
        basis = "allocated_cards_times_observed_worker_wall"
    else:
        card_h = state["reserved_card_hours"]
        basis = "conservative_reservation_runtime_manifest_missing"
    row = {"host": "kaggle-T4x2", "job": JOB, "kernel": state["kernel"], "wall_h": card_h,
           "allocated_cards": state["allocated_cards"], "basis": basis,
           "ts": time.strftime("%Y-%m-%d %H:%M", time.gmtime())}
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n"); f.flush(); os.fsync(f.fileno())
    return card_h


def observe(pull: bool) -> None:
    from pilot import kjob as K
    state = json.loads(MANIFEST.read_text(encoding="utf-8"))
    result = K.kaggle("kernels", "status", state["kernel"])
    print(result.stdout.strip()); print(result.stderr.strip())
    if result.returncode:
        raise RuntimeError("kernel observation failed; this does not imply termination")
    if pull:
        terminal = terminal_status(result.stdout + result.stderr)
        if terminal is None:
            raise RuntimeError("kernel is not terminal; do not restart or pull partial observation as a result")
        OUTDIR.mkdir(parents=True, exist_ok=True)
        result = K.kaggle("kernels", "output", state["kernel"], "-p", str(OUTDIR))
        if result.returncode:
            raise RuntimeError("existing kernel output observation failed")
        run_paths = list(OUTDIR.rglob("run.json"))
        if len(run_paths) > 1:
            raise ValueError("ambiguous runtime manifest; do not merge multiple runs")
        run = json.loads(run_paths[0].read_text(encoding="utf-8")) if run_paths else None
        card_h = log_gpu_usage(state, run, K.LEDGER)
        save_state(state, "outputs_observed", terminal_status=terminal, gpu_hours_logged=card_h)
        print("outputs", str(OUTDIR))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "launch", "status", "pull", "sdk-probe"])
    parser.add_argument("--kind", choices=["dataset", "kernel"])
    parser.add_argument("--owner"); parser.add_argument("--slug")
    args = parser.parse_args()
    if args.command == "sdk-probe":
        sdk_probe(args.kind, args.owner, args.slug)
    elif args.command == "prepare": prepare()
    elif args.command == "launch": launch()
    else: observe(args.command == "pull")


if __name__ == "__main__":
    main()
