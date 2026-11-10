"""M0 of plans/2026-11-05-master-plan/MASTER_PLAN.md: the factual starting point. No paid call, no training, nothing old is changed.

python -m bank.idea_a_v2.m0     results/idea_a_v2/m0/{manifest,usage_registry,budget,state}.json
"""
import hashlib
import json
import platform
import shutil
import sys
import time
from importlib import metadata
from pathlib import Path

import polars as pl

from bank import idea_a as I
from bank import idea_a_bank as B
from bank.fetch import BANK
from bank.idea_a_train import RAW_DIR, families
from bank.idea_a_training import discover_exclusions
from pilot import config as C

ROOT = C.ROOT
OUT = ROOT / "results" / "idea_a_v2" / "m0"
PLAN_HASHES = {  # section 20.2 of the plan
    "results/pilot/idea_a_test.json": "0affcf8c24acd2984e12ac55f8d96e432ded614c4c4957fe84618cddf37bb118",
    "results/pilot/idea_a_h1.json": "17fe98905ebb8c78659fa3a1e886f04c387b3c1552e03a5cdc7660f915a4d1f9",
    "results/pilot/idea_a_adjudication.json": "df04796c330700ec6ee802c40fa1667bfad6150e71712086db3a543db1addc4e",
    "data/kaggle/idea_a_lora_in/split_manifest.json": "447f934289ab3387b743f6f73dcf5b425ae48514d32a2817eadb477060ced380",
    "data/kaggle/idea_a_lora_in/idea_a_lora.py": "9d8e1e9c55b2b1be21f06f12a22f2eb7837700f75d1853cce5aa67e2627c32f7",
    "research/idea_a_test_rule.md": "40eff505cd053a48496b5b1b96a39491156ab13b345e3aab61861680885f6e06",
    "results/overnight_20261105/label_corpus/conflict_filtered/rerank_a_training_conflict_filtered_v1.parquet": "7e926c82b37293622196c9d81d6c4a324e7b1e47a00e61cf7014b1e15d8a15ea",
}
TRACKED = [
    "SOLUTION_BRAIN.md", "plans/2026-11-05-master-plan/MASTER_PLAN.md", "research/idea_a_hypotheses_20261105.md", "research/idea_a_test_deviations_20261105.md",
    "results/pilot/idea_a_h1_confirm.json", "data/bank/idea_a/text_a.parquet", "data/bank/idea_a/pool.parquet", "data/bank/idea_a/rerank_a.parquet", "data/bank/idea_a/rerank_l2.parquet",
    "data/bank/idea_a/test_lists.json", "data/bank/idea_a/judge.parquet", "data/bank/idea_a/answers/tune.json", "data/bank/idea_a/answers/check.json",
    "data/kaggle/idea_a_lora_out/out/selected_model.json", "data/kaggle/idea_a_lora_out/out/B/artifact.json", "data/kaggle/idea_a_lora_out/out/B/adapter/adapter_model.safetensors",
    "data/kaggle/idea_a_lora2_out/out/selected_model.json",
]
EXPERIMENTS = [
    ("repair_v1", "complete", "claude", "input repair by page vision, batches in data/bank/idea_a/repair_state.json", "data/bank/idea_a/text_a.parquet"),
    ("ideaembed_refresh", "complete", "codex", "kaggle spr-ideaembed", "data/bank/emb/repair"),
    ("rerank_a_v3", "complete_6000_of_9975", "claude", "batches in data/bank/idea_a/rerank_a_state.json", "data/bank/idea_a/rerank_a.parquet"),
    ("lora_AB", "complete", "codex", "kaggle spr-idea-a-lora v1", "data/kaggle/idea_a_lora_out/out"),
    ("final_eval_eval17", "complete_provisional", "claude", "data/bank/idea_a/judge_state.json", "results/pilot/idea_a_test.json"),
    ("lora_CD", "complete_not_used", "claude", "kaggle spr-idea-a-lora2", "data/kaggle/idea_a_lora2_out/out"),
    ("h1_confirm_eval18", "complete", "claude", "data/bank/idea_a/h1_confirm", "results/pilot/idea_a_h1_confirm.json"),
    ("blind_adjudication", "complete", "claude", "four agents, no API charge recorded here", "results/pilot/idea_a_adjudication.json"),
    ("cpu_h3_histgb", "failed_before_fit", "codex", "native crash", "results/overnight_20261105/cpu"),
]


def sha(p: Path) -> str | None:
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def manifest() -> dict:
    plan = {k: {"now": sha(ROOT / k), "plan": v, "same": sha(ROOT / k) == v} for k, v in PLAN_HASHES.items()}
    sets = {d.name: sha(d / "queries.json") for d in sorted(BANK.iterdir()) if d.is_dir() and (d / "queries.json").is_file()}
    return {"created": time.strftime("%Y-%m-%d %H:%M"), "plan_checksums": plan, "tracked": {k: sha(ROOT / k) for k in TRACKED}, "query_sets": sets}


def api_records() -> dict[str, float]:
    out = {}
    out["usage_log_labeling_translation_probes"] = sum(json.loads(x)["usd"] for x in (I.OUT / "usage.jsonl").read_text(encoding="utf-8").splitlines() if x.strip())

    def raw(path, price, a="in", b="out"):
        t = 0.0
        for x in Path(path).read_text(encoding="utf-8").splitlines():
            if x.strip():
                r = json.loads(x)
                t += r["usd"] if "usd" in r else (r.get(a, 0) * price[0] + r.get(b, 0) * price[1]) / 1e6
        return t
    out["repair_batches"] = raw(I.OUT / "repair_raw.jsonl", (1.0, 5.0))
    out["rerank_a_batches"] = raw(B.RAW, B.BATCH_PRICE)
    out["rerank_l2_batches"] = raw(I.OUT / "rerank_l2_raw.jsonl", B.BATCH_PRICE)
    out["judge_batches"] = raw(I.OUT / "judge_raw.jsonl", (1.0, 5.0))
    out["h1_confirm_judge_batches"] = raw(I.OUT / "h1_confirm" / "judge_raw.jsonl", (1.0, 5.0))
    out["h1_confirm_rerank_first_run_not_priced_in_raw"] = 0.061
    out["demo_trained_rerank"] = 0.139
    return {k: round(v, 3) for k, v in out.items()}


def budget() -> dict:
    ledger = [json.loads(x) for x in (ROOT / "results" / "gpu_ledger.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    gpu = round(sum(r.get("wall_h", 0) for r in ledger), 3)
    api = api_records()
    return {"created": time.strftime("%Y-%m-%d %H:%M"), "gpu": {"ledger_total_h": gpu, "project_limit_h": 25, "left_by_project_limit_h": round(25 - gpu, 3),
                                                                 "note": "25 is this project's own limit, not a provider quota. The provider's real quota was not read."},
            "api": {"recorded_idea_a_stage_usd": api, "recorded_total_usd": round(sum(api.values()), 2),
                    "note": "Token accounting at list batch prices. Not an account balance: the provider balance is not readable from here. Earlier work was logged elsewhere."},
            "new_cycle_limits": "None authorized yet. The plan's tranches are proposals (section 16.2)."}


def registry() -> dict:
    items = pl.read_parquet(BANK / "items.parquet")
    fam = B.text_families(families(items, sorted(RAW_DIR.glob("*.parquet"))))
    held, _ = discover_exclusions(BANK)
    ta = pl.read_parquet(I.TEXT_A).select("id", "status")
    status = dict(ta.iter_rows())
    split = json.loads((ROOT / "data" / "kaggle" / "idea_a_lora_in" / "split_manifest.json").read_text(encoding="utf-8"))
    labeled = set(pl.read_parquet(B.RES)["qid"].unique().to_list())
    pairs: set[str] = set()
    for name in ("tune", "check", "reserve", "h1"):
        for p in json.loads((I.OUT / f"{name}_pairs.json").read_text(encoding="utf-8")):
            pairs |= {p["qid"], p["cid"]}
    demo = set(json.loads((I.OUT / "demo_trained" / "queries.json").read_text(encoding="utf-8")))
    seen_as_query = set(held) | labeled | demo | set(split["validation"]) | {e["qid"] for e in split["train"]} | set(json.loads((BANK / "eval17_a_test" / "queries.json").read_text(encoding="utf-8")))
    query_fam = {fam.get(i, i) for i in seen_as_query}
    endpoint_fam = query_fam | {fam.get(i, i) for i in pairs} | set(split["validation_families"]) | set(split["held_families"])
    for e in split["train"]:
        endpoint_fam |= {fam.get(e[k], e[k]) for k in ("pos", "neg_a", "neg_b")}
    pool_q = set(B.pool_dict())
    sem = dict(items.select("id", "majorUnit").iter_rows())
    usable = [q for q in pool_q if status.get(q) != "missing"]
    fresh_query = [q for q in usable if fam.get(q, q) not in query_fam]
    fresh_strict = [q for q in fresh_query if fam.get(q, q) not in endpoint_fam]
    count = lambda qs: {"queries": len(qs), "families": len({fam.get(q, q) for q in qs}), "by_semester": {s: sum(sem[q] == s for q in qs) for s in I.SEMESTERS}}
    need = {"retrieval_diagnostic": 60, "model_dev": 120, "calibration": 120, "final": 300}
    return {"created": time.strftime("%Y-%m-%d %H:%M"), "experiments": [dict(zip(("id", "status", "owner", "submission", "artifact"), e)) for e in EXPERIMENTS],
            "bank": {"items": items.height, "pool_queries": len(pool_q), "families_total": len(set(fam.values())), "status": {k: sum(v == k for v in status.values()) for k in set(status.values())}},
            "used": {"reserved_query_ids": len(held), "labeled_queries": len(labeled), "train_queries": len({e["qid"] for e in split["train"]}), "validation_queries": len(split["validation"]), "demo_queries": len(demo), "pair_endpoints": len(pairs)},
            "fresh": {"query_family_never_a_query": count(fresh_query), "family_never_any_endpoint": count(fresh_strict)},
            "plan_needs_queries_upper": {**need, "total": sum(need.values())}}


def machine() -> dict:
    import subprocess
    mem = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory | ConvertTo-Json); (Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join '; '"], capture_output=True, text=True)
    disk = shutil.disk_usage(ROOT)
    libs = {}
    for n in ("polars", "numpy", "torch", "transformers", "sentence-transformers", "peft"):
        try:
            libs[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            libs[n] = None
    return {"os": platform.platform(), "python": sys.version.split()[0], "cpu": platform.processor(), "memory_and_gpu": mem.stdout.strip(), "disk_free_gb": round(disk.free / 1e9, 1), "libs": libs, "git_repository": (ROOT / ".git").exists()}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    m, r, b, h = manifest(), registry(), budget(), machine()
    for name, value in (("manifest", m), ("usage_registry", r), ("budget", b), ("machine", h)):
        (OUT / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    state = {"current_plan": "plans/2026-11-05-master-plan/MASTER_PLAN.md", "stage": "M0 done, waiting for the decisions in M1", "owner": "claude", "updated": time.strftime("%Y-%m-%d %H:%M"),
             "paid_jobs_open": "none at the check", "do_not_repeat": ["root_launch_once.py", "idea_a_train push of the approved package", "eval17 as a fresh test", "eval18 as a fresh test"]}
    (OUT / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"plan_checksums_same": {k: v["same"] for k, v in m["plan_checksums"].items()}, "fresh": r["fresh"], "needs": r["plan_needs_queries_upper"], "bank": r["bank"], "gpu": b["gpu"], "api_total": b["api"]["recorded_total_usd"], "api": b["api"]["recorded_idea_a_stage_usd"], "machine": h}, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
