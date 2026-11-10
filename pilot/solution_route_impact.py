"""Read-only local impact audit of bank L2 solution-page route reconstruction.

python -m pilot.solution_route_impact
Never imports bank.train_l2, submits requests, downloads assets, or changes old data.
"""
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "data/bank"
L2 = BANK / "l2"
OUT = ROOT / "results/pilot/solution_route_impact"
ROLES = ("qid", "pos", "neg_a", "neg_b")
SOURCE_SNAPSHOT = ROOT / "results/pilot/source_snapshots/bank_train_l2_before_solution_route_fix_20261104.py"
SOURCE_SNAPSHOT_SHA256 = "a7807efb759dea170a4d6f842a2a4f451e21274a6e8527e1ee31de8da4065872"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
    return h.hexdigest()


def literal_assignment(source, name):
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"source assignment absent: {name}")


def role_order(example):
    return sorted(("pos", "neg_a", "neg_b"), key=lambda role:
                  hashlib.sha256(f"l2-shown|{example['qid']}|{role}".encode()).hexdigest())


def parse_verification(reply):
    if reply.get("stop") == "max_tokens":
        return None
    rows = []
    for line in reply["text"].replace("<TAB>", "\t").splitlines():
        match = re.match(r"\s*\d+\s+([0-3])\s+([01])\s*$", line)
        if match:
            rows.append((int(match[1]), int(match[2])))
    return rows if len(rows) == 3 else None


def reconstruct_kept(example, reply):
    rows = parse_verification(reply)
    if rows is None:
        return None
    by_role = {role: rows[k] for k, role in enumerate(role_order(example))}
    pos_grade, pos_flag = by_role["pos"]
    negatives = sorted((r for r in ("neg_a", "neg_b") if by_role[r][1] or by_role[r][0] <= 1), key=lambda r: -by_role[r][1])
    if pos_grade < 2 or pos_flag or not negatives:
        return None
    first, last = negatives[0], negatives[-1]
    return {"qid": example["qid"], "pos": example["pos"], "neg_a": example[first], "neg_b": example[last],
            "tmpl_a": int(by_role[first][1]), "n_neg": len(negatives),
            "origin": {"neg_a": first, "neg_a_was_flagged": bool(example["tmpl_a"] and first == "neg_a")},
            "v": {r: list(by_role[r]) for r in by_role}}


def endpoint_state(item_id, items):
    item = items[item_id]
    result = {"id": item_id, "workbookId": item["workbookId"], "problem_page": item["page"],
              "solPage": item["solPage"], "number": item["number"], "has_solution": item["has_solution"]}
    if not item["has_solution"]:
        return {**result, "status": "no_solution_metadata", "old_cache_path": None}
    if item["solPage"] is None:
        return {**result, "status": "solution_page_index_missing", "old_cache_path": None}
    path = BANK / "pages" / f"{item['workbookId']}_{item['solPage']:04d}.webp"
    result["old_cache_path"] = str(path.relative_to(ROOT)).replace("\\", "/")
    if not path.exists():
        return {**result, "status": "old_problem_cache_missing"}
    if not path.is_file():
        return {**result, "status": "cache_is_not_file_request_would_raise"}
    return {**result, "status": "would_attach_problem_route_cache_as_solution",
            "cache_bytes": path.stat().st_size, "empty_cache": path.stat().st_size == 0}


def cohort_summary(examples, endpoints):
    occurrences = [(role, e[role]) for e in examples for role in ROLES]
    attached = [(role, item) for role, item in occurrences if endpoints[item]["status"] == "would_attach_problem_route_cache_as_solution"]
    status_counts = Counter(endpoints[item]["status"] for _, item in occurrences)
    per_example = [sum(endpoints[e[r]]["status"] == "would_attach_problem_route_cache_as_solution" for r in ROLES) for e in examples]
    return {"examples": len(examples), "endpoint_role_occurrences": len(occurrences),
            "unique_endpoint_ids": len({i for _, i in occurrences}), "unique_endpoint_role_pairs": len(set(occurrences)),
            "status_occurrences": dict(status_counts), "would_attach_occurrences": len(attached),
            "unique_would_attach_endpoint_ids": len({i for _, i in attached}),
            "unique_would_attach_endpoint_role_pairs": len(set(attached)),
            "unique_would_attach_cache_paths": len({endpoints[i]["old_cache_path"] for _, i in attached}),
            "examples_with_at_least_one_wrong_route_attachment": sum(n > 0 for n in per_example),
            "examples_with_all_four_attachments": sum(n == 4 for n in per_example),
            "examples_with_no_attachment": sum(n == 0 for n in per_example),
            "attachment_count_histogram": dict(sorted(Counter(per_example).items())),
            "roles": {role: {"occurrences": sum(r == role for r, _ in occurrences),
                "unique_endpoint_ids": len({i for r, i in occurrences if r == role}),
                "status_occurrences": dict(Counter(endpoints[i]["status"] for r, i in occurrences if r == role))} for role in ROLES}}


def main():
    os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")
    import polars as pl
    from pilot import prereg

    source_path = SOURCE_SNAPSHOT
    if not source_path.is_file() or sha(source_path) != SOURCE_SNAPSHOT_SHA256:
        raise ValueError("discovery-time pre-fix source snapshot absent or changed")
    source = source_path.read_text(encoding="utf-8")
    functions = {n.name: n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}
    snippets = {name: ast.get_source_segment(source, functions[name]) for name in ("page_block", "verify_request", "stage_verify", "build_job")}
    if ('"pages"' not in snippets["page_block"] or 'it["solPage"]' not in snippets["verify_request"] or
            "page_block" not in snippets["verify_request"] or "해설 page" not in snippets["verify_request"]):
        raise ValueError("archived source no longer matches the audited route")
    fetch_source = (ROOT / "bank/fetch.py").read_text(encoding="utf-8")
    problem_url = literal_assignment(fetch_source, "URL")
    if "/problems/" not in problem_url:
        raise ValueError("fetch route changed")
    config_source = (ROOT / "pilot/config.py").read_text(encoding="utf-8")
    solution_url_template = literal_assignment(config_source, "BASE_URL")
    examples = read_json(L2 / "examples.json")
    raw = read_json(L2 / "verify_raw.json")
    verified = read_json(L2 / "verified.json")
    limit = literal_assignment(source, "N_VERIFY")
    original = examples["train"][:limit]
    by_query = {e["qid"]: e for e in original}
    if len(by_query) != len(original):
        raise ValueError("duplicate original query ID")
    if set(raw) != set(by_query):
        raise ValueError("saved verification replies are not one-to-one with planned requests")
    replay_kept = [kept for e in original if (kept := reconstruct_kept(e, raw[e["qid"]])) is not None]
    if replay_kept != verified["train"]:
        raise ValueError("source-rule reassembly disagrees with saved verified.json")
    items = {r["id"]: r for r in pl.read_parquet(BANK / "items.parquet").to_dicts()}
    wanted = {e[r] for e in original + verified["train"] for r in ROLES}
    if wanted - set(items):
        raise ValueError("saved example endpoint lacks current metadata")
    endpoints = {i: endpoint_state(i, items) for i in sorted(wanted)}
    valid_queries = {q for q, r in raw.items() if parse_verification(r) is not None}
    kept_queries = {e["qid"] for e in verified["train"]}
    cohorts = {"all_original_verification_requests": cohort_summary(original, endpoints),
               "parseable_reply_original_requests": cohort_summary([e for e in original if e["qid"] in valid_queries], endpoints),
               "kept_examples_original_request_roles": cohort_summary([e for e in original if e["qid"] in kept_queries], endpoints),
               "assembled_training_slots_not_new_verification_requests": cohort_summary(verified["train"], endpoints)}
    usage_path = L2 / "usage.jsonl"
    usage = [json.loads(line) for line in usage_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ver_usage = [r for r in usage if r.get("kind") == "ver"]
    if len(ver_usage) != len(raw) or {r["id"] for r in ver_usage} != set(raw):
        raise ValueError("verification usage IDs do not match cached replies")
    journals = []
    for relative in ("data/bank/l2/batch_requests.jsonl", "data/bank/eval/batch_requests.jsonl", "data/bank/eval5/batch_requests.jsonl"):
        path = ROOT / relative
        record = {"path": relative, "exists": path.exists(), "matching_verify_events": 0, "matching_event_keys": []}
        if path.exists():
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            matched = [r for r in rows if r.get("batch") in {u["batch"] for u in ver_usage} or str(r.get("stage", "")).startswith("verify-")]
            record.update(matching_verify_events=len(matched), matching_event_keys=sorted({k for r in matched for k in r}))
        journals.append(record)
    metadata_states = [endpoint_state(i, items) for i, item in items.items() if item["has_solution"]]
    instruction = literal_assignment(source, "INSTRUCTION")
    job_path = ROOT / "data/kaggle/l2train_in/job.json"
    job = read_json(job_path)
    ocr_path = BANK / "ocr_prob.parquet"
    ocr = dict(pl.read_parquet(ocr_path).select("id", "text").iter_rows())
    expected_train = [{"anchor": instruction + (ocr.get(e["qid"]) or ""), "positive": ocr.get(e["pos"]) or "",
                      "neg_a": ocr.get(e["neg_a"]) or "", "neg_b": ocr.get(e["neg_b"]) or "", "flag": e["tmpl_a"]} for e in verified["train"]]
    if expected_train != job["train"]:
        raise ValueError("saved local training job does not match verified examples and current OCR")
    gpu_run_path = ROOT / "data/kaggle/l2train_out/out/run.json"
    gpu_run = read_json(gpu_run_path)
    variants = {}
    variant_paths = []
    for name in ("A", "B"):
        local = L2 / "out" / name / "result.json"
        pulled = gpu_run_path.parent / name / "result.json"
        result = read_json(local)
        variant_paths.extend([local, pulled])
        variants[name] = {"local_result_sha256": sha(local), "pulled_result_sha256": sha(pulled),
                          "copies_identical": sha(local) == sha(pulled),
                          **{key: result.get(key) for key in ("status", "steps_done", "steps_planned", "stopped", "train_s")}}
    prereg_ok, prereg_problems = prereg.verify()
    frozen_paths = [ROOT / "results/pilot/prereg.json", ROOT / "results/pilot/prereg_v1_superseded.json",
                    ROOT / "results/pilot/precision_fix_frozen.txt", ROOT / "results/pilot/dna_frozen.txt"]
    freeze_scope = {str(p.relative_to(ROOT)).replace("\\", "/"): {
        "exists": p.exists(), "mentions_bank_train_l2_py": "bank/train_l2.py" in p.read_text(encoding="utf-8") if p.exists() else None} for p in frozen_paths}
    selection_path = ROOT / "results/pilot/solution_source_audit_selection.json"
    receipt_path = ROOT / "results/pilot/solution_source_probe.json"
    selection, receipts = read_json(selection_path), read_json(receipt_path)
    if {r["id"] for r in receipts} != {r["id"] for r in selection["samples"]} or len(receipts) != len(selection["samples"]):
        raise ValueError("download receipts do not match the independently selected source probes")
    receipt_checks, receipt_image_paths = [], []
    attached_paths = {v["old_cache_path"] for v in endpoints.values() if v["status"] == "would_attach_problem_route_cache_as_solution"}
    for receipt in receipts:
        item = items[receipt["id"]]
        old = BANK / "pages" / f"{item['workbookId']}_{item['solPage']:04d}.webp"
        correct = ROOT / receipt["path"]
        receipt_image_paths.extend([old, correct])
        old_sha, correct_sha = sha(old), sha(correct)
        receipt_checks.append({"id": receipt["id"], "old_cache_path": str(old.relative_to(ROOT)).replace("\\", "/"),
            "old_cache_sha256": old_sha, "downloaded_solution_route_path": receipt["path"],
            "downloaded_solution_route_sha256": correct_sha, "receipt_hashes_match": old_sha == receipt["old_problem_cache_sha256"] and correct_sha == receipt["sha256"],
            "bytes_differ": old_sha != correct_sha,
            "old_page_used_in_reconstructed_L2_cohort": str(old.relative_to(ROOT)).replace("\\", "/") in attached_paths,
            "target_number_link_or_worked_reasoning_verified_by_this_audit": False})
    if not all(r["receipt_hashes_match"] and r["bytes_differ"] for r in receipt_checks):
        raise ValueError("source-probe byte hashes disagree with the six saved receipts or routes have identical bytes")
    old_pages = {p: {"bytes": (ROOT / p).stat().st_size, "sha256": sha(ROOT / p)} for p in sorted(attached_paths)}
    sample_paths = {r["old_cache_path"] for r in receipt_checks}
    reconstructed = [{"qid": e["qid"], "original_roles": {r: e[r] for r in ROLES}, "shown_candidate_role_order": role_order(e),
        "would_attach_problem_cache_for_roles": {r: endpoints[e[r]]["old_cache_path"] for r in ROLES if endpoints[e[r]]["status"] == "would_attach_problem_route_cache_as_solution"},
        "has_saved_reply": e["qid"] in raw, "reply_parseable": e["qid"] in valid_queries,
        "retained_in_verified_training": e["qid"] in kept_queries} for e in original]
    l2_result_path = ROOT / "results/pilot/l2_result.json"
    l2_result = read_json(l2_result_path)
    audit_path = L2 / "audit.json"
    report = {"status": "read_only_source_route_impact_reconstruction_not_historical_payload_proof",
        "new_network_calls": 0, "new_judges_or_models": 0, "old_files_modified": False,
        "experiment_scope": "later bank L2 training/verification experiment; distinct from original pilot L_txt 15-class NO_GO",
        "source_route_evidence": {"original_consumer_path": "bank/train_l2.py",
            "consumed_source_snapshot": str(source_path.relative_to(ROOT)).replace("\\", "/"),
            "consumed_source_snapshot_sha256": SOURCE_SNAPSHOT_SHA256,
            "snapshot_purpose": "captured at discovery before route repair; not proven to be the source used for historical submissions",
            "source_snapshot_expected_hash_matches": True, "page_block_line": functions["page_block"].lineno,
            "verify_request_line": functions["verify_request"].lineno,
            "page_block_reads": "data/bank/pages/{workbookId}_{solPage:04d}.webp",
            "page_cache_fetch_URL": problem_url,
            "correct_solution_URL_pattern": solution_url_template,
            "correct_solution_kind": "solution -> /solutions/", "attachment_label": "해설 page for QUERY/CANDIDATE",
            "reconstruction_uses_discovery_source_snapshot_and_current_metadata_cache": True,
            "historical_source_byte_snapshot_for_verify_time_found": False},
        "metadata_bank": {"items": len(items), "has_solution_metadata": len(metadata_states),
            "same_named_problem_cache_exists": sum(v["status"] == "would_attach_problem_route_cache_as_solution" for v in metadata_states),
            "status_counts": dict(Counter(v["status"] for v in metadata_states)),
            "same_named_cache_is_not_verified_solution_count": True},
        "cohorts": cohorts,
        "verification_linkage": {"planned_original_requests": len(original), "saved_reply_count": len(raw),
            "parseable_reply_count": len(valid_queries), "invalid_reply_count": len(raw)-len(valid_queries),
            "saved_reply_stop_counts": dict(Counter(r["stop"] for r in raw.values())),
            "usage_verify_records": len(ver_usage), "unique_usage_ids": len({r["id"] for r in ver_usage}),
            "usage_ids_match_saved_reply_and_example_ids": True,
            "batch_request_counts": dict(Counter(r["batch"] for r in ver_usage)),
            "usage_model_counts": dict(Counter(r["model"] for r in ver_usage)),
            "recorded_verify_USD": round(sum(r.get("usd", 0) for r in ver_usage), 6),
            "saved_verified_stats": verified["stats"], "source_rule_reassembly_equals_saved_verified": True,
            "submission_journal_checks": journals,
            "image_byte_payload_or_image_hash_snapshot_located": False,
            "evidence_limit": "usage/logs/replies establish saved request/result linkage; they do not preserve submitted image bytes or prove the discovery-time source snapshot/current cache matched at historical submission time"},
        "training_propagation": {"saved_local_job_mode": job["mode"], "saved_local_job_training_rows": len(job["train"]),
            "saved_local_job_validation_queries": len(job["val"]), "training_fields": list(job["train"][0]),
            "training_job_text_and_flags_exactly_match_verified_plus_OCR": True,
            "training_job_has_solution_image_inputs": False,
            "verified_examples_with_duplicate_negative_slots": sum(e["neg_a"] == e["neg_b"] for e in verified["train"]),
            "crop_only_blind_audit": read_json(audit_path),
            "cached_GPU_run_summary": {k: gpu_run.get(k) for k in ("tag", "gpu", "n_gpu", "wall_total_s")},
            "cached_variant_results": variants, "saved_bank_L2_outcome": l2_result.get("outcome"),
            "saved_variant_chosen": l2_result.get("variant_chosen"),
            "causal_attribution_of_model_failure_to_route_bug": "not established"},
        "frozen_hash_scope": {"canonical_pilot_prereg_path": str(prereg.PREREG.relative_to(ROOT)).replace("\\", "/"),
            "prereg_verify_ok": prereg_ok, "prereg_verify_problems": prereg_problems,
            "HASHED_files": {key: str(path.relative_to(ROOT)).replace("\\", "/") for key, path in prereg.HASHED.items()},
            "bank_train_l2_in_HASHED": any(path.resolve() == (ROOT / "bank/train_l2.py").resolve() for path in prereg.HASHED.values()),
            "named_frozen_artifact_checks": freeze_scope,
            "search_scope_limit": "canonical prereg HASHED/current named prereg/frozen artifacts and data/bank/l2 inventory; no claim that every external historical source snapshot is absent"},
        "six_correct_route_receipt_checks": receipt_checks,
        "six_sample_page_intersection": {"page_paths_used": len(sample_paths & attached_paths),
            "original_request_role_occurrences_on_sampled_pages": sum(endpoints[e[r]].get("old_cache_path") in sample_paths for e in original for r in ROLES)},
        "endpoint_route_states": endpoints, "reconstructed_original_requests": reconstructed,
        "reconstructed_attached_cache_file_hashes": old_pages,
        "limits": ["Discovery-time pre-fix source snapshot + saved examples + current metadata/cache reconstruct potential attachments, not exact historical HTTP request payloads.",
            "The source snapshot was captured at discovery before repair; it is not historical submission-code provenance. No saved image payload/hash or submission-time source snapshot was located in the bounded audited artifacts.",
            "A downloaded /solutions/ URL or differing bytes does not verify target-number linkage or worked-solution reasoning; visual audit is owned by root.",
            "Only the six source-route samples have downloaded comparison bytes here; their mismatch is not an empirical mismatch rate for every endpoint.",
            "Original L_txt 15-class NO_GO and this later bank L2 experiment are different; this bug does not retrospectively explain the former.",
            "The later text-only training selected data through verification and a crop-only audit; causation of retrieval/model failure is not established."],
        "source_sha256": {}}
    paths = [Path(__file__), source_path, ROOT / "bank/fetch.py", ROOT / "pilot/config.py", ROOT / "pilot/prereg.py", ROOT / "bank/eval.py",
        L2 / "examples.json", L2 / "verify_raw.json", L2 / "verified.json", usage_path, audit_path,
        L2 / "verify.log", L2 / "verify2.log", L2 / "chain.log", L2 / "audit.log", L2 / "audit2.log",
        BANK / "items.parquet", ocr_path, job_path, gpu_run_path, l2_result_path, selection_path, receipt_path,
        *variant_paths, *[p for p in frozen_paths if p.exists()], *[p for p in prereg.HASHED.values() if p.exists()], *receipt_image_paths]
    report["source_sha256"] = {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in paths}
    OUT.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    original_summary = cohorts["all_original_verification_requests"]
    kept_summary = cohorts["kept_examples_original_request_roles"]
    md = ["# Bank L2: impact of solution-page route mismatch", "",
        "Read-only audit. Ни старый source, ни labels/rankings/results не изменены; новых network/LLM/GPU вызовов нет.", "",
        "## Подтверждённый маршрут и граница доказательства", "",
        "В сохранённом pre-fix bank/train_l2.py page_block читает data/bank/pages/{workbookId}_{solPage:04d}.webp; verify_request подписывает эти изображения как 해설. bank/fetch.py заполняет тот же cache через /problems/. Правильный solution-kind в pilot/config.py формирует /solutions/. Это конкретное несоответствие route/label.", "",
        f"Источник реконструкции: {source_path.relative_to(ROOT).as_posix()}, SHA256 `{SOURCE_SNAPSHOT_SHA256}`. Snapshot сделан при обнаружении bug перед исправлением, а не при исторической отправке requests; исправляемый current consumer здесь не читается.", "",
        "Числа ниже реконструируют запросы по сохранённым examples, discovery-time source snapshot и текущим metadata/cache. Usage и replies подтверждают связь request IDs, но сохранённых image payloads/их hashes и версии train_l2.py на момент отправки не найдено в указанном scope. Поэтому это не побайтовое доказательство содержимого всех исторических submissions.", "",
        "## Численный scope", "",
        f"В bank metadata {len(metadata_states)} has_solution; одноимённый problem-cache существует у {report['metadata_bank']['same_named_problem_cache_exists']}. Это НЕ число проверенных решений.", "",
        "| Cohort | Examples | Endpoint-role slots | Unique endpoints | Would attach wrong route | Examples with ≥1 attachment | Unique cached pages |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, cohort in cohorts.items():
        md.append(f"| {name} | {cohort['examples']} | {cohort['endpoint_role_occurrences']} | {cohort['unique_endpoint_ids']} | {cohort['would_attach_occurrences']} | {cohort['examples_with_at_least_one_wrong_route_attachment']} | {cohort['unique_would_attach_cache_paths']} |")
    md += ["", "Assembled training slots — производный dataset, не новый verify_request: часть negative slots дублируется после проверки. Для риска отправленных исходных примеров используйте kept_examples_original_request_roles.", "",
        "| Original request role | Would attach problem cache | Metadata absent | Metadata page index missing | Cache missing |", "|---|---:|---:|---:|---:|"]
    for role, counts in original_summary["roles"].items():
        c = counts["status_occurrences"]
        md.append(f"| {role} | {c.get('would_attach_problem_route_cache_as_solution',0)} | {c.get('no_solution_metadata',0)} | {c.get('solution_page_index_missing',0)} | {c.get('old_problem_cache_missing',0)} |")
    md += ["", "## Сохранённая цепочка эксперимента", "",
        f"{len(raw)} saved replies и {len(ver_usage)} usage records kind=ver совпадают с исходными request IDs; {len(valid_queries)} replies parseable, {len(raw)-len(valid_queries)} invalid. Зафиксированы {len(report['verification_linkage']['batch_request_counts'])} batch IDs и {report['verification_linkage']['recorded_verify_USD']} USD в локальном ledger. Это receipts/results linkage, не снимок image bytes.", "",
        f"Source-rule reassembly из discovery snapshot точно воспроизводит {len(verified['train'])} saved verified examples. В исходных запросах для kept examples {kept_summary['would_attach_occurrences']} endpoint-role occurrences получили бы problem-route cache; {kept_summary['examples_with_at_least_one_wrong_route_attachment']} kept examples имеют хотя бы одно такое вложение по реконструкции.", "",
        f"Saved local l2train job содержит {len(job['train'])} text-only training rows и {len(job['val'])} validation queries. Все training texts/flags точно совпали с verified.json + OCR по build_job; {report['training_propagation']['verified_examples_with_duplicate_negative_slots']} examples дублируют один negative в двух slots. Изображения solution pages не являются input embedding-тренировки: риск распространяется через проверку/отбор labels.", "",
        "Сохранённый blind Sonnet purity audit использовал problem crops, а не этот page_block: positive purity=.82 (100), negative purity≈.7347 (98), gate pass. Наличие этого audit не доказывает правильность всех solution attachments; route mismatch также не доказывает ошибочность всех accepted labels.", "",
        f"Есть cached GPU run tag={gpu_run.get('tag')}, {gpu_run.get('n_gpu')} GPU, wall={gpu_run.get('wall_total_s')}s; локальные A/B result.json совпадают с pulled copies. Saved bank L2 outcome: {l2_result.get('outcome')}. Причинность между bug и этим outcome не установлена.", "",
        "## Frozen provenance и шесть source probes", "",
        f"Canonical pilot prereg.verify()={prereg_ok}; HASHED содержит {len(prereg.HASHED)} файлов и не включает bank/train_l2.py. Prereg hash validity защищает перечисленные pilot artifacts, но не историю L2 source. Проверены также prereg_v1_superseded.json, precision_fix_frozen.txt и dna_frozen.txt; это bounded scope, не поиск всей внешней истории.", "",
        f"У всех {len(receipt_checks)} отдельно скачанных /solutions/ файлов hashes совпали с receipt и bytes отличаются от old problem-cache. {report['six_sample_page_intersection']['page_paths_used']} sampled page paths пересекаются с reconstructed L2 attachments ({report['six_sample_page_intersection']['original_request_role_occurrences_on_sampled_pages']} role occurrences). Даже правильный URL не удостоверяет номер задачи или наличие worked trace; image/link audit ведёт root, здесь изображения не классифицировались.", "",
        "Original pilot L_txt 15-class NO_GO и later bank L2 — разные эксперименты. Этот аудит не переносит route finding на причины исходного L_txt результата.", "",
        "## Воспроизведение и scope", "", "`python -m pilot.solution_route_impact`", "",
        "JSON содержит endpoint states, linkage всех 5000 reconstructed requests, per-cohort/role counts, SHA256 всех использованных old cache pages и input artifacts. bank.train_l2 не импортировался из-за module-level изменений ev.USAGE/ev.CAP_USD; прочитан только архивный source. Нет новых запросов, VLM/judges, downloads или eval12/fresh data. Аудитор не изменяет старые файлы.", ""]
    OUT.with_suffix(".md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps({"result": str(OUT), "original_requests": len(original),
        "reconstructed_attachment_occurrences": original_summary["would_attach_occurrences"],
        "affected_original_requests": original_summary["examples_with_at_least_one_wrong_route_attachment"],
        "affected_kept_examples": kept_summary["examples_with_at_least_one_wrong_route_attachment"],
        "source_snapshot_sha256": SOURCE_SNAPSHOT_SHA256, "source_sha256_count": len(report["source_sha256"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
