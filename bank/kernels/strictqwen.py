"""Frozen, label-free Qwen3-Reranker-4B probe; heavy imports occur only in run_job."""

from collections import deque
import gc
import glob
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import threading
import time


MODEL_ID = "Qwen/Qwen3-Reranker-4B"
TRANSFORMERS_VERSION = "4.56.2"
PROMPT_VERSION = "strictqwen-v1-2026-11-04"
MODES = ("statement_profile", "profile_only")
HEADS = ("strict", "method", "clone")
HEAD_INSTRUCTIONS = {
    "strict": "Determine whether the Document is a useful nontrivial mathematical strategy analogue of the Query. Answer yes only when BOTH the mathematical intention or requested goal and the decisive solution technique match, AND the Document is NOT a copy or trivial variant of the same full statement and goal template with changed numbers, variable names, entity names, or incidental wording. A shared topic, vocabulary, formula, or routine step alone is insufficient. Use only the supplied statements and solution profiles; do not assume missing facts.",
    "method": "Determine whether the Document and Query match in BOTH their mathematical intention or requested goal and their decisive solution technique. Clones of the same full statement and goal template are allowed for this head. A shared topic, vocabulary, formula, or routine step alone is insufficient. Use only the supplied statements and solution profiles; do not assume missing facts.",
    "clone": "Determine whether the Document is a copy or trivial template variant of the Query: the same full statement, conditions, and requested goal structure after only changing numbers, variable names, entity names, symbols, or incidental wording. Merely sharing a mathematical intention or decisive technique does not make two problems clones. Answer yes only for this full statement and goal template relation. Use only the supplied statements and solution profiles; do not assume missing facts.",
}
PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the '
          'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
TRUNCATION_MARKER = "\n[TRUNCATED]\n"
INSTRUCTION_SHA256 = hashlib.sha256(json.dumps(HEAD_INSTRUCTIONS, sort_keys=True).encode()).hexdigest()


def validate_job(job):
    allowed = {"pairs", "model_id", "model_revision", "max_length", "batch_size", "budget_s", "modes", "heads", "output"}
    if not isinstance(job, dict) or set(job) - allowed:
        raise ValueError("unexpected job fields; label/selection features are not accepted")
    if job.get("model_id", MODEL_ID) != MODEL_ID:
        raise ValueError("this frozen probe requires Qwen3-Reranker-4B")
    if not isinstance(job.get("model_revision"), str) or not re.fullmatch(r"[a-fA-F0-9]{40}", job["model_revision"]):
        raise ValueError("model_revision must be an exact HF commit SHA")
    for key, default, lower, upper in (("max_length", 1536, 384, 2048), ("batch_size", 2, 1, 2)):
        value = job.get(key, default)
        if type(value) is not int or not lower <= value <= upper:
            raise ValueError(f"unsafe {key}")
    budget = job.get("budget_s", 1500)
    if isinstance(budget, bool) or not isinstance(budget, (int, float)) or not math.isfinite(budget) or not 1 <= budget <= 1800:
        raise ValueError("unsafe budget_s")
    if job.get("modes", list(MODES)) != list(MODES) or job.get("heads", list(HEADS)) != list(HEADS):
        raise ValueError("all frozen modes and heads are required in their specified order")
    pairs = job.get("pairs")
    if not isinstance(pairs, list) or not 1 <= len(pairs) <= 1024:
        raise ValueError("input must contain 1..1024 pairs; no silent sampling")
    seen = set()
    for pair in pairs:
        if not isinstance(pair, dict) or set(pair) != {"pair_id", "qid", "cid", "query", "candidate"}:
            raise ValueError("unexpected pair fields")
        if any(not isinstance(pair[key], str) or not pair[key] for key in ("pair_id", "qid", "cid")):
            raise ValueError("pair identifiers must be nonempty strings")
        if pair["pair_id"] in seen:
            raise ValueError("duplicate pair_id")
        seen.add(pair["pair_id"])
        for side in ("query", "candidate"):
            fields = pair[side]
            if not isinstance(fields, dict) or set(fields) != {"statement", "profile"}:
                raise ValueError("only statement/profile features are accepted")
            if any(not isinstance(value, str) or len(value) > 100000 for value in fields.values()):
                raise ValueError("feature must be a bounded string")
    return job


def label_token_ids(tokenizer):
    ids = {label: tokenizer.convert_tokens_to_ids(label) for label in ("yes", "no")}
    if (ids["yes"] == ids["no"] or any(type(value) is not int or value < 0 or value == getattr(tokenizer, "unk_token_id", None)
                                       for value in ids.values())
            or any(tokenizer.encode(label, add_special_tokens=False) != [value] for label, value in ids.items())):
        raise ValueError("official yes/no labels must be distinct single tokens")
    return ids


def _side_text(fields, side, mode):
    profile = "[Solution profile]\n" + fields[f"{side}.profile"]
    return "[Statement]\n" + fields[f"{side}.statement"] + "\n" + profile if mode == "statement_profile" else profile


def _body(head, fields, mode):
    return (f"<Instruct>: {HEAD_INSTRUCTIONS[head]}\n<Query>: {_side_text(fields, 'query', mode)}"
            f"\n<Document>: {_side_text(fields, 'candidate', mode)}")


def _allocate(lengths, budget, minima):
    allocation = [min(length, minimum) for length, minimum in zip(lengths, minima)]
    if sum(allocation) > budget:
        raise ValueError("token budget cannot preserve minimum content on both sides")
    remaining = budget - sum(allocation)
    while remaining:
        active = [index for index, length in enumerate(lengths) if allocation[index] < length]
        if not active:
            break
        share = max(1, remaining // len(active))
        for index in active:
            extra = min(share, lengths[index] - allocation[index], remaining)
            allocation[index] += extra
            remaining -= extra
    return allocation


def _trim(tokenizer, text, ids, budget, marker_ids):
    if len(ids) <= budget:
        return text, len(ids)
    available = budget - len(marker_ids)
    if available < 2:
        raise ValueError("token budget cannot preserve head and tail")
    left, right = (available + 1) // 2, available // 2
    kwargs = {"skip_special_tokens": False, "clean_up_tokenization_spaces": False}
    start = tokenizer.decode(ids[:left], **kwargs).rstrip("\ufffd")
    end = tokenizer.decode(ids[-right:], **kwargs).lstrip("\ufffd")
    return start + TRUNCATION_MARKER + end, left + right


def pack_pair(tokenizer, pair, mode, max_length=1536):
    """Preserve wrappers plus both sides; all heads receive identical retained fields."""
    if mode not in MODES:
        raise ValueError("unknown feature mode")
    names = [f"{side}.{field}" for side in ("query", "candidate")
             for field in (("statement", "profile") if mode == "statement_profile" else ("profile",))]
    missing = [name for name in names if not pair[name.split(".")[0]][name.split(".")[1]].strip()]
    originals = {name: pair[name.split(".")[0]][name.split(".")[1]] if name not in missing else "[not provided]"
                 for name in names}
    encoded = {name: tokenizer.encode(text, add_special_tokens=False) for name, text in originals.items()}
    marker = tokenizer.encode(TRUNCATION_MARKER, add_special_tokens=False)
    pre, suf = (tokenizer.encode(text, add_special_tokens=False) for text in (PREFIX, SUFFIX))
    empty = {name: "" for name in names}
    overhead = len(pre) + len(suf) + max(len(tokenizer.encode(_body(head, empty, mode), add_special_tokens=False))
                                       for head in HEADS)
    budget = max_length - overhead - 16
    min_field = max(16, len(marker) + 8)
    minima = {name: min(len(encoded[name]), min_field) for name in names}
    side_names = [[name for name in names if name.startswith(side + ".")] for side in ("query", "candidate")]
    for _ in range(32):
        side_budgets = _allocate([sum(len(encoded[name]) for name in group) for group in side_names], budget,
                                 [sum(minima[name] for name in group) for group in side_names])
        allocations = {}
        for group, side_budget in zip(side_names, side_budgets):
            allocations.update(zip(group, _allocate([len(encoded[name]) for name in group], side_budget,
                                                     [minima[name] for name in group])))
        rendered, selected = {}, {}
        for name in names:
            rendered[name], selected[name] = _trim(tokenizer, originals[name], encoded[name], allocations[name], marker)
        packed = {head: pre + tokenizer.encode(_body(head, rendered, mode), add_special_tokens=False) + suf for head in HEADS}
        excess = max(len(ids) for ids in packed.values()) - max_length
        if excess <= 0:
            fields = {name: {"original_tokens": len(encoded[name]), "allocated_tokens": allocations[name],
                             "selected_original_tokens": selected[name],
                             "rendered_tokens": len(tokenizer.encode(rendered[name], add_special_tokens=False)),
                             "truncated": len(encoded[name]) > allocations[name]} for name in names}
            packing = {"fields": fields, "missing_fields": missing, "shared_content_budget": budget,
                       "max_instruction_overhead": overhead, "boundary_margin": 16,
                       "query_truncated": any(fields[name]["truncated"] for name in side_names[0]),
                       "candidate_truncated": any(fields[name]["truncated"] for name in side_names[1])}
            return {head: {"input_ids": ids, "packing": packing} for head, ids in packed.items()}
        budget -= excess + 1
    raise ValueError("token budget could not be satisfied without losing required fields")


def iter_packed_tasks(tokenizer, job):
    groups = {}
    for pair in job["pairs"]:
        groups.setdefault(pair["qid"], deque()).append(pair)
    balanced = []
    while any(groups.values()):
        for group in groups.values():
            if group:
                balanced.append(group.popleft())
    for mode in MODES:
        for pair in balanced:
            packed = pack_pair(tokenizer, pair, mode, job.get("max_length", 1536))
            for head in HEADS:
                yield {"pair_id": pair["pair_id"], "qid": pair["qid"], "cid": pair["cid"],
                       "mode": mode, "head": head, **packed[head]}


def _atomic_json(path, value):
    temporary = path.with_name(path.name + f".tmp.{threading.get_ident()}")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _bootstrap(remaining_s):
    try:
        installed = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        installed = None
    try:
        importlib.metadata.version("requests")
        requests_present = True
    except importlib.metadata.PackageNotFoundError:
        requests_present = False
    if installed != TRANSFORMERS_VERSION or not requests_present:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==" + TRANSFORMERS_VERSION,
                        "requests"], check=True, timeout=max(1, remaining_s))


def find_job_path():
    override = os.environ.get("STRICTQWEN_JOB_PATH")
    if override:
        return Path(override)
    hits = sorted(glob.glob("/kaggle/input/**/job.json", recursive=True))
    if len(hits) != 1:
        raise ValueError(f"expected one input job.json, found {len(hits)}; set STRICTQWEN_JOB_PATH")
    return Path(hits[0])


def _output_dir(job):
    root = Path("/kaggle/working").resolve()
    requested = job.get("output", "out")
    if not isinstance(requested, str):
        raise ValueError("output must be a directory string")
    output = (root / requested).resolve()
    if output != root and root not in output.parents:
        raise ValueError("output escapes /kaggle/working")
    return output


def run_job(job, output_dir, start_time=None):
    """GPU entry point. Nothing here executes merely by importing this module."""
    validate_job(job)
    t0 = time.monotonic() if start_time is None else start_time
    deadline = t0 + job.get("budget_s", 1500)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    score_path, manifest_path = output / "scores.jsonl", output / "run.json"
    if score_path.exists() or manifest_path.exists():
        raise FileExistsError("new probe requires fresh output paths; refusing to overwrite prior results")
    lock = threading.RLock()
    info = {"complete": False, "status": "starting", "n_expected": len(job["pairs"])*6, "n_scored": 0,
            "n_input_pairs": len(job["pairs"]), "model_id": MODEL_ID, "model_revision": job["model_revision"],
            "job_sha256": hashlib.sha256(json.dumps(job, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
            "n_query_groups": len({pair["qid"] for pair in job["pairs"]}),
            "prompt_version": PROMPT_VERSION, "instruction_sha256": INSTRUCTION_SHA256,
            "instructions": HEAD_INSTRUCTIONS, "score_type": "yes_minus_no_logit_uncalibrated",
            "python": platform.python_version(), "budget_s": job.get("budget_s", 1500),
            "max_length": job.get("max_length", 1536), "requested_batch_size": job.get("batch_size", 2),
            "modes": list(MODES), "heads": list(HEADS), "schedule": "primary_first_query_round_robin",
            "n_truncated_predictions": 0, "n_missing_feature_predictions": 0,
            "counts_by_mode_head": {}, "oom_retries": 0, "peak_vram_gb": 0.0, "peak_reserved_gb": 0.0}
    def save():
        info["wall_total_s"] = round(time.monotonic()-t0, 3)
        _atomic_json(manifest_path, info)
    def hard_stop():
        with lock:
            complete = info["n_scored"] == info["n_expected"]
            info.update(status="complete" if complete else "budget_exhausted_hard_exit", complete=complete)
            save()
        os._exit(0)  # preserve partial Kaggle outputs; manifest explicitly marks incomplete
    with lock:
        save()
    watchdog = threading.Timer(max(0.01, deadline-time.monotonic()), hard_stop)
    watchdog.daemon = True
    watchdog.start()
    torch = None
    model = None
    try:
        _bootstrap(deadline-time.monotonic())
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if transformers.__version__ != TRANSFORMERS_VERSION:
            raise RuntimeError("fresh worker required after dependency bootstrap; Transformers pin is not active")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required; no CPU 4B fallback")
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats(0)
        torch.manual_seed(0)
        info.update(torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0), used_device="cuda:0", dtype="float16",
                    attention="sdpa", use_cache=False, n_gpus_available=torch.cuda.device_count())
        load_start = time.monotonic()
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=job["model_revision"],
                                                  padding_side="left", trust_remote_code=False)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        ids = label_token_ids(tokenizer)
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=job["model_revision"],
                  torch_dtype=torch.float16, attn_implementation="sdpa", trust_remote_code=False,
                  use_cache=False).to("cuda:0").eval()
        model.config.use_cache = False
        keep_last = "logits_to_keep" in inspect.signature(model.forward).parameters
        batch_size = job.get("batch_size", 2) if keep_last else 1
        info.update(model_load_s=round(time.monotonic()-load_start, 3), label_token_ids=ids,
                    resolved_model_revision=getattr(model.config, "_commit_hash", None),
                    logits_to_keep_supported=keep_last, effective_batch_size=batch_size,
                    logits_fallback=None if keep_last else "batch_size_1_full_sequence_logits", status="running")
        with lock:
            save()
        tasks = iter(iter_packed_tasks(tokenizer, job))
        pending = []
        exhausted = False
        def score_batch(batch):
            inputs = tokenizer.pad({"input_ids": [row["input_ids"] for row in batch]},
                                   padding=True, return_attention_mask=True, return_tensors="pt")
            inputs = {name: tensor.to("cuda:0") for name, tensor in inputs.items()}
            kwargs = {"use_cache": False}
            if keep_last:
                kwargs["logits_to_keep"] = 1
            with torch.inference_mode():
                logits = model(**inputs, **kwargs).logits[:, -1, :]
                selected = torch.stack((logits[:, ids["no"]], logits[:, ids["yes"]]), dim=1).float()
                if not torch.isfinite(selected).all().item():
                    raise RuntimeError("nonfinite yes/no logits")
                return selected.cpu().tolist()
        with score_path.open("x", encoding="utf-8", buffering=1) as stream:
            while True:
                if time.monotonic() >= deadline:
                    info["status"] = "budget_exhausted"
                    break
                while len(pending) < batch_size and not exhausted:
                    try:
                        pending.append(next(tasks))
                    except StopIteration:
                        exhausted = True
                if not pending:
                    info.update(status="complete", complete=info["n_scored"] == info["n_expected"])
                    break
                batch = pending[:batch_size]
                oom = False
                try:
                    scores = score_batch(batch)
                except torch.cuda.OutOfMemoryError:
                    if batch_size == 1:
                        info["status"] = "oom_at_batch_size_1"
                        raise
                    info["oom_retries"] += 1
                    batch_size = 1
                    info["effective_batch_size"] = 1
                    oom = True
                if oom:
                    gc.collect()
                    torch.cuda.empty_cache()
                    with lock:
                        save()
                    continue  # same pending token IDs; no lost/duplicated predictions
                with lock:
                    for task, (no_logit, yes_logit) in zip(batch, scores):
                        row = {key: task[key] for key in ("pair_id", "qid", "cid", "mode", "head", "packing")}
                        row.update(score=yes_logit-no_logit, yes_logit=yes_logit, no_logit=no_logit,
                                   score_type=info["score_type"], input_tokens=len(task["input_ids"]),
                                   elapsed_s=round(time.monotonic()-t0, 3))
                        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                    info["n_scored"] += len(batch)
                    for task in batch:
                        key = task["mode"]+"/"+task["head"]
                        info["counts_by_mode_head"][key] = info["counts_by_mode_head"].get(key, 0)+1
                        info["n_truncated_predictions"] += int(task["packing"]["query_truncated"] or task["packing"]["candidate_truncated"])
                        info["n_missing_feature_predictions"] += bool(task["packing"]["missing_fields"])
                    info["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(0)/1e9, 4)
                    info["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved(0)/1e9, 4)
                    save()
                del pending[:len(batch)]
                if info["n_scored"] == info["n_expected"]:
                    info.update(status="complete", complete=True)
                    break
                print("strictqwen", info["n_scored"], info["n_expected"], info["wall_total_s"], flush=True)
    except Exception as exc:
        with lock:
            if info["status"] != "oom_at_batch_size_1":
                info["status"] = "error"
            info["error"] = repr(exc)[:1000]
            info["complete"] = False
        raise
    finally:
        watchdog.cancel()
        with lock:
            if torch is not None and torch.cuda.is_available():
                try:
                    info["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(0)/1e9, 4)
                    info["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved(0)/1e9, 4)
                except Exception as exc:
                    info["vram_stats_error"] = repr(exc)[:200]
            save()


def main():
    start = time.monotonic()
    path = find_job_path()
    with path.open(encoding="utf-8") as stream:
        job = json.load(stream)
    validate_job(job)
    run_job(job, _output_dir(job), start_time=start)


if __name__ == "__main__":
    main()
