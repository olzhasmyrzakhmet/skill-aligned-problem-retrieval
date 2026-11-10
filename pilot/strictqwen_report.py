"""Frozen, standard-library evaluator for the existing private StrictQwen probe.

python -m pilot.strictqwen_report
No inference, remote calls, model imports, production edits, or eval10/eval11 reads.
"""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
JOB = ROOT / "data/kaggle/strictqwen_probe_20261104_in/job.json"
OUTPUT = ROOT / "data/kaggle/strictqwen_probe_20261104_out"
RESULT = ROOT / "results/pilot/strictqwen_result"
SPEC = ROOT / "research/2026-11-04-strictqwen-evaluation.md"
SUBMISSION = ROOT / "results/pilot/strictqwen_submission.json"
SUBMITTED_FILES = ["data/kaggle/strictqwen_probe_20261104_in/job.json",
                   "data/kaggle/strictqwen_probe_20261104_in/strictqwen.py",
                   "data/kaggle/strictqwen_probe_20261104_in/dataset-metadata.json",
                   "kaggle/strictqwen_probe_20261104/kernel.py",
                   "kaggle/strictqwen_probe_20261104/kernel-metadata.json"]
MODEL = "Qwen/Qwen3-Reranker-4B"
REVISION = "22e683669bc0f0bd69640a1354a6d0aebcfeede5"
INSTRUCTION_SHA = "e0aaa4840b2bbceced419189882af53fe414a7a20fbc0a7f3670603989f18031"
MODES = ["statement_profile", "profile_only"]
HEADS = ["strict", "method", "clone"]
SCORE_TYPE = "yes_minus_no_logit_uncalibrated"
THRESHOLDS = [0., .5, .7, .8, .9, .95, .98]


def parse_json(text):
    def object_pairs(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"duplicate JSON key: {key}")
            out[key] = value
        return out
    def invalid_constant(value):
        raise ValueError(f"nonfinite JSON constant: {value}")
    return json.loads(text, object_pairs_hook=object_pairs, parse_constant=invalid_constant)


def canonical_hash(job):
    return hashlib.sha256(json.dumps(job, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def validate_job(job):
    allowed = {"pairs", "model_id", "model_revision", "max_length", "batch_size", "budget_s", "modes", "heads", "output"}
    if not isinstance(job, dict) or set(job) - allowed:
        raise ValueError("unexpected job fields; separate labels/answers are forbidden")
    if job.get("model_id") != MODEL or job.get("model_revision") != REVISION:
        raise ValueError("wrong pinned model/revision")
    if job.get("modes") != MODES or job.get("heads") != HEADS:
        raise ValueError("six frozen arms required")
    if not isinstance(job.get("pairs"), list) or not 1 <= len(job["pairs"]) <= 1024:
        raise ValueError("invalid input pair count")
    if type(job.get("max_length", 1536)) is not int or not 384 <= job.get("max_length", 1536) <= 2048:
        raise ValueError("invalid input length cap")
    seen, endpoints = set(), set()
    for row in job["pairs"]:
        if not isinstance(row, dict) or set(row) != {"pair_id", "qid", "cid", "query", "candidate"}:
            raise ValueError("unexpected pair fields")
        if any(not isinstance(row[k], str) or not row[k] for k in ("pair_id", "qid", "cid")):
            raise ValueError("invalid pair identifier")
        if row["pair_id"] in seen or (row["qid"], row["cid"]) in endpoints:
            raise ValueError("duplicate input pair")
        seen.add(row["pair_id"]); endpoints.add((row["qid"], row["cid"]))
        for side in ("query", "candidate"):
            fields = row[side]
            if not isinstance(fields, dict) or set(fields) != {"statement", "profile"}:
                raise ValueError("unexpected pair-side fields; label-blind inputs required")
            if any(not isinstance(value, str) or len(value) > 100000 for value in fields.values()):
                raise ValueError("invalid pair-side text")
    return job


def packing_summary(rows):
    return {"n_scored": len(rows),
            "truncated_predictions": sum(bool(r.get("packing", {}).get("query_truncated")) or bool(r.get("packing", {}).get("candidate_truncated")) for r in rows),
            "missing_feature_predictions": sum(bool(r.get("packing", {}).get("missing_fields")) for r in rows),
            "predictions_without_packing": sum("packing" not in r for r in rows),
            "max_input_tokens": max((r.get("input_tokens", 0) for r in rows), default=None)}


def validate_probe(job, manifest, rows):
    validate_job(job)
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be an object")
    required = {"model_id": MODEL, "model_revision": REVISION, "instruction_sha256": INSTRUCTION_SHA,
                "job_sha256": canonical_hash(job), "modes": MODES, "heads": HEADS, "score_type": SCORE_TYPE}
    for field, value in required.items():
        if manifest.get(field) != value:
            raise ValueError(f"manifest provenance mismatch: {field}")
    if "instructions" in manifest:
        digest = hashlib.sha256(json.dumps(manifest["instructions"], sort_keys=True).encode()).hexdigest()
        if digest != INSTRUCTION_SHA:
            raise ValueError("manifest instruction text disagrees with pinned digest")
    n_pairs = len(job["pairs"])
    expected = n_pairs * len(MODES) * len(HEADS)
    if type(manifest.get("n_expected")) is not int or manifest["n_expected"] != expected:
        raise ValueError("manifest expected count mismatch")
    if type(manifest.get("n_scored")) is not int or manifest["n_scored"] != len(rows):
        raise ValueError("manifest scored count disagrees with rows")
    if type(manifest.get("complete")) is not bool:
        raise ValueError("manifest complete must be a boolean")
    if rows and manifest.get("resolved_model_revision") != REVISION:
        raise ValueError("resolved model revision is not verified")
    if manifest.get("resolved_model_revision") not in (None, REVISION):
        raise ValueError("resolved model revision mismatch")
    catalog = {p["pair_id"]: p for p in job["pairs"]}
    arms = {f"{mode}/{head}": {} for mode in MODES for head in HEADS}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("score row must be an object")
        pid, mode, head = row.get("pair_id"), row.get("mode"), row.get("head")
        if not isinstance(pid, str) or pid not in catalog:
            raise ValueError("unknown score pair")
        if mode not in MODES or head not in HEADS:
            raise ValueError("unknown score arm")
        if (row.get("qid"), row.get("cid")) != (catalog[pid]["qid"], catalog[pid]["cid"]):
            raise ValueError("score qid/cid mismatch")
        key = f"{mode}/{head}"
        if pid in arms[key]:
            raise ValueError("duplicate pair/mode/head score")
        if not finite(row.get("score")) or row.get("score_type") != SCORE_TYPE:
            raise ValueError("invalid uncalibrated logit score/type")
        if "yes_logit" in row or "no_logit" in row:
            if not finite(row.get("yes_logit")) or not finite(row.get("no_logit")):
                raise ValueError("selected logits must both be finite")
            if not math.isclose(row["score"], row["yes_logit"] - row["no_logit"], rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError("score differs from yes minus no logits")
        if "input_tokens" in row and (type(row["input_tokens"]) is not int or not 1 <= row["input_tokens"] <= job.get("max_length", 1536)):
            raise ValueError("invalid packed input length")
        if "packing" in row and not isinstance(row["packing"], dict):
            raise ValueError("packing diagnostics must be an object")
        arms[key][pid] = row
    coverage = {}
    for key, arm in arms.items():
        coverage[key] = {**packing_summary(list(arm.values())), "n_expected": n_pairs,
                         "coverage": len(arm) / n_pairs, "complete": len(arm) == n_pairs}
    all_complete = all(c["complete"] for c in coverage.values())
    if manifest["complete"] and not all_complete:
        raise ValueError("manifest complete but one or more arms are partial")
    return {"arms": arms, "coverage": coverage, "whole_job_complete": manifest["complete"] and all_complete,
            "manifest_complete": manifest["complete"], "manifest_status": manifest.get("status"),
            "n_scored": len(rows), "n_expected": expected}


def sigmoid(value):
    if not finite(value):
        raise ValueError("sigmoid input must be finite")
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1 + exponential)


def logsigmoid(value):
    if not finite(value):
        raise ValueError("logsigmoid input must be finite")
    return -math.log1p(math.exp(-value)) if value >= 0 else value - math.log1p(math.exp(value))


def factor_logscore(method, clone):
    result = logsigmoid(method) + logsigmoid(-clone)
    if not math.isfinite(result):
        raise ValueError("derived logscore exceeds finite range")
    return result


def discrimination(labels, scores):
    if len(labels) != len(scores) or any(type(v) is not bool for v in labels) or any(not finite(s) for s in scores):
        raise ValueError("finite, complete scores and binary labels required")
    positives = sum(labels); negatives = len(labels) - positives
    if not positives:
        return {"ap": None, "auc": None}
    ranked = sorted(zip(scores, labels), key=lambda item: item[0], reverse=True)
    tp, seen, ap = 0, 0, 0.
    for _, group in itertools.groupby(ranked, key=lambda item: item[0]):
        group = list(group); p = sum(y for _, y in group)
        tp += p; seen += len(group)
        ap += (p / positives) * (tp / seen)
    if not negatives:
        return {"ap": ap, "auc": None}
    neg_below, wins = 0, 0.
    for _, group in itertools.groupby(reversed(ranked), key=lambda item: item[0]):
        group = list(group); p = sum(y for _, y in group); n = len(group) - p
        wins += p * (neg_below + .5 * n); neg_below += n
    return {"ap": ap, "auc": wins / (positives * negatives)}


def rank_pairs(pairs, scores, caps, accepted=None):
    if any(p["pair_id"] not in scores for p in pairs):
        raise ValueError("missing scores cannot be filled with zero")
    if any(not finite(scores[p["pair_id"]]) for p in pairs):
        raise ValueError("ranking scores must be finite")
    if any(type(cap) is not int or cap < 0 for cap in caps.values()):
        raise ValueError("invalid query cap")
    lists = {q: [] for q in caps}
    for p in sorted(pairs, key=lambda p: (-scores[p["pair_id"]], p["cid"])):
        q, pid = p["qid"], p["pair_id"]
        if q not in caps:
            raise ValueError("pair query missing from caps")
        if (accepted is None or pid in accepted) and len(lists[q]) < caps[q]:
            lists[q].append(p["cid"])
    return lists


def frozen_label(a, b, c, template):
    if any(type(v) is not int or v not in range(4) for v in (a, b)) or type(template) is not bool:
        raise ValueError("unknown/invalid frozen judgment")
    if c is not None and (type(c) is not int or c not in range(4)):
        raise ValueError("invalid third grade")
    if abs(a - b) >= 2:
        if c is None:
            raise ValueError("third grade required")
        final = float(statistics.median([a, b, c]))
    else:
        final = (a + b) / 2
    return {"final": final, "template": template, "strict": final == 3 and not template,
            "broad": final >= 2 and not template}


def selection_metrics(pairs, labels, lists):
    lookup = {(p["qid"], p["cid"]): p["pair_id"] for p in pairs}
    selected = []
    for q, cs in lists.items():
        for c in cs:
            if (q, c) not in lookup or lookup[q, c] not in labels:
                raise ValueError("unknown selected label")
            selected.append(labels[lookup[q, c]])
    nq, shown = len(lists), len(selected)
    if not nq:
        raise ValueError("query population empty")
    strict, broad = sum(r["strict"] for r in selected), sum(r["broad"] for r in selected)
    total = sum(r["strict"] for r in labels.values())
    first = [labels[lookup[q, cs[0]]]["strict"] if cs else False for q, cs in lists.items()]
    hit, reciprocal = [], []
    for q, cs in lists.items():
        rank = next((i + 1 for i, c in enumerate(cs[:5]) if labels[lookup[q, c]]["strict"]), None)
        hit.append(rank is not None); reciprocal.append(1 / rank if rank else 0.)
    return {"shown": shown, "strict": strict, "strict_precision": strict / shown if shown else None,
            "strict_per_query": strict / nq, "fixed_p5_strict": strict / (5 * nq),
            "query_coverage": sum(bool(cs) for cs in lists.values()) / nq,
            "queries_at_least2": sum(len(cs) >= 2 for cs in lists.values()) / nq,
            "known_strict_recall": strict / total if total else None,
            "broad": broad, "broad_precision_sensitivity": broad / shown if shown else None,
            "hit_at1_strict": sum(first) / nq, "hit_at5_strict": sum(hit) / nq,
            "mrr_at5_strict": sum(reciprocal) / nq}


def evaluate_variants(job, probe, labels, baseline):
    pairs = job["pairs"]; pids = [p["pair_id"] for p in pairs]
    if set(labels) != set(pids) or any(type(r.get(t)) is not bool for r in labels.values() for t in ("strict", "broad")):
        raise ValueError("all input pairs require known strict/broad labels")
    cap5 = {q: 5 for q in baseline}; p_caps = {q: len(cs) for q, cs in baseline.items()}
    base = selection_metrics(pairs, labels, baseline)
    result = {}
    for mode in MODES:
        for kind, heads in (("strict", ["strict"]), ("method_only", ["method"]), ("factor", ["method", "clone"])):
            arms = [probe["arms"][f"{mode}/{head}"] for head in heads]
            scored = set.intersection(*(set(arm) for arm in arms))
            complete = all(len(arm) == len(pairs) for arm in arms)
            row = {"role": "primary" if (mode, kind) == ("statement_profile", "strict") else "secondary_or_control",
                   "n_scored": len(scored), "n_expected": len(pairs), "coverage": len(scored) / len(pairs),
                   "complete": complete, "metrics": None,
                   "score_semantics": "stable log of heuristic sigmoid(method)*(1-sigmoid(clone)); uncalibrated" if kind == "factor" else "raw yes-minus-no logit; sigmoid only for thresholds; uncalibrated"}
            result[f"{mode}/{kind}"] = row
            if not complete:
                continue
            scores = {pid: factor_logscore(arms[0][pid]["score"], arms[1][pid]["score"]) if kind == "factor" else arms[0][pid]["score"] for pid in pids}
            all5 = rank_pairs(pairs, scores, cap5)
            equal = rank_pairs(pairs, scores, p_caps)
            if sum(map(len, equal.values())) != base["shown"]:
                raise ValueError("complete ranked pool cannot fill saved P per-query caps")
            metrics = {"strict_discrimination": discrimination([labels[p]["strict"] for p in pids], [scores[p] for p in pids]),
                       "broad_discrimination_sensitivity": discrimination([labels[p]["broad"] for p in pids], [scores[p] for p in pids]),
                       "top5": selection_metrics(pairs, labels, all5),
                       "same_P_per_query_lengths": selection_metrics(pairs, labels, equal), "frontier": []}
            for threshold in THRESHOLDS:
                if kind == "factor":
                    boundary = math.log(threshold) if threshold else -math.inf
                    accepted = {pid for pid in pids if scores[pid] >= boundary}
                else:
                    accepted = {pid for pid in pids if sigmoid(scores[pid]) >= threshold}
                for name, caps in (("cap5", cap5), ("P_lengths", p_caps)):
                    ranked = rank_pairs(pairs, scores, caps, accepted)
                    met = selection_metrics(pairs, labels, ranked)
                    point90 = met["strict_precision"] is not None and met["strict_precision"] >= .9
                    preserve = met["shown"] >= base["shown"] and met["query_coverage"] >= base["query_coverage"] and met["strict"] >= base["strict"]
                    metrics["frontier"].append({"caps": name, "soft_threshold": threshold, **met,
                            "point90_strict": point90, "preserves_P_volume_coverage_strict_yield": preserve,
                            "point90_and_P_constraints": point90 and preserve})
            row["metrics"] = metrics
    return result


def pair_id(qid, cid):
    return "P" + hashlib.sha256(f"pair|{qid}|{cid}".encode()).hexdigest()[:8]


def read_old_labels(bank, job):
    ev = bank / "eval9"
    paths = [ev / "rankings_all.json", ev / "queries.json", *[ev / "judg/pool" / f"{j}.tsv" for j in "ABC"]]
    rankings = parse_json(paths[0].read_text(encoding="utf-8"))
    queries = parse_json(paths[1].read_text(encoding="utf-8"))["queries"]
    catalog = {(p["qid"], p["cid"]): p["pair_id"] for p in job["pairs"]}
    saved = {(q, c) for lists in rankings.values() for q, cs in lists.items() for c in cs}
    if len(catalog) != 564 or len(queries) != 80 or set(catalog) != saved:
        raise ValueError("job is not the exact old eval9 pair union")
    for lists in rankings.values():
        if set(lists) != set(queries) or any(len(cs) > 5 or len(set(cs)) != len(cs) for cs in lists.values()):
            raise ValueError("saved ranking/query snapshot mismatch")
    if any(pid != pair_id(q, c) for (q, c), pid in catalog.items()):
        raise ValueError("input pair identifiers differ from frozen pair hashes")
    raw = {}
    for judge, path in zip("ABC", paths[2:]):
        table = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            fields = line.split("\t", 4)
            if len(fields) != 5 or fields[1] not in ("0", "1", "2", "3") or any(fields[i] not in ("0", "1") for i in (2, 3)):
                raise ValueError(f"invalid frozen judge row: {judge}")
            if fields[0] in table:
                raise ValueError(f"duplicate frozen judge row: {judge}")
            table[fields[0]] = fields
        raw[judge] = table
    labels = {}
    for pid in catalog.values():
        if pid not in raw["A"] or pid not in raw["B"]:
            raise ValueError("missing frozen A/B label")
        a, b, c = raw["A"][pid], raw["B"][pid], raw["C"].get(pid)
        flag = any(row[i] == "1" for row in (a, b) for i in (2, 3))
        labels[pid] = frozen_label(int(a[1]), int(b[1]), int(c[1]) if c else None, flag)
    return labels, rankings, queries, paths


def load_probe(job_path, output_dir):
    job = validate_job(parse_json(job_path.read_text(encoding="utf-8")))
    manifests = sorted(output_dir.rglob("run.json")) if output_dir.exists() else []
    if not manifests:
        return job, None, []
    if len(manifests) != 1:
        raise ValueError("multiple output snapshots; pass a narrower --output-dir")
    manifest_path = manifests[0]; scores_path = manifest_path.with_name("scores.jsonl")
    manifest = parse_json(manifest_path.read_text(encoding="utf-8"))
    if not scores_path.exists() and manifest.get("n_scored") != 0:
        raise ValueError("scored manifest without scores.jsonl")
    rows = []
    if scores_path.exists():
        for line_no, line in enumerate(scores_path.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                try:
                    rows.append(parse_json(line))
                except ValueError as exc:
                    raise ValueError(f"malformed score JSON at line {line_no}: {exc}") from exc
    return job, validate_probe(job, manifest, rows), [manifest_path, *([scores_path] if scores_path.exists() else [])]


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def verify_submission(root, manifest_path):
    """Post-freeze provenance hardening only; no scoring or selection changes."""
    submitted = parse_json(manifest_path.read_text(encoding="utf-8"))
    expected = submitted.get("input_hashes")
    if not isinstance(expected, dict) or set(expected) != set(SUBMITTED_FILES):
        raise ValueError("submitted input hash manifest is incomplete or unexpected")
    actual = {}
    for name in SUBMITTED_FILES:
        path = root / name
        if not path.is_file() or file_hash(path) != expected[name]:
            raise ValueError(f"submitted snapshot byte mismatch: {name}")
        actual[name] = file_hash(path)
    return {"verified_file_count": len(actual), "submitted_file_sha256": actual,
            "submission_manifest_sha256": file_hash(manifest_path), "submission_state": submitted.get("state"),
            "hardening_scope": "post-freeze source provenance extension; score/target/selection rules unchanged"}


def render_report(report):
    lines = ["# StrictQwen: frozen strict-target evaluation", "", f"Статус: **{report['status']}**.", "",
             "Ретроспективный опыт на раскрытом eval9, не новое независимое подтверждение. Строгая цель: final==3 AND no OR-template. Broad final>=2 показан отдельно как sensitivity. Все scores и sigmoid/product scales некалиброваны; человеческие 90% не подтверждаются этим отчётом.", "",
             "В известном пуле 113 strict, cap5 oracle 110/400=27.5%; P strict69/300=23%. Для 90% при 300 shown нужны270 strict. Это невозможность в данном наблюдаемом пуле, а не потолок всей банки.", ""]
    if report["probe"] is None:
        lines += ["Выходы существующего private job ещё не найдены локально. Метрики scores отсутствуют; запускать новый job не требуется. Root должен получить выходы того же завершённого kernel и повторить CLI."]
    else:
        probe = report["probe"]
        lines += [f"Whole-job complete: **{probe['whole_job_complete']}**; manifest status={probe['manifest_status']}; scored {probe['n_scored']}/{probe['n_expected']}. Полные arms разрешены к оценке даже при partial whole-job; неполные arms имеют metrics=null.", "",
                  "## Покрытие исходных arms", "", "| Mode/head | Scored | Complete | Truncated | Missing features |", "|---|---:|---|---:|---:|"]
        for name, cov in probe["coverage"].items():
            lines.append(f"| {name} | {cov['n_scored']}/{cov['n_expected']} | {cov['complete']} | {cov['truncated_predictions']} | {cov['missing_feature_predictions']} |")
        lines += ["", "## Строгая discrimination и ranking", "", "| Variant | Strict AP | Strict AUC | Top5 strict/shown | Precision | Equal-P strict/300 | Equal-P precision |", "|---|---:|---:|---:|---:|---:|---:|"]
        for name, variant in report["variants"].items():
            met = variant["metrics"]
            if met is None:
                lines.append(f"| {name} | unknown (partial {variant['n_scored']}/{variant['n_expected']}) | — | — | — | — | — |")
                continue
            d, top, eq = met["strict_discrimination"], met["top5"], met["same_P_per_query_lengths"]
            def fmt(value, percent=False):
                return "unknown" if value is None else (f"{value:.1%}" if percent else f"{value:.4f}")
            lines.append(f"| {name} | {fmt(d['ap'])} | {fmt(d['auc'])} | {top['strict']}/{top['shown']} | {fmt(top['strict_precision'], True)} | {eq['strict']}/{eq['shown']} | {fmt(eq['strict_precision'], True)} |")
        lines += ["", "## Все заранее фиксированные пороги, cap5", "", "| Variant | Soft threshold | Strict/shown | Precision | Strict/query | C1 | C2 |", "|---|---:|---:|---:|---:|---:|---:|"]
        for name, variant in report["variants"].items():
            if variant["metrics"] is None:
                continue
            for row in variant["metrics"]["frontier"]:
                if row["caps"] != "cap5":
                    continue
                precision = "unknown (empty)" if row["strict_precision"] is None else f"{row['strict_precision']:.1%}"
                lines.append(f"| {name} | {row['soft_threshold']} | {row['strict']}/{row['shown']} | {precision} | {row['strict_per_query']:.3f} | {row['query_coverage']:.1%} | {row['queries_at_least2']:.1%} |")
        lines += ["", "## Broad sensitivity, отдельная цель", "", "| Variant | Broad AP | Broad AUC | Top5 broad/shown | Equal-P broad/shown |", "|---|---:|---:|---:|---:|"]
        for name, variant in report["variants"].items():
            if variant["metrics"] is None:
                continue
            met = variant["metrics"]; d = met["broad_discrimination_sensitivity"]; top = met["top5"]; eq = met["same_P_per_query_lengths"]
            lines.append(f"| {name} | {d['ap'] if d['ap'] is not None else 'unknown'} | {d['auc'] if d['auc'] is not None else 'unknown'} | {top['broad']}/{top['shown']} | {eq['broad']}/{eq['shown']} |")
        lines += ["", "JSON содержит обе схемы caps для каждого порога, fixedP5, known-positive recall, hit/MRR, полные packing diagnostics и provenance. Пустая выдача не имеет precision100%. Ни порог, ни head/mode не принимаются для production по этому раскрытому набору."]
    lines += ["", "## Воспроизведение", "", "`python -m pilot.strictqwen_report`", "",
              "Чистая стандартная библиотека; новых API/GPU/jobs нет. При нескольких локальных snapshots требуется `--output-dir` к одному snapshot. Evaluator проверяет canonical job hash, model revision и instruction SHA до численных метрик. Source hashes записаны в JSON.", "",
              "После freeze добавлена только provenance-проверка: byte SHA256 всех пяти отправленных input/worker/kernel/metadata файлов совпадают с input_hashes submission manifest. В JSON также включён hash самого submission manifest. Эта правка не меняет score, target, caps, threshold или выбор модели.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, default=JOB)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    submitted_provenance = verify_submission(ROOT, SUBMISSION)
    job, probe, consumed_outputs = load_probe(args.job, args.output_dir)
    labels, rankings, queries, label_paths = read_old_labels(ROOT / "data/bank", job)
    strict_counts = Counter(p["qid"] for p in job["pairs"] if labels[p["pair_id"]]["strict"])
    oracle_cap5 = sum(min(5, strict_counts[q]) for q in queries)
    baseline = selection_metrics(job["pairs"], labels, rankings["P"])
    if (sum(r["strict"] for r in labels.values()), oracle_cap5, baseline["strict"], baseline["shown"]) != (113, 110, 69, 300):
        raise ValueError("frozen strict-target snapshot changed")
    variants = evaluate_variants(job, probe, labels, rankings["P"]) if probe is not None else {}
    complete_variants = [v for v in variants.values() if v["complete"]]
    primary_complete = bool(variants and variants["statement_profile/strict"]["complete"])
    report = {"status": "awaiting_existing_job_outputs" if probe is None else ("complete_retrospective_probe" if probe["whole_job_complete"] else "partial_retrospective_probe"),
              "promoted": False, "human_accuracy_verified": False, "new_API_calls": 0, "new_GPU_jobs": 0,
              "target": "frozen final==3 AND NOT OR-template", "broad_target_sensitivity": "final>=2 AND NOT OR-template",
              "expected_model_id": MODEL, "expected_model_revision": REVISION, "expected_instruction_sha256": INSTRUCTION_SHA,
              "job_canonical_sha256": canonical_hash(job), "n_pairs": len(job["pairs"]), "n_queries": len(queries),
              "strict_positives": 113, "broad_positives": sum(r["broad"] for r in labels.values()),
              "known_pool_oracle_cap5": oracle_cap5, "known_pool_fixed_p5_ceiling": oracle_cap5 / (5 * len(queries)),
              "oracle_scope": "observed_selected_old_pool_not_entire_bank", "baseline_P": baseline,
              "saved_system_baselines": {name: selection_metrics(job["pairs"], labels, lists) for name, lists in rankings.items()},
              "probe": {k: v for k, v in probe.items() if k != "arms"} if probe is not None else None,
              "primary_complete": primary_complete, "complete_variant_count": len(complete_variants),
              "thresholds": THRESHOLDS, "variants": variants,
              "submitted_source_provenance": submitted_provenance,
              "point90_with_P_volume_coverage_yield_found": any(row["point90_and_P_constraints"] for v in complete_variants for row in v["metrics"]["frontier"]),
              "limits": ["Disclosed old eval9 development evidence; not independent prospective confirmation.",
                         "Frozen automatic Claude-family labels, not verified human precision.",
                         "Statement and extracted profiles can omit source context; missing facts are not assumed.",
                         "Sigmoid and factor scores are uncalibrated heuristics; no confidence guarantee or adoption.",
                         "Candidates are the old system-selected judged pool; no deployment precision or bank-wide ceiling.",
                         "Only complete arms enter metrics; incomplete scores are not imputed as zero/nonrelevant."],
              "source_sha256": {}}
    sources = [args.job, SPEC, Path(__file__), ROOT / "tests/test_strictqwen_report.py", *label_paths, *consumed_outputs,
               SUBMISSION, *[ROOT / name for name in SUBMITTED_FILES]]
    for path in sources:
        key = str(path.resolve().relative_to(ROOT)).replace("\\", "/") if path.resolve().is_relative_to(ROOT) else str(path.resolve())
        report["source_sha256"][key] = file_hash(path)
    RESULT.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    RESULT.with_suffix(".md").write_text(render_report(report), encoding="utf-8")
    print(json.dumps({"status": report["status"], "primary_complete": primary_complete, "complete_variants": len(complete_variants),
                      "point90_with_P_constraints": report["point90_with_P_volume_coverage_yield_found"], "result": str(RESULT)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
