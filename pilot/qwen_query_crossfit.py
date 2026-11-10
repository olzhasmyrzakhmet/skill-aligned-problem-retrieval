"""Retrospective, endpoint-purged query cross-fit on six cached Qwen logits.

python -m pilot.qwen_query_crossfit
No new inference, API/GPU, eval10/eval11, production adoption or threshold fitting.
"""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import sys

from pilot import strictqwen_report as E

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "research/2026-11-04-qwen-crossfit-spec.md"
OUT = ROOT / "results/pilot/qwen_query_crossfit"
THRESHOLDS = [0., .3, .5, .7, .8, .9, .95, .98]
FEATURES = [f"{mode}/{head}" for mode in E.MODES for head in E.HEADS] + [f"{mode}/method_minus_clone" for mode in E.MODES]
MODELS = {"direct_broad": "broad", "direct_strict": "strict", "conditional_broad": "broad", "conditional_strict": "strict"}


def fold_of(qid):
    return int.from_bytes(hashlib.sha256(qid.encode("utf-8")).digest()[:8], "big") % 5


def purged_split(pairs, heldout_query_ids):
    train, test, purged = [], [], []
    for i, pair in enumerate(pairs):
        if pair["qid"] in heldout_query_ids:
            test.append(i)
        elif pair["cid"] in heldout_query_ids:
            purged.append(i)
        else:
            train.append(i)
    endpoints = {pairs[i][side] for i in train for side in ("qid", "cid")}
    if endpoints & heldout_query_ids or set(train) & set(test):
        raise AssertionError("held-out query endpoint leaked into training")
    return train, test, purged


def require_complete_scores(scores, pids):
    if any(pid not in scores or not E.finite(scores[pid]) for pid in pids):
        raise ValueError("unknown/missing/nonfinite score must not become zero")


def stage_targets(rows, target):
    if target not in ("strict", "broad"):
        raise ValueError("undeclared target")
    for row in rows:
        if (not E.finite(row.get("final")) or not 0 <= row["final"] <= 3 or
                type(row.get("template")) is not bool or
                any(type(row.get(key)) is not bool for key in ("strict", "broad"))):
            raise ValueError("unknown model label")
        if row["strict"] != (row["final"] == 3 and not row["template"]) or row["broad"] != (row["final"] >= 2 and not row["template"]):
            raise ValueError("inconsistent model label")
    relevance = [row["final"] == 3 if target == "strict" else row["final"] >= 2 for row in rows]
    indices = [i for i, relevant in enumerate(relevance) if relevant]
    return relevance, indices, [not rows[i]["template"] for i in indices]


def policy(pairs, scores, caps, threshold):
    require_complete_scores(scores, [p["pair_id"] for p in pairs])
    accepted = {pid for pid, score in scores.items() if score >= threshold}
    return E.rank_pairs(pairs, scores, caps, accepted)


def fit_stage(x_train, labels, x_test):
    """Fit preprocessing only on this training subset; unsupported stages stay unknown."""
    # NumPy f2py tolerates absence of this unused optional encoding dependency.
    # This process-local workaround avoids observed Windows mypyc import failures.
    sys.modules["charset_normalizer"] = None
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    summary = {"n_train": len(labels), "positive": sum(labels), "negative": len(labels) - sum(labels),
               "preprocessing_fit_scope": "this_training_subset_only"}
    if len(set(labels)) != 2:
        return None, {**summary, "status": "unavailable_training_subset_lacks_two_classes"}
    model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                          LogisticRegression(C=.1, max_iter=2000, random_state=17))
    model.fit(x_train, labels)
    predictions = model.predict_proba(x_test)[:, 1].tolist()
    return predictions, {**summary, "status": "fitted", "iterations": model[-1].n_iter_.tolist()}


def crossfit(pairs, labels, queries, feature_rows):
    sys.modules["charset_normalizer"] = None
    import numpy as np
    x = np.asarray(feature_rows, dtype=float)
    if x.shape != (len(pairs), len(FEATURES)) or not np.isfinite(x).all():
        raise ValueError("complete eight-feature matrix required")
    pids = [p["pair_id"] for p in pairs]
    if set(pids) != set(labels):
        raise ValueError("missing old-pool labels")
    for target in ("broad", "strict"):
        stage_targets([labels[pid] for pid in pids], target)
    scores = {model: {pid: None for pid in pids} for model in MODELS}
    stages = {model: {stage: {pid: None for pid in pids} for stage in ("relevance", "notclone")}
              for model in MODELS if model.startswith("conditional")}
    folds, tested = [], set()
    for fold in range(5):
        heldout = {q for q in queries if fold_of(q) == fold}
        train, test, purged = purged_split(pairs, heldout)
        if not test:
            raise ValueError("fixed fold has no test pairs; no seed search is permitted")
        if tested & set(test):
            raise AssertionError("test pair assigned twice")
        tested.update(test)
        if {pids[i] for i in train} & {pids[i] for i in test}:
            raise AssertionError("pair leakage")
        fold_info = {"fold": fold, "heldout_query_ids": sorted(heldout), "heldout_queries": len(heldout),
                     "test_pairs": len(test), "train_pairs": len(train), "endpoint_only_purged_pairs": len(purged),
                     "training_endpoints_disjoint_from_heldout_queries": True,
                     "purged_pair_ids": [pids[i] for i in purged], "models": {}}
        train_labels = [labels[pids[i]] for i in train]
        for model, target in MODELS.items():
            if model.startswith("direct"):
                pred, detail = fit_stage(x[train], [row[target] for row in train_labels], x[test])
                fold_info["models"][model] = {"direct": detail}
                if pred is not None:
                    for index, value in zip(test, pred):
                        scores[model][pids[index]] = value
            else:
                relevance, relevant_indices, notclone = stage_targets(train_labels, target)
                r_pred, r_detail = fit_stage(x[train], relevance, x[test])
                relevant_global = [train[i] for i in relevant_indices]
                n_pred, n_detail = fit_stage(x[relevant_global], notclone, x[test])
                fold_info["models"][model] = {"relevance": r_detail, "notclone_given_relevance": n_detail}
                if r_pred is not None:
                    for index, value in zip(test, r_pred):
                        stages[model]["relevance"][pids[index]] = value
                if n_pred is not None:
                    for index, value in zip(test, n_pred):
                        stages[model]["notclone"][pids[index]] = value
                if r_pred is not None and n_pred is not None:
                    for index, r_value, n_value in zip(test, r_pred, n_pred):
                        scores[model][pids[index]] = r_value * n_value
        folds.append(fold_info)
    if tested != set(range(len(pairs))):
        raise AssertionError("not every pair received exactly one held-out assignment")
    return scores, stages, folds


def metrics(pairs, labels, lists):
    result = E.selection_metrics(pairs, labels, lists)
    nq = len(lists); total = sum(row["broad"] for row in labels.values())
    return {**result, "broad_per_query": result["broad"] / nq,
            "fixed_p5_broad": result["broad"] / (5 * nq),
            "known_broad_recall": result["broad"] / total if total else None}


def oracles(pairs, labels, queries):
    result = {}
    for target in ("broad", "strict"):
        counts = Counter(p["qid"] for p in pairs if labels[p["pair_id"]][target])
        capped = sum(min(5, counts[q]) for q in queries)
        result[target] = {"known_positive_pairs": sum(counts.values()), "cap5_positive_count": capped,
                          "fixed_p5_ceiling": capped / (5 * len(queries)),
                          "queries_without_known_positive": sum(counts[q] == 0 for q in queries),
                          "scope": "selected_old_judged_pool_not_entire_bank"}
    return result


def evaluate(pairs, labels, baseline, scores):
    pids = [p["pair_id"] for p in pairs]
    base = metrics(pairs, labels, baseline)
    caps = {"cap5": {q: 5 for q in baseline}, "P_lengths": {q: len(cs) for q, cs in baseline.items()}}
    result = {}
    for model, target in MODELS.items():
        pred = scores[model]
        n_scored = sum(E.finite(pred.get(pid)) for pid in pids)
        result[model] = {"training_target": target, "n_scored": n_scored, "n_expected": len(pairs),
                         "complete": n_scored == len(pairs), "metrics": None}
        if n_scored != len(pairs):
            continue
        require_complete_scores(pred, pids)
        result[model]["metrics"] = {
            "strict_discrimination": E.discrimination([labels[p]["strict"] for p in pids], [pred[p] for p in pids]),
            "broad_discrimination": E.discrimination([labels[p]["broad"] for p in pids], [pred[p] for p in pids]),
            "unthresholded": {}, "frontier": []}
        for cap_name, query_caps in caps.items():
            lists = policy(pairs, pred, query_caps, 0.)
            unthresholded = metrics(pairs, labels, lists)
            if cap_name == "P_lengths" and unthresholded["shown"] != base["shown"]:
                raise ValueError("complete model did not preserve exact per-query P length")
            result[model]["metrics"]["unthresholded"][cap_name] = unthresholded
            for threshold in THRESHOLDS:
                met = metrics(pairs, labels, policy(pairs, pred, query_caps, threshold))
                target_count = met[target]
                precision = target_count / met["shown"] if met["shown"] else None
                preserve = (met["shown"] >= base["shown"] and met["query_coverage"] >= base["query_coverage"] and
                            target_count >= base[target])
                point90 = precision is not None and precision >= .9
                result[model]["metrics"]["frontier"].append({"caps": cap_name, "threshold": threshold, **met,
                    "training_target_precision": precision, "point90_for_training_target": point90,
                    "preserves_P_volume_coverage_target_yield": preserve,
                    "point90_and_P_constraints": point90 and preserve})
    return result


def stage_metrics(pairs, labels, stages):
    pids = [p["pair_id"] for p in pairs]
    result = {}
    for model, predictions in stages.items():
        target = MODELS[model]
        relevance, relevant, notclone = stage_targets([labels[p] for p in pids], target)
        relevant_pids = [pids[i] for i in relevant]
        complete_r = all(E.finite(predictions["relevance"][p]) for p in pids)
        complete_n = all(E.finite(predictions["notclone"][p]) for p in relevant_pids)
        result[model] = {"relevance_target": "final==3" if target == "strict" else "final>=2",
            "relevance_test_pairs": len(pids), "conditional_notclone_test_pairs": len(relevant_pids),
            "conditional_notclone_test_positive": sum(notclone),
            "relevance_discrimination": E.discrimination(relevance, [predictions["relevance"][p] for p in pids]) if complete_r else None,
            "notclone_discrimination_among_true_relevant": E.discrimination(notclone, [predictions["notclone"][p] for p in relevant_pids]) if complete_n else None,
            "descriptive_means_on_final_target_positives": None}
        positives = [p for p in pids if labels[p][target]]
        if positives and all(E.finite(predictions[s][p]) for p in positives for s in ("relevance", "notclone")):
            result[model]["descriptive_means_on_final_target_positives"] = {
                "relevance_score": sum(predictions["relevance"][p] for p in positives) / len(positives),
                "conditional_notclone_score": sum(predictions["notclone"][p] for p in positives) / len(positives),
                "product_score": sum(predictions["relevance"][p] * predictions["notclone"][p] for p in positives) / len(positives)}
    return result


def render(report):
    lines = ["# Qwen: query cross-fit conditional calibration", "",
        "Ретроспективный CPU spike на старом раскрытом eval9. Это cross-fitted оценка обученных score-моделей, не новая независимая проверка или подтверждение человеческих 90%.", "",
        "Пять folds заданы SHA256 qid до fit. В каждом training fold исключены пары, содержащие held-out query ID на любом конце. Восемь признаков и четыре модели зафиксированы до fit; preprocessing обучен только на соответствующем training subset.", "",
        "## Размеры split и fit", "", "| Fold | Held-out queries | Test pairs | Train pairs | Endpoint-only purged |", "|---|---:|---:|---:|---:|"]
    for fold in report["folds"]:
        lines.append(f"| {fold['fold']} | {fold['heldout_queries']} | {fold['test_pairs']} | {fold['train_pairs']} | {fold['endpoint_only_purged_pairs']} |")
    lines += ["", "## Held-out discrimination и exact P lengths", "",
        "| Model / training target | Strict AP | Strict AUC | Broad AP | Broad AUC | Strict/300 | Broad/300 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for model, row in report["models"].items():
        if row["metrics"] is None:
            lines.append(f"| {model} | unknown ({row['n_scored']}/{row['n_expected']}) | — | — | — | — | — |")
            continue
        m = row["metrics"]; s = m["strict_discrimination"]; b = m["broad_discrimination"]; p = m["unthresholded"]["P_lengths"]
        lines.append(f"| {model} / {row['training_target']} | {s['ap']:.4f} | {s['auc']:.4f} | {b['ap']:.4f} | {b['auc']:.4f} | {p['strict']}/{p['shown']} | {p['broad']}/{p['shown']} |")
    lines += ["", "P baseline: strict 69/300, broad 213/300. Предсказания для каждого cross-fit сравнения получены без обучения на held-out query endpoints. Это не устраняет prior adaptation к раскрытому eval9 или shared candidate/family effects.", "",
              "## Контекст: ранее фиксированные raw controls без нового fit", "",
              "Те же замороженные zero-shot controls из strictqwen_report приведены для сравнения. Их score-правила и ранее известные результаты не выбирались по этому cross-fit; это не дополнительные обучаемые модели.", "",
              "| Raw control | Strict AP | Strict AUC | Broad AP | Broad AUC |", "|---|---:|---:|---:|---:|"]
    for name, control in report["preexisting_unfitted_controls"].items():
        s, b = control["strict_discrimination"], control["broad_discrimination_sensitivity"]
        lines.append(f"| {name} | {s['ap']:.4f} | {s['auc']:.4f} | {b['ap']:.4f} | {b['auc']:.4f} |")
    lines += ["", "Conditional strict восстанавливает часть качества относительно исходного некалиброванного factor, но не превосходит primary raw strict по AP. Это описательное сравнение на том же раскрытом пуле, без нового выбора модели.", "",
              "## Все заранее фиксированные пороги, cap5", "",
              "| Model | Threshold | Shown | Strict | Broad | Target precision | Target yield/query | C1 | C2 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for model, result in report["models"].items():
        if result["metrics"] is None:
            continue
        target = result["training_target"]
        for row in result["metrics"]["frontier"]:
            if row["caps"] != "cap5":
                continue
            prec = "unknown (empty)" if row["training_target_precision"] is None else f"{row['training_target_precision']:.1%}"
            lines.append(f"| {model} | {row['threshold']} | {row['shown']} | {row['strict']} | {row['broad']} | {prec} | {row[target] / report['n_queries']:.3f} | {row['query_coverage']:.1%} | {row['queries_at_least2']:.1%} |")
    lines += ["", "## Условные stages: оценки на held-out парах", "",
              "| Model | Relevance AP / AUC | Not-clone AP / AUC среди relevant | Relevant test N |", "|---|---:|---:|---:|"]
    for model, stage in report["stage_gap"].items():
        r, n = stage["relevance_discrimination"], stage["notclone_discrimination_among_true_relevant"]
        a = f"{r['ap']:.4f} / {r['auc']:.4f}" if r else "unknown"
        b = f"{n['ap']:.4f} / {n['auc']:.4f}" if n else "unknown"
        lines.append(f"| {model} | {a} | {b} | {stage['conditional_notclone_test_pairs']} |")
    lines += ["", "Вторая stage обучается только на relevant training pairs; не на всех not-template примерах. Умножение estimated P(relevance) и estimated P(notclone|relevance) использует conditional chain rule, но эти fitted scores не являются гарантированно калиброванными вероятностями. Stage metrics относятся к разным задачам и не являются причинной декомпозицией качества.", "",
              "## Ограничения и воспроизведение", "",
              "Known-pool oracle: broad359 positives / cap5 max288 (72% от400 мест); strict113 / cap5 max110 (27.5%). Это ограничения наблюдаемого выбранного пула, не всего банка. Strict90% при300 shown потребовали бы270 positives и здесь невозможны.", "",
              f"90% с одновременным сохранением объёма/охвата/target-yield P найдено: **{report['point90_with_P_constraints_found']}**. Никакая модель или threshold не принимается по этому опыту; исходная цель90% остаётся открытой.", "",
              "`python -m pilot.qwen_query_crossfit` — только existing cached inputs. JSON содержит class counts всех30 training stages, обе схемы caps и все пороги; CSV — все564 out-of-fold predictions и staged scores. Нет новых API/GPU/jobs, eval10/eval11 или production changes. Source hashes и package versions сохранены в JSON.", ""]
    return "\n".join(lines)


def main():
    submitted = E.verify_submission(ROOT, E.SUBMISSION)
    job, probe, outputs = E.load_probe(E.JOB, E.OUTPUT)
    if probe is None or not probe["whole_job_complete"] or not all(c["complete"] for c in probe["coverage"].values()):
        raise ValueError("all six cached arms must be complete; no unknown score imputation")
    labels, rankings, queries, label_paths = E.read_old_labels(ROOT / "data/bank", job)
    pairs = [{k: p[k] for k in ("pair_id", "qid", "cid")} for p in job["pairs"]]
    feature_rows = []
    for pair in pairs:
        pid = pair["pair_id"]
        values = [probe["arms"][f"{mode}/{head}"][pid]["score"] for mode in E.MODES for head in E.HEADS]
        feature_rows.append(values + [values[1] - values[2], values[4] - values[5]])
    print("Frozen 4 models, 5 query folds, endpoint purge; fitting cached CPU stages", flush=True)
    scores, stages, folds = crossfit(pairs, labels, queries, feature_rows)
    models = evaluate(pairs, labels, rankings["P"], scores)
    raw_controls = {name: {key: value["metrics"][key] for key in
                    ("strict_discrimination", "broad_discrimination_sensitivity", "same_P_per_query_lengths")}
                    for name, value in E.evaluate_variants(job, probe, labels, rankings["P"]).items()}
    oracle = oracles(pairs, labels, queries)
    if (oracle["broad"]["known_positive_pairs"], oracle["broad"]["cap5_positive_count"],
            oracle["strict"]["known_positive_pairs"], oracle["strict"]["cap5_positive_count"]) != (359, 288, 113, 110):
        raise ValueError("old known-pool target definitions changed")
    import numpy as np
    import sklearn
    report = {"status": "retrospective_endpoint_purged_query_crossfit_development_only", "promoted": False,
              "human_accuracy_verified": False, "new_API_calls": 0, "new_GPU_jobs": 0,
              "n_queries": len(queries), "n_pairs": len(pairs), "n_folds": 5,
              "fold_rule": "int.from_bytes(sha256(qid UTF8)[:8], big) % 5",
              "features": FEATURES, "fixed_models": MODELS, "C": .1, "thresholds": THRESHOLDS,
              "preprocessing": "training-subset median imputer + StandardScaler, each fold/stage separately",
              "submitted_source_provenance": submitted, "baseline_P": metrics(pairs, labels, rankings["P"]),
              "oracles": oracle, "folds": folds, "models": models, "stage_gap": stage_metrics(pairs, labels, stages),
              "preexisting_unfitted_controls": raw_controls,
              "raw_control_context": "previously frozen strictqwen_report rules; no additional fitted model or score selection",
              "point90_with_P_constraints_found": any(v["point90_and_P_constraints"] for r in models.values() if r["metrics"] for v in r["metrics"]["frontier"]),
              "versions": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__},
              "optional_charset_disabled_process_locally": True,
              "limits": ["Old disclosed pool and repeated scientific adaptation remain; cross-fit is not fresh evaluation.",
                         "Held-out query IDs are purged at either endpoint, but shared candidate/family dependence may remain.",
                         "Only 564 selected pairs, with 113 strict positives; results are not bank-wide/human precision.",
                         "Conditional models use the correct training subset but estimated probabilities are not certified calibrated.",
                         "No model, parameter or threshold is selected for adoption from these outcomes."], "source_sha256": {}}
    paths = [Path(__file__), SPEC, ROOT / "tests/test_qwen_query_crossfit.py", Path(E.__file__), E.SPEC,
             E.JOB, E.SUBMISSION, *[ROOT / name for name in E.SUBMITTED_FILES], *outputs, *label_paths]
    for path in paths:
        report["source_sha256"][str(path.relative_to(ROOT)).replace("\\", "/")] = E.file_hash(path)
    OUT.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    csv_rows = []
    for i, pair in enumerate(pairs):
        pid = pair["pair_id"]
        row = {**pair, "fold": fold_of(pair["qid"]), **labels[pid], **dict(zip(FEATURES, feature_rows[i]))}
        row.update({model: pred[pid] for model, pred in scores.items()})
        for model, sub in stages.items():
            row.update({f"{model}/{stage}": pred[pid] for stage, pred in sub.items()})
        csv_rows.append(row)
    with OUT.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0])); writer.writeheader(); writer.writerows(csv_rows)
    OUT.with_suffix(".md").write_text(render(report), encoding="utf-8")
    print(json.dumps({"result": str(OUT), "point90_with_P_constraints": report["point90_with_P_constraints_found"],
                      "discrimination": {k: v["metrics"] and {t: v["metrics"][t + "_discrimination"] for t in ("strict", "broad")} for k, v in models.items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
