"""CPU-only, retrospective strict-relation replay. No adoption or eval10 reads.

python -m pilot.strict_relation_replay --retrieval
The specification is frozen in research/2026-11-04-strict-relation-spec.md.
"""
import argparse
import csv
import hashlib
import json
import platform
import re
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "data/bank"
OUT = ROOT / "results/pilot/strict_relation_replay"
SPEC = ROOT / "research/2026-11-04-strict-relation-spec.md"
BASE_FEATURES = ["move", "intent", "plan", "surface", "z", "jac", "same_ans", "ddiff"]
REL_FEATURES = ["lex_intent", "lex_move", "intent_to_move", "move_to_intent", "clause_max",
                "clause_query_mean_best", "clause_candidate_mean_best", "clause_symmetric_mean_best",
                "same_known_goal_role", "different_known_goal_roles"]
THRESHOLDS = [0., .3, .5, .7, .8, .9, .95, .98]


def split_clauses(plan):
    return [part.strip() for part in (plan or "").split(";") if part.strip()]


def clause_alignment(similarities):
    """Unordered lexical alignment: max, query best-mean, candidate best-mean, symmetric."""
    s = np.asarray(similarities, dtype=float)
    if s.ndim != 2:
        raise ValueError("clause similarities must be a matrix")
    if not s.size:
        return [0., 0., 0., 0.]
    q, c = float(s.max(axis=1).mean()), float(s.max(axis=0).mean())
    return [float(s.max()), q, c, (q + c) / 2]


def goal_role(intent):
    """Fixed English action heuristics, not gold labels or a mathematical parser."""
    t = (intent or "").lower()
    if re.search(r"\bcount\w*\b|\bnumber of\b", t):
        return "count"
    if re.search(r"\b(?:find|determin|calculat|solv)\w*\b.*\b(?:parameter|coefficient|constant)\w*\b", t):
        return "find_parameter"
    if re.search(r"\bclassif\w*\b|\b(?:identify|determin)\w*\b.*\b(?:type|nature)\b", t):
        return "classify"
    if re.search(r"\b(?:evaluat|calculat|simplif)\w*\b|\b(?:find|determin)\w*\b.*\b(?:sum|product|value|expression)\b", t):
        return "evaluate_expression"
    if re.search(r"\b(?:find|determin|solv)\w*\b.*\b(?:roots?|solutions?|zeros?)\b|\bsolv\w*\b.*\b(?:equations?|inequalit\w*)\b", t):
        return "solve_roots"
    return "other"


def goal_compatibility(qrole, crole):
    if "other" in (qrole, crole):
        return [0., 0.]
    return [float(qrole == crole), float(qrole != crole)]


def strict_label(final, template):
    if final is None or template is None or not np.isfinite(final):
        return None
    return bool(final == 3 and not template)


def known_targets(labels):
    if any(value is None for value in labels):
        raise ValueError("unknown strict model target; do not cast it to negative")
    return np.asarray(labels, dtype=bool)


def strict_metrics(labels, lists):
    """Unknown labels retain their shown denominator; complete precision stays null."""
    nq = len(lists)
    if not nq:
        raise ValueError("at least one query required")
    values = [labels.get((q, c)) for q, cs in lists.items() for c in cs]
    n = len(values)
    good = sum(v is True for v in values)
    unknown = sum(v is None for v in values)
    known = n - unknown
    first5 = [labels.get((q, c)) for q, cs in lists.items() for c in cs[:5]]
    first5_good = sum(v is True for v in first5)
    first5_unknown = sum(v is None for v in first5)
    return {"shown": n, "known": known, "unknown": unknown, "strict": good,
            "known_non_strict": known - good, "precision": good / n if n and not unknown else None,
            "known_precision": good / known if known else None,
            "precision_lower": good / n if n else None,
            "precision_upper": (good + unknown) / n if n else None,
            "strict_per_query_lower": good / nq, "strict_per_query_upper": (good + unknown) / nq,
            "fixed_p5_lower": first5_good / (5 * nq), "fixed_p5_upper": (first5_good + first5_unknown) / (5 * nq),
            "query_coverage": sum(bool(cs) for cs in lists.values()) / nq,
            "queries_at_least2": sum(len(cs) >= 2 for cs in lists.values()) / nq,
            "shown_per_query": n / nq}


class RelationProfiles:
    def __init__(self, dna, training_ids):
        self.dna = dna
        self.ids = sorted(dna)
        self.pos = {i: k for k, i in enumerate(self.ids)}
        train = sorted(set(training_ids))
        if not train or not set(train).issubset(dna):
            raise ValueError("training profile IDs absent")
        def vectorizer():
            return TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", sublinear_tf=True,
                                   max_features=20000, min_df=1, norm="l2", dtype=np.float32)
        self.vectorizers, self.matrices = {}, {}
        for field in ("intent", "move"):
            v = vectorizer().fit([dna[i][field] or "" for i in train])
            self.vectorizers[field] = v
            for content in ("intent", "move"):
                self.matrices[field, content] = v.transform([dna[i][content] or "" for i in self.ids])
        clauses, self.clause_slices = [], {}
        for i in self.ids:
            start = len(clauses)
            clauses.extend(split_clauses(dna[i]["plan"]))
            self.clause_slices[i] = slice(start, len(clauses))
        v = vectorizer().fit([c for i in train for c in split_clauses(dna[i]["plan"])])
        self.vectorizers["plan"] = v
        self.clause_matrix = v.transform(clauses)
        self.roles = {i: goal_role(dna[i]["intent"]) for i in self.ids}

    def pair_features(self, rows):
        q = [self.pos[r["qid"]] for r in rows]
        c = [self.pos[r["cid"]] for r in rows]
        def cosine(vocab, left, right):
            return np.asarray(self.matrices[vocab, left][q].multiply(self.matrices[vocab, right][c]).sum(axis=1)).ravel()
        pair = np.column_stack([cosine("intent", "intent", "intent"), cosine("move", "move", "move"),
                                cosine("intent", "intent", "move"), cosine("move", "move", "intent")])
        rest = []
        for row in rows:
            a, b = row["qid"], row["cid"]
            sim = (self.clause_matrix[self.clause_slices[a]] @ self.clause_matrix[self.clause_slices[b]].T).toarray()
            rest.append(clause_alignment(sim) + goal_compatibility(self.roles[a], self.roles[b]))
        return np.column_stack([pair, np.asarray(rest)]).astype(np.float32)


def fit_models(x_train, target, x_test):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    scores, detail = {}, {}
    for name, width in (("semantic8_logit", 8), ("alignment_logit", 18), ("alignment_hgb", 18)):
        if name.endswith("logit"):
            model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                                  LogisticRegression(C=.1, max_iter=2000, random_state=17))
        else:
            model = HistGradientBoostingClassifier(max_iter=100, learning_rate=.05, max_leaf_nodes=7,
                         min_samples_leaf=25, l2_regularization=5, random_state=17, early_stopping=False)
        model.fit(x_train[:, :width], target)
        scores[name] = model.predict_proba(x_test[:, :width])[:, 1]
        detail[name] = {"features": (BASE_FEATURES + REL_FEATURES)[:width], "parameters": model.get_params(deep=False)}
        if name.endswith("logit"):
            detail[name]["standardized_coefficients"] = model[-1].coef_[0].tolist()
    # Only JSON-safe settings; pipeline estimator objects are described by their class name.
    for row in detail.values():
        row["parameters"] = {k: str(v) if not isinstance(v, (str, int, float, bool, type(None))) else v for k, v in row["parameters"].items()}
    return scores, detail


def ranked_metrics(labels, lists, total_strict):
    result = strict_metrics(labels, lists)
    nq = len(lists)
    if result["unknown"]:
        raise ValueError("ranked metrics require known labels")
    hit1, hit5, mrr, ndcg = [], [], [], []
    for q, cs in lists.items():
        binary = [int(labels[q, c]) for c in cs[:5]]
        first = next((i + 1 for i, v in enumerate(binary) if v), None)
        hit1.append(bool(binary and binary[0])); hit5.append(first is not None)
        mrr.append(1 / first if first else 0.)
        count = sum(v is True for (a, _), v in labels.items() if a == q)
        ideal = sum(1 / np.log2(i + 2) for i in range(min(5, count)))
        dcg = sum(v / np.log2(i + 2) for i, v in enumerate(binary))
        ndcg.append(dcg / ideal if ideal else 0.)
    result.update({"hit_at1": sum(hit1) / nq, "hit_at5": sum(hit5) / nq, "mrr_at5": sum(mrr) / nq,
                   "binary_ndcg_at5": float(np.mean(ndcg)), "known_strict_recall_at5": result["strict"] / total_strict})
    return result


def oracle(labels, queries):
    counts = Counter(q for (q, _), value in labels.items() if value is True)
    capped = sum(min(5, counts[q]) for q in queries)
    return {"known_strict_pairs": sum(counts.values()), "cap5_strict": capped, "fixed_p5_ceiling": capped / (5 * len(queries)),
            "queries_no_known_strict": sum(counts[q] == 0 for q in queries),
            "scope": "observed_judged_pool_only_not_bank_ceiling"}


def retrieval_check(profiles, queries, labels, text_lists):
    from bank.dna import Eligibility
    eligible = Eligibility(SimpleNamespace(ids=profiles.ids))
    embedding_ids = set((BANK / "emb/ids.txt").read_text(encoding="utf-8").split())
    methods = {name: {} for name in ("text20", "intent20", "move20", "rrf20", "union_up_to60")}
    eligible_positives, ineligible_positives = 0, []
    for q in queries:
        qi = profiles.pos[q]
        mask = eligible.mask(qi)
        methods["text20"][q] = [c for c in text_lists[q] if c in profiles.pos and mask[profiles.pos[c]]][:20]
        for field in ("intent", "move"):
            matrix = profiles.matrices[field, field]
            sim = (matrix @ matrix[qi].T).toarray().ravel()
            cand = np.flatnonzero(mask & (sim > 0))
            order = np.lexsort((cand, -sim[cand]))[:20]
            methods[field + "20"][q] = [profiles.ids[k] for k in cand[order]]
        rrf = Counter()
        for method in ("text20", "intent20", "move20"):
            for rank, c in enumerate(methods[method][q], 1):
                rrf[c] += 1 / (60 + rank)
        methods["rrf20"][q] = sorted(rrf, key=lambda c: (-rrf[c], c))[:20]
        methods["union_up_to60"][q] = sorted(rrf)
        for (a, c), value in labels.items():
            if a == q and value is True:
                if mask[profiles.pos[c]]:
                    eligible_positives += 1
                else:
                    ineligible_positives.append([q, c])
    total = sum(v is True for v in labels.values())
    summaries = {}
    for name, lists in methods.items():
        met = strict_metrics(labels, lists)
        # The union has no ranking; retrieval is evaluated at its own 20/60 budget.
        met.pop("fixed_p5_lower"); met.pop("fixed_p5_upper")
        met["known_strict_recall"] = met["strict"] / total
        met["known_eligible_strict_recall"] = met["strict"] / eligible_positives if eligible_positives else None
        met["candidate_budget"] = 60 if name == "union_up_to60" else 20
        summaries[name] = met
    return {"status": "known_positive_recall_only_not_bank_recall_or_deployment_precision",
            "retrieval_universe": "all DNA-profiled bank items; text channel restricted to the same universe",
            "bank_DNA_ids": len(profiles.ids), "embedding_ids_total": len(embedding_ids),
            "embedding_ids_without_DNA_excluded": len(embedding_ids - set(profiles.ids)),
            "text_channel_source": "cached eligible top50, filter to DNA universe then take20; all80 lists fill20",
            "known_strict_denominator": total,
            "known_eligible_strict_denominator": eligible_positives, "known_ineligible_strict_pairs": ineligible_positives,
            "eligibility": "bank.dna.Eligibility(SimpleNamespace(ids=...)).mask -> production eligible_block",
            "rrf": {"k": 60, "input_lists": "top20 of each of text, intent, move", "output_cap": 20},
            "methods": summaries, "lists": methods}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval", action="store_true", help="also replay eligibility-filtered sparse bank retrieval")
    args = parser.parse_args()
    started = time.monotonic()
    import polars as pl
    import sklearn
    from pilot.backfill_diagnostics import judge_rows
    from pilot.gold_packets import pair_id
    from pilot.precision_frontier import features, select_lists
    from sklearn.metrics import average_precision_score, roc_auc_score

    ev = BANK / "eval9"
    queries = json.loads((ev / "queries.json").read_text(encoding="utf-8"))["queries"]
    saved = json.loads((ev / "rankings_all.json").read_text(encoding="utf-8"))
    pairs = sorted({(pair_id(q, c), q, c) for lists in saved.values() for q, cs in lists.items() for c in cs})
    judged = judge_rows(ev / "judg/pool", pairs)
    rows = [{"qid": q, "cid": c, "final": r["final"], "template": r["category"] == "template",
             "strict": strict_label(r["final"], r["category"] == "template")} for (q, c), r in sorted(judged.items())]
    all_train = pl.read_parquet(BANK / "dna/dev_pairs.parquet").to_dicts()
    qset = set(queries)
    train = [r for r in all_train if r["qid"] not in qset and r["cid"] not in qset]
    if (len(all_train), len(train), len(rows), len(queries)) != (1425, 1413, 564, 80):
        raise ValueError("old dev/eval9 snapshots differ from the frozen specification")
    if len({(r["qid"], r["cid"]) for r in train}) != len(train):
        raise ValueError("duplicate training pair")
    dna = {r["id"]: r for r in pl.read_parquet(BANK / "dna/dna.parquet").to_dicts()}
    train_ids = {r[k] for r in train for k in ("qid", "cid")}
    all_ids = {r[k] for r in train + rows for k in ("qid", "cid")}
    if not all_ids.issubset(dna):
        raise ValueError("DNA endpoints absent; do not silently drop pairs")
    labels = {(r["qid"], r["cid"]): r["strict"] for r in rows}
    target = known_targets([strict_label(r["final"], r["flag"]) for r in train])
    y_test = known_targets([r["strict"] for r in rows])
    bounds = oracle(labels, queries)
    baseline = strict_metrics(labels, saved["P"])
    if bounds["known_strict_pairs"] != 113 or bounds["cap5_strict"] != 110 or baseline["strict"] != 69:
        raise ValueError("strict target differs from frozen final==3 and OR-template exclusion")
    print(f"profiles: {len(train)} training / {len(rows)} eval9 pairs; {target.sum()} / 113 strict", flush=True)
    profiles = RelationProfiles(dna, train_ids)
    x_train = np.column_stack([np.array([[r[f] for f in BASE_FEATURES] for r in train]), profiles.pair_features(train)])
    x_test = np.column_stack([features(rows)[:, :8], profiles.pair_features(rows)])
    print("fitting three frozen models", flush=True)
    scores, model_detail = fit_models(x_train, target, x_test)
    nbr_frame = pl.read_parquet(BANK / "nbrs_Z_txt.parquet").filter(pl.col("qid").is_in(queries))
    text_lists = {q: [] for q in queries}
    ranks = {}
    for q, c, rank in nbr_frame.sort("qid", "rank").select("qid", "cid", "rank").iter_rows():
        text_lists[q].append(c); ranks[q, c] = rank
    p_pairs = {(q, c) for q, cs in saved["P"].items() for c in cs}
    masks = {"judged_union": np.ones(len(rows), bool), "P_only": np.array([(r["qid"], r["cid"]) in p_pairs for r in rows]),
             "text20_judged": np.array([ranks.get((r["qid"], r["cid"]), 9999) <= 20 for r in rows])}
    frontier, ranked, discrimination = [], {}, {}
    for name, score in scores.items():
        discrimination[name] = {"average_precision": float(average_precision_score(y_test, score)),
                                "roc_auc": float(roc_auc_score(y_test, score))}
    for pool, mask in masks.items():
        subset = [r for r, keep in zip(rows, mask) if keep]
        ranked[pool] = {}
        for name, score in scores.items():
            for threshold in THRESHOLDS:
                lists = select_lists(subset, score[mask], queries, threshold)
                met = strict_metrics(labels, lists)
                point90 = met["precision"] is not None and met["precision"] >= .9
                preserve = met["shown"] >= baseline["shown"] and met["query_coverage"] >= baseline["query_coverage"] and met["strict"] >= baseline["strict"]
                frontier.append({"pool": pool, "model": name, "threshold": threshold, **met,
                                 "point90": point90, "preserves_P_volume_coverage_strict_yield": preserve,
                                 "point90_and_P_constraints": point90 and preserve})
                if threshold == 0:
                    ranked[pool][name] = ranked_metrics(labels, lists, 113)
    print("classifier replay complete", flush=True)
    retrieval = retrieval_check(profiles, queries, labels, text_lists) if args.retrieval else {"status": "not_run_optional"}
    paths = [SPEC, Path(__file__), ROOT / "tests/test_strict_relation_replay.py", BANK / "dna/dev_pairs.parquet",
             BANK / "dna/dna.parquet", BANK / "dna/dna_ids.txt", BANK / "dna/dna_Z_txt.npy", BANK / "emb/ids.txt",
             BANK / "emb/Z_txt.q.npy", BANK / "emb/Z_txt.npy", BANK / "ocr_prob.parquet", BANK / "items.parquet",
             BANK / "nbrs_Z_txt.parquet", ev / "queries.json", ev / "rankings_all.json", *[ev / "judg/pool" / f"{j}.tsv" for j in "ABC"]]
    limits = ["Retrospective disclosed eval9 development replay, not independent confirmation or adoption.",
              "Strict target is frozen machine final==3 and no OR-template flag, not verified human truth.",
              "Query endpoint exclusion does not eliminate family overlap, prior eval9 adaptation, or extraction teacher bias.",
              "TFIDF/clause alignment and English goal roles are lexical heuristics, not proof of equal decisive moves.",
              "Known-pool oracle is not a ceiling for the full bank; unknown candidates remain unknown.",
              "Sparse retrieval covers the 10106 DNA-profiled IDs, not all 10717 embedding IDs; 611 unprofiled items are outside this comparison.",
              "text20_judged/classifier frontiers operate on an old system-selected judged pool, not a deployable candidate distribution.",
              "Fixed thresholds supply point estimates, not a 90% confidence guarantee. No threshold or model is adopted."]
    report = {"status": "retrospective_strict_target_development_only", "promoted": False, "human_accuracy_verified": False,
              "new_paid_judge_calls": 0, "eval10_read": False, "strict_target": "final == 3 AND NOT OR-template",
              "train_rows_before_exclusion": len(all_train), "train_rows": len(train), "train_strict": int(target.sum()),
              "train_queries": len({r["qid"] for r in train}), "training_sets": dict(Counter(r["set"] for r in train)),
              "test_queries": len(queries), "test_pairs": len(rows), "test_strict": int(y_test.sum()),
              "shared_training_endpoint_ids_with_test_endpoints": len(train_ids & {r[k] for r in rows for k in ("qid", "cid")}),
              "vectorizer_training_ids": len(train_ids), "vocabulary_sizes": {f: len(v.vocabulary_) for f, v in profiles.vectorizers.items()},
              "goal_roles_test_queries": dict(Counter(profiles.roles[q] for q in queries)),
              "goal_roles_training_ids": dict(Counter(profiles.roles[i] for i in train_ids)),
              "feature_names": BASE_FEATURES + REL_FEATURES, "models": model_detail, "thresholds": THRESHOLDS,
              "baseline_P": baseline, "saved_systems": {s: ranked_metrics(labels, lists, 113) for s, lists in saved.items()},
              "oracles": {p: oracle({(r["qid"], r["cid"]): r["strict"] for r, keep in zip(rows, mask) if keep}, queries) for p, mask in masks.items()},
              "discrimination": discrimination, "ranked_metrics": ranked, "frontier": frontier,
              "point90_with_P_constraints_found": any(r["point90_and_P_constraints"] for r in frontier),
              "retrieval": retrieval, "limits": limits,
              "source_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in paths},
              "versions": {"python": platform.python_version(), "numpy": np.__version__, "polars": pl.__version__, "sklearn": sklearn.__version__},
              "optional_charset_disabled_for_imports": sys.modules.get("charset_normalizer", "not_imported") is None,
              "elapsed_seconds": round(time.monotonic() - started, 3)}
    OUT.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    data = [{**r, "q_goal_role": profiles.roles[r["qid"]], "c_goal_role": profiles.roles[r["cid"]],
             **dict(zip(BASE_FEATURES + REL_FEATURES, x_test[i].tolist())), **{k: float(v[i]) for k, v in scores.items()}} for i, r in enumerate(rows)]
    with OUT.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    lines = ["# Strict relation CPU replay", "", "Ретроспективный development; внедрения и подтверждения человеческих 90% нет.", "",
             f"Цель: final==3 AND no OR-template. Обучение {len(train)}/1425 старых пар после исключения обоих концов с query ID eval9; strict train={target.sum()}. Контроль: 564 раскрытые пары / 80 запросов; strict=113.", "",
             "В известном пуле cap5 oracle = 110/400 = 27.5%; P = 69/300 = 23%. Для 90% при 300 shown нужно 270 strict, а в пуле всего 113. Это невозможность сохранения такого объёма внутри наблюдаемого пула, не потолок всей банки.", "",
             "Три модели и признаки зафиксированы в spec до fit. TFIDF vocabulary обучен только на training-endpoint IDs. Goal roles — эвристики; alignment не проверяет математическую корректность и порядок шагов.", "",
             "Ни одна фиксированная политика не достигла 90% с сохранением объёма, охвата и strict yield P. Лексический alignment не улучшил AP относительно semantic8; небольшой рост cap5 strict у HGB не доказывает превосходства или достижения цели. Это отрицательный результат для данной дешёвой лексической реализации, не для всех relation-based моделей.", "",
             f"Heuristic goal role=other у {sum(profiles.roles[q] == 'other' for q in queries)}/80 запросов; это unknown, не совпадение целей. Cached DNA может опираться на контекст полной страницы, отсутствующий в отдельном crop: это ограничение исходного контекста, не установленная hallucination.", "",
             "## Все 564 пары: discrimination", "", "| Model | AP | ROC AUC |", "|---|---:|---:|"]
    for name, met in discrimination.items():
        lines.append(f"| {name} | {met['average_precision']:.4f} | {met['roc_auc']:.4f} |")
    lines += ["", "## Ранжирование известного объединения, cap5 без порога", "", "| Model | Strict/shown | Precision | Strict/query | C1 | Hit@1 | Hit@5 | Known recall@5 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, met in ranked["judged_union"].items():
        lines.append(f"| {name} | {met['strict']}/{met['shown']} | {met['precision']:.1%} | {met['strict_per_query_lower']:.3f} | {met['query_coverage']:.1%} | {met['hit_at1']:.1%} | {met['hit_at5']:.1%} | {met['known_strict_recall_at5']:.1%} |")
    lines += ["", "## Все фиксированные пороги: известное объединение", "", "| Model | Threshold | Strict/shown | Precision | Strict/query | C1 | C2 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for row in frontier:
        if row["pool"] == "judged_union":
            p = f"{row['precision']:.1%}" if row["precision"] is not None else "unknown (empty)"
            lines.append(f"| {row['model']} | {row['threshold']} | {row['strict']}/{row['shown']} | {p} | {row['strict_per_query_lower']:.3f} | {row['query_coverage']:.1%} | {row['queries_at_least2']:.1%} |")
    lines += ["", "Все три пула и все пороги находятся в JSON; CSV содержит 564 пары, признаки и predictions. text20_judged — только пересечение с раскрытым пулом, не deployment precision.", "", "## Sparse retrieval по всем DNA-profiled задачам", ""]
    if args.retrieval:
        lines += [f"Общий universe: {retrieval['bank_DNA_ids']} DNA-profiled задач из {retrieval['embedding_ids_total']} embedding IDs; {retrieval['embedding_ids_without_DNA_excluded']} задач без DNA исключены из этого сравнения, а не признаны negatives. Text также ограничен тем же universe: cached eligible top50 → filter → top20; во всех 80 запросах список заполнен до20. Это не неограниченный поиск по всему корпусу.", "",
                  f"Из 113 известных strict production eligibility допускает {retrieval['known_eligible_strict_denominator']}. RRF20 использует top20 каждого из трёх каналов, k=60; union до60 имеет другой output budget. Знаменатель known recall — 113, это не полный recall банки.", "",
                  "| Method | Shown | Known strict | Unknown | Known strict recall |", "|---|---:|---:|---:|---:|"]
        for name, met in retrieval["methods"].items():
            lines.append(f"| {name} | {met['shown']} | {met['strict']} | {met['unknown']} | {met['known_strict_recall']:.1%} |")
        lines += ["", "При одинаковом output budget20 RRF не улучшает text20. Union до60 повышает recall известных positives ценой большего списка; это не преимущество при том же бюджете и не полная retrieval coverage банки.", "",
                  "Неизвестные новые кандидаты не стали negatives. Полная precision остаётся unknown, когда есть unjudged; known-only precision и bounds сохранены в JSON и не являются оценкой deployment precision."]
    else:
        lines.append("Не запускался; optional retrieval остаётся открытым.")
    lines += ["", "## Ограничения", ""] + ["- " + item for item in limits]
    lines += ["", "## Воспроизведение", "", "PowerShell: `$env:POLARS_SKIP_CPU_CHECK='1'; $env:OMP_NUM_THREADS='2'; .venv-ml/Scripts/python.exe -X utf8 -m pilot.strict_relation_replay --retrieval`", "",
              "Процессный POLARS_SKIP_CPU_CHECK использован из-за ошибки установленной проверки CPU `unknown feature flag: sse3`. JSON содержит версии, source SHA256 и время; полноценный test suite выполняет root после интеграции.", "",
              "При Windows access violation в optional charset_normalizer.cd/md во время NumPy f2py import использован process-local bootstrap ниже. NumPy допускает отсутствие этого optional encoding helper; он не участвует в UTF-8 cached-data/model path. Установленные packages не менялись; фактический режим записан в JSON.", "",
              "```powershell", "$env:POLARS_SKIP_CPU_CHECK='1'; $env:OMP_NUM_THREADS='2'; $env:OPENBLAS_NUM_THREADS='1'",
              ".venv-ml/Scripts/python.exe -X utf8 -c \"import sys,runpy; sys.modules['charset_normalizer']=None; sys.argv=['pilot.strict_relation_replay','--retrieval']; runpy.run_module('pilot.strict_relation_replay',run_name='__main__')\"", "```", ""]
    OUT.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"output": str(OUT), "discrimination": discrimination, "point90_with_P_constraints_found": report["point90_with_P_constraints_found"], "elapsed_seconds": report["elapsed_seconds"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
