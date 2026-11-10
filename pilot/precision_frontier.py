"""Old-pool precision/coverage replay, never an adoption or fresh eval10 test.

python -m pilot.precision_frontier
Fits on old eval--eval4 judge labels; scores used eval9 with fixed variants.
No API, GPU, production writes or full-bank embedding copies.
"""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

from pilot.backfill_diagnostics import judge_rows
from pilot.gold_packets import pair_id

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "data/bank"
OUT = ROOT / "results/pilot/precision_frontier"
BASE_FEATURES = ["move", "intent", "plan", "surface", "z", "jac", "same_ans", "ddiff"]
THRESHOLDS = (0., .3, .5, .7, .8, .9, .95, .98)


def oracle_bounds(rows: list[dict], queries: list[str]) -> dict:
    good = Counter(r["qid"] for r in rows if r["good"])
    capped = sum(min(5, good[q]) for q in queries)
    return {"scope": "known_judged_pool_only", "known_good": sum(good.values()), "oracle_good_at5": capped,
            "oracle_fixed_p5": capped / (5 * len(queries)), "queries_with_no_known_good": sum(not good[q] for q in queries),
            "queries_with_at_least5_known_good": sum(good[q] >= 5 for q in queries),
            "known_good_per_query_histogram": dict(sorted(Counter(good[q] for q in queries).items()))}


def residual_cosine(mq, mc, sq, sc) -> np.ndarray:
    """Remove each item's surface direction; zero residual is unknown, not similar."""
    def residual(m, s):
        s2 = np.einsum("ij,ij->i", s, s)
        alpha = np.divide(np.einsum("ij,ij->i", m, s), s2, out=np.zeros_like(s2), where=s2 > 1e-12)
        return m - alpha[:, None] * s
    rq, rc = residual(mq, sq), residual(mc, sc)
    denom = np.linalg.norm(rq, axis=1) * np.linalg.norm(rc, axis=1)
    return np.divide(np.einsum("ij,ij->i", rq, rc), denom, out=np.full(len(rq), np.nan), where=denom > 1e-10)


def select_lists(rows: list[dict], scores: np.ndarray, queries: list[str], threshold: float) -> dict:
    out = {q: [] for q in queries}
    for i in sorted(range(len(rows)), key=lambda i: (-float(scores[i]), rows[i]["cid"])):
        q = rows[i]["qid"]
        if scores[i] >= threshold and len(out[q]) < 5:
            out[q].append(rows[i]["cid"])
    return out


def pooled_metrics(rows: list[dict], lists: dict) -> dict:
    lookup = {(r["qid"], r["cid"]): r for r in rows}
    selected = [lookup[q, c] for q, cs in lists.items() for c in cs]
    good = sum(r["good"] for r in selected)
    n, nq = len(selected), len(lists)
    strict_known = n > 0 and all("final" in r for r in selected)
    strict25 = sum(r["final"] >= 2.5 and not r.get("template", False) for r in selected) if strict_known else None
    strict3 = sum(r["final"] == 3 and not r.get("template", False) for r in selected) if strict_known else None
    return {"shown": n, "good": good, "good_share": good / n if n else None,
            "good_final_ge2_5": strict25, "good_share_final_ge2_5": strict25 / n if strict_known else None,
            "good_final_eq3": strict3, "good_share_final_eq3": strict3 / n if strict_known else None,
            "good_per_query": good / nq, "fixed_p5": good / (5 * nq),
            "query_coverage": sum(bool(cs) for cs in lists.values()) / nq,
            "queries_with_at_least2": sum(len(cs) >= 2 for cs in lists.values()) / nq,
            "template": sum(r.get("template", False) for r in selected),
            "wrong": sum(not r["good"] and not r.get("template", False) for r in selected)}


def features(rows: list[dict]) -> np.ndarray:
    """Match the existing DNA feature definitions, loading only required mmap rows."""
    from bank.dna import norm_answer
    from pilot.fix_probe import grams, jac
    ids = (BANK / "dna/dna_ids.txt").read_text(encoding="utf-8").split()
    pos = {i: k for k, i in enumerate(ids)}
    E = np.load(BANK / "dna/dna_Z_txt.npy", mmap_mode="r")
    q, c = [r["qid"] for r in rows], [r["cid"] for r in rows]
    eq, ec = {}, {}
    for f in ("intent", "move", "plan", "surface"):
        eq[f] = E[[pos[f"{i}|{f}"] for i in q]].astype(float)
        ec[f] = E[[pos[f"{i}|{f}"] for i in c]].astype(float)
    zi = (BANK / "emb/ids.txt").read_text(encoding="utf-8").split()
    zp = {i: k for k, i in enumerate(zi)}
    zq = np.load(BANK / "emb/Z_txt.q.npy", mmap_mode="r")[[zp[i] for i in q]]
    zc = np.load(BANK / "emb/Z_txt.npy", mmap_mode="r")[[zp[i] for i in c]]
    dna = {r["id"]: r for r in pl.read_parquet(BANK / "dna/dna.parquet").to_dicts()}
    text = dict(pl.read_parquet(BANK / "ocr_prob.parquet").select("id", "text").iter_rows())
    wanted = set(q + c)
    gs = {i: grams(text.get(i) or "") for i in wanted}
    ans = {i: norm_answer(dna[i]["answer"]) for i in wanted}
    cols = {f: np.einsum("ij,ij->i", eq[f], ec[f]) for f in eq}
    cols.update({"z": np.einsum("ij,ij->i", zq, zc),
                 "jac": [jac(gs[a], gs[b]) for a, b in zip(q, c)],
                 "same_ans": [float(bool(ans[a]) and ans[a] == ans[b]) for a, b in zip(q, c)],
                 "ddiff": [abs(dna[a]["difficulty"] - dna[b]["difficulty"]) for a, b in zip(q, c)]})
    X = np.column_stack([cols[f] for f in BASE_FEATURES])
    return np.column_stack([X, residual_cosine(eq["move"], ec["move"], eq["surface"], ec["surface"]),
                            residual_cosine(eq["intent"], ec["intent"], eq["surface"], ec["surface"])])


def fit_scores(X_train, train, X_test) -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    relevant = np.array([r["final"] >= 2 for r in train])
    good = np.array([r["final"] >= 2 and not r["flag"] for r in train])
    def model(kind):
        if kind == "logit":
            return make_pipeline(SimpleImputer(add_indicator=True), StandardScaler(), LogisticRegression(C=.1, max_iter=2000))
        return HistGradientBoostingClassifier(max_iter=100, learning_rate=.05, max_leaf_nodes=7,
                                             min_samples_leaf=25, l2_regularization=5, random_state=17)
    result = {}
    for n_features, suffix in ((8, "base"), (10, "residual")):
        X, T = X_train[:, :n_features], X_test[:, :n_features]
        if n_features == 8:
            m = model("logit").fit(X, good)
            result["binary_logit_base"] = m.predict_proba(T)[:, 1]
        for kind in ("logit", "hgb"):
            rel = model(kind).fit(X, relevant)
            no_clone = model(kind).fit(X[relevant], good[relevant])
            result[f"factor_{kind}_{suffix}"] = rel.predict_proba(T)[:, 1] * no_clone.predict_proba(T)[:, 1]
    return result


def main() -> None:
    ev = BANK / "eval9"
    lists = json.loads((ev / "rankings_all.json").read_text(encoding="utf-8"))
    queries = json.loads((ev / "queries.json").read_text(encoding="utf-8"))["queries"]
    pairs = sorted({(pair_id(q, c), q, c) for ls in lists.values() for q, cs in ls.items() for c in cs})
    judged = judge_rows(ev / "judg/pool", pairs)
    rows = [{"qid": q, "cid": c, "good": r["category"] == "good", "template": r["category"] == "template",
             "final": r["final"], "pair_id": r["pair_id"]} for (q, c), r in sorted(judged.items())]
    if len(rows) != 564 or len(queries) != 80:
        raise ValueError("different eval9 snapshot")
    train_all = pl.read_parquet(BANK / "dna/dev_pairs.parquet").to_dicts()
    qset = set(queries)
    train = [r for r in train_all if r["qid"] not in qset and r["cid"] not in qset]
    keys = {(r["qid"], r["cid"]) for r in train}
    if len(keys) != len(train):
        raise ValueError("duplicate training pair")
    ids = set(pl.read_parquet(BANK / "dna/dna.parquet")["id"].to_list())
    if any(r["qid"] not in ids or r["cid"] not in ids for r in train + rows):
        raise ValueError("missing DNA record: do not silently drop test candidates")
    print("extracting", len(train), "training and", len(rows), "test pair features", flush=True)
    X = features(train + rows)
    X_train, X_test = X[:len(train)], X[len(train):]
    original = np.array([[r[f] for f in BASE_FEATURES] for r in train])
    error = np.nanmax(np.abs(X_train[:, :8] - original), axis=0)
    if np.max(error) > 2e-5:
        raise ValueError(f"existing feature definitions differ: {dict(zip(BASE_FEATURES, error))}")
    scores = fit_scores(X_train, train, X_test)
    print("fitted fixed models", list(scores), flush=True)
    base = pooled_metrics(rows, lists["P"])
    p_pairs = {(q, c) for q, cs in lists["P"].items() for c in cs}
    nbr = {(q, c): r for q, c, r in pl.read_parquet(BANK / "nbrs_Z_txt.parquet").filter(pl.col("qid").is_in(queries)).select("qid", "cid", "rank").iter_rows()}
    masks = {"judged_union": np.ones(len(rows), bool), "P_only": np.array([(r["qid"], r["cid"]) in p_pairs for r in rows]),
             "text20_judged": np.array([nbr.get((r["qid"], r["cid"]), 9999) <= 20 for r in rows])}
    variants = []
    for pool, mask in masks.items():
        selected_rows = [r for r, keep in zip(rows, mask) if keep]
        for name, score in scores.items():
            for threshold in THRESHOLDS:
                ranked = select_lists(selected_rows, score[mask], queries, threshold)
                met = pooled_metrics(rows, ranked)
                coverage_ok = met["shown"] >= base["shown"] and met["query_coverage"] >= base["query_coverage"] and met["good_per_query"] >= base["good_per_query"]
                point90 = met["good_share"] is not None and met["good_share"] >= .9
                variants.append({"pool": pool, "model": name, "threshold": threshold, **met,
                                 "point90": point90, "preserves_baseline_volume_coverage_yield": coverage_ok,
                                 "point90_and_coverage": point90 and coverage_ok, "fixed_p5_ge90": met["fixed_p5"] >= .9})
    source_paths = [BANK / "dna/dev_pairs.parquet", BANK / "dna/dna.parquet", BANK / "dna/dna_ids.txt", BANK / "dna/dna_Z_txt.npy",
                    BANK / "emb/ids.txt", BANK / "emb/Z_txt.q.npy", BANK / "emb/Z_txt.npy", BANK / "ocr_prob.parquet",
                    BANK / "nbrs_Z_txt.parquet", ev / "queries.json", ev / "rankings_all.json", *[ev / "judg/pool" / f"{j}.tsv" for j in "ABC"]]
    def sha(path):
        h = hashlib.sha256()
        with path.open("rb") as f:
            while chunk := f.read(4 << 20):
                h.update(chunk)
        return h.hexdigest()
    oracle = oracle_bounds(rows, queries)
    report = {"status": "retrospective_development_replay_not_fresh_test", "promoted": False, "human_accuracy_verified": False,
              "new_paid_judge_calls": 0, "train_rows": len(train), "train_rows_before_query_id_exclusion": len(train_all),
              "train_queries": len({r["qid"] for r in train}), "test_queries": len(queries), "test_pairs": len(rows),
              "training_source_sets": dict(Counter(r["set"] for r in train)), "feature_reproduction_max_abs_error": dict(zip(BASE_FEATURES, error.tolist())),
              "fixed_models": list(scores), "thresholds": THRESHOLDS, "baseline_P": base,
              "saved_system_baselines": {s: pooled_metrics(rows, ls) for s, ls in lists.items()},
              "oracles": {p: oracle_bounds([r for r, keep in zip(rows, mask) if keep], queries) for p, mask in masks.items()},
              "oracles_final_eq3": {p: oracle_bounds([r | {"good": r["final"] == 3 and not r["template"]} for r, keep in zip(rows, mask) if keep], queries) for p, mask in masks.items()},
              "precision_repair_arithmetic": {"P_bad": base["shown"] - base["good"],
                    "remove_at_least_bad_if_keep_all_P_good": math.ceil(base["shown"] - base["good"] / .9),
                    "extra_good_needed_at_same_300_volume": math.ceil(.9 * base["shown"]) - base["good"],
                    "best_possible_share_if_preserve_P_and_fill_every_slot_perfectly": (base["good"] + 5 * len(queries) - base["shown"]) / (5 * len(queries))},
              "point90_with_baseline_coverage_found": any(v["point90_and_coverage"] for v in variants),
              "fixed_p5_ge90_found": any(v["fixed_p5_ge90"] for v in variants), "variants": variants,
              "source_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in source_paths},
              "limits": ["Eval9 was already used; replay is exploratory, not prospective independent confirmation.",
                         "The finite judged pool is selected by old systems; its oracle is not a bank-wide upper bound.",
                         "All labels are automatic Claude-family protocol labels, not verified human utility.",
                         "Production-derived weak-label features can encode teacher preferences; new heads use old judge labels only.",
                         "Residual projection removes one surface-vector direction per item, not guaranteed nuisance information or LEACE.",
                         "No confidence guarantee from fixed thresholds or 90% point estimates; no threshold is adopted."]}
    OUT.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with OUT.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as f:
        data = [{**r, **{k: float(s[i]) for k, s in scores.items()}} for i, r in enumerate(rows)]
        writer = csv.DictWriter(f, fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    best_full = sorted((v for v in variants if v["preserves_baseline_volume_coverage_yield"]), key=lambda v: v["good_share"], reverse=True)
    high90 = sorted((v for v in variants if v["point90"]), key=lambda v: v["shown"], reverse=True)
    md = ["# Первая проверка пути к 90%", "", "Ретроспективный development replay. Человеческая точность не подтверждена; внедрения нет.", "",
          f'Обучение: {len(train)} пар старых eval–eval4; запросы eval9 исключены и из query, и из candidate обучающих пар. Оценка: 564 уже использованные пары, 80 запросов eval9. Сетка и варианты заданы в research/2026-11-04-experiment-brief.md до запуска моделей.', "",
          f'P: {base["good"]}/{base["shown"]} = {base["good_share"]:.1%}; на все пять мест — {base["fixed_p5"]:.1%}; охват запросов {base["query_coverage"]:.1%}.', "",
          f'Чувствительность определения: без шаблонов при final >= 2.5 в P {base["good_final_ge2_5"]}/{base["shown"]} = {base["good_share_final_ge2_5"]:.1%}; без шаблонов при final = 3 — {base["good_final_eq3"]}/{base["shown"]} = {base["good_share_final_eq3"]:.1%}. В исходной шкале grade 2 допускает ту же цель с другим приёмом; grade 3 требует ту же цель и решающий приём. Поэтому 90% при пороге 2 само по себе не подтвердит 90% строгого совпадения стратегии. Первая волна обучалась на широком пороге 2; строгие значения ниже являются отдельной диагностикой, а не новой целью обучения.', "",
          "## Ограничения, которые метод обязан преодолеть", "",
          f'В оценённом объединении известно {oracle["known_good"]} good; с лимитом 5 можно показать не более {oracle["oracle_good_at5"]} = {oracle["oracle_fixed_p5"]:.1%} всех мест. Это ограничение только наблюдаемого неполного пула, не всего банка.', "",
          "Сохранение всех 87 неверных/шаблонных результатов P и идеальное заполнение остальных 100 мест даёт максимум 313/400 = 78.25%. Следовательно, дополнения недостаточно: нужны исправления допуска. При сохранении 300 результатов для 90% нужно 270 good — на 57 больше текущих 213. Если только фильтровать и сохранить все 213 good, нужно убрать минимум 64 из 87 остальных результатов.", "",
          "## Результаты фиксированных моделей", "",
          "Точность ниже — доля good по замороженному машинному протоколу. Значение 90% без сохранения объёма, охвата и числа полезных задач не выполняет рабочую цель.", "",
          "Пул text20_judged содержит только пересечение текстового top-20 с уже оценёнными 564 парами. Остальные кандидаты реального top-20 имеют неизвестные метки и здесь не моделируются. Поэтому строка 226/309 — диагностика на выбранном пуле, а не оценка точности при внедрении и не подтверждение превосходства над P.", "",
          "| Пул | Модель | Порог | Показано | Good | Доля good | Good/запрос | Охват | Сохранены объём/охват/полезные |",
          "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    displayed = best_full[:8] + [v for v in high90[:5] if v not in best_full[:8]]
    if not displayed:
        displayed = sorted(variants, key=lambda v: (v["shown"] >= 250, v["good_share"] or 0), reverse=True)[:8]
    for v in displayed:
        md.append(f'| {v["pool"]} | {v["model"]} | {v["threshold"]:.2f} | {v["shown"]} | {v["good"]} | {v["good_share"]:.1%} | {v["good_per_query"]:.2f} | {v["query_coverage"]:.1%} | {"да" if v["preserves_baseline_volume_coverage_yield"] else "нет"} |')
    md += ["", f'90% с сохранением условий найдено: {report["point90_with_baseline_coverage_found"]}. 90% всех пяти мест найдено: {report["fixed_p5_ge90_found"]}. Это результаты только этой первой волны, не доказательство невозможности цели.', "",
           "## Интерпретация", "", "Отдельные головы — проверка факторизации цели; ортогональный остаток — проверка простой идеи удаления поверхности. Их результат следует оценивать по сохранению полезной выдачи, а не максимальному проценту на нескольких парах. Полный JSON хранит все 120 комбинаций пула, модели и порога, ограничения и хеши входов. CSV содержит прогнозы всех пяти моделей для 564 пар.", "",
           "Для следующей волны приоритет — типизированное свидетельство переноса решающего перехода и отдельное свидетельство шаблона. Признаки intent/move/plan/surface уже существуют; новые названия полей сами по себе не решают проблему. Необходима проверяемая связь между предпосылками, действием и эффектом решения.", "",
           "Новые платные судьи и GPU не использованы; production и исходные оценки не изменены. eval10 не читался.", ""]
    OUT.with_suffix(".md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps({"baseline": base, "oracle": oracle, "best_coverage": best_full[:3], "largest_point90": high90[:3]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
