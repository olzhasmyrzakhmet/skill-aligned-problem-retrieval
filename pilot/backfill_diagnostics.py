"""Post-hoc eval9 H-addition diagnosis; cached inputs only, no model calls.

Run: python -m pilot.backfill_diagnostics
All filtered variants reuse eval9 labels: none is an independent test or adoption.
"""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import polars as pl

from bank.eval import final_grade
from pilot.gold_packets import pair_id
from pilot.metrics import graded_ndcg_at_k

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "data/bank"
OUT = ROOT / "results/pilot/backfill_diagnostics"


def additions(base: dict, extended: dict) -> list[tuple[str, str]]:
    if set(base) != set(extended):
        raise ValueError("query sets differ")
    result = []
    for q, original in base.items():
        ranked = extended[q]
        if len(set(ranked)) != len(ranked) or len(ranked) > 5:
            raise ValueError(f"duplicate candidate or oversized list: {q}")
        if ranked[:len(original)] != original:
            raise ValueError(f"production prefix changed: {q}")
        result.extend((q, c) for c in ranked[len(original):])
    return result


def judge_rows(folder: Path, pairs: list[tuple[str, str, str]]) -> dict:
    raw = {}
    for judge in "ABC":
        rows = {}
        path = folder / f"{judge}.tsv"
        for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
            fields = line.split("\t", 4)
            if len(fields) != 5 or fields[1] not in "0123" or len(fields[1]) != 1 or fields[2] not in ("0", "1") or fields[3] not in ("0", "1"):
                raise ValueError(f"invalid judge row: {judge}")
            if fields[0] in rows:
                raise ValueError(f"duplicate judge row: {judge}/{fields[0]}")
            rows[fields[0]] = fields
        raw[judge] = rows
    result = {}
    for pid, q, c in pairs:
        if pid not in raw["A"] or pid not in raw["B"]:
            raise ValueError(f"missing judge row: {pid}")
        a, b = raw["A"][pid], raw["B"][pid]
        third = int(raw["C"][pid][1]) if pid in raw["C"] else None
        final = final_grade(int(a[1]), int(b[1]), third)
        flagged = a[2] == "1" or b[2] == "1" or a[3] == "1" or b[3] == "1"
        result[(q, c)] = {
            "pair_id": pid, "final": final, "grade_A": int(a[1]), "grade_B": int(b[1]), "grade_C": third,
            "iso_A": a[2] == "1", "iso_B": b[2] == "1", "copy_A": a[3] == "1", "copy_B": b[3] == "1",
            "reason_A": a[4], "reason_B": b[4],
            "category": "template" if flagged else ("good" if final >= 2 else "wrong"),
            "gain": 0.0 if flagged else final,
        }
    return result


def summarise(lists: dict, judgments: dict) -> dict:
    counts = Counter(judgments[(q, c)]["category"] for q, cs in lists.items() for c in cs)
    pool = defaultdict(list)
    for (q, _), row in judgments.items():
        pool[q].append(row["gain"])
    ndcg = [graded_ndcg_at_k([judgments[(q, c)]["gain"] for c in cs], pool[q]) for q, cs in lists.items()]
    shown = sum(counts.values())
    return {"shown": shown, **{k: counts[k] for k in ("good", "template", "wrong")},
            "good_share": counts["good"] / shown if shown else None,
            "good_per_query": counts["good"] / len(lists), "empty_queries": sum(not cs for cs in lists.values()),
            "ndcg": sum(ndcg) / len(ndcg)}


def main() -> None:
    ev = BANK / "eval9"
    sources = [ev / "rankings_all.json", ev / "queries.json", *[ev / "judg/pool" / f"{j}.tsv" for j in "ABC"],
               BANK / "rerank_final.parquet", BANK / "rerank_dt.parquet", BANK / "nbrs_Z_txt.parquet",
               BANK / "dna/dna.parquet", BANK / "figures.parquet", BANK / "items.parquet"]
    hashes = {str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    lists = json.loads(sources[0].read_text(encoding="utf-8"))
    qs = json.loads(sources[1].read_text(encoding="utf-8"))["queries"]
    if any(set(ls) != set(qs) for ls in lists.values()):
        raise ValueError("rankings must cover the saved query set")
    pairs = sorted({(pair_id(q, c), q, c) for ls in lists.values() for q, cs in ls.items() for c in cs})
    if len({pid for pid, _, _ in pairs}) != len(pairs):
        raise ValueError("pair-id collision")
    judged = judge_rows(ev / "judg/pool", pairs)
    added = additions(lists["P"], lists["H"])
    lookup = lambda name: {(r["qid"], r["cid"]): r for r in pl.read_parquet(BANK / name).filter(pl.col("qid").is_in(qs)).to_dicts()}
    prod, dt, nbr = lookup("rerank_final.parquet"), lookup("rerank_dt.parquet"), lookup("nbrs_Z_txt.parquet")
    dna = {r["id"]: r for r in pl.read_parquet(BANK / "dna/dna.parquet").to_dicts()}
    figures = dict(pl.read_parquet(BANK / "figures.parquet").select("id", "has_figure").iter_rows())
    items = {r["id"]: r for r in pl.read_parquet(BANK / "items.parquet").select("id", "minorUnit").to_dicts()}
    rows = []
    for q, c in added:
        p, d = prod.get((q, c)), dt.get((q, c), {})
        if p is None:
            status = "not_in_P_rerank_pool"
        elif p["template"]:
            status = "P_template_rejection"
        elif p["grade"] < 2:
            status = "P_low_grade_rejection"
        else:
            status = "P_qualified_below_display_cap"
        nq, nc = dna.get(q, {}), dna.get(c, {})
        rank = nbr.get((q, c), {}).get("rank")
        rows.append({"qid": q, "cid": c, **judged[(q, c)], "inside_text20": rank is not None and rank <= 20,
                     "text_rank_top50": rank, "P_status": status, "P_grade": p["grade"] if p else None,
                     "P_template": bool(p["template"]) if p else None,
                     "p_good": d.get("p_good"), "p_template": d.get("p_template"),
                     "q_answer_ok": nq.get("answer_ok"), "c_answer_ok": nc.get("answer_ok"),
                     "q_confidence": nq.get("confidence"), "c_confidence": nc.get("confidence"),
                     "q_has_figure": figures.get(q), "c_has_figure": figures.get(c),
                     "same_minor_unit": items[q]["minorUnit"] == items[c]["minorUnit"] if items[q]["minorUnit"] and items[c]["minorUnit"] else None,
                     "q_move": nq.get("move"), "c_move": nc.get("move")})
    counts = Counter(r["category"] for r in rows)
    if (len(qs), len(judged), len(rows), counts["good"], counts["template"], counts["wrong"]) != (80, 564, 63, 22, 4, 37):
        raise ValueError("eval9 snapshot no longer matches the completed experiment")
    groups = {}
    for feature in ("inside_text20", "P_status", "q_answer_ok", "c_answer_ok", "q_has_figure", "c_has_figure", "same_minor_unit"):
        groups[feature] = {}
        for value in sorted({r[feature] for r in rows}, key=str):
            subset = [r for r in rows if r[feature] == value]
            cc = Counter(r["category"] for r in subset)
            groups[feature][str(value)] = {"n": len(subset), "queries": len({r["qid"] for r in subset}),
                                          **{k: cc[k] for k in ("good", "template", "wrong")}, "good_share": cc["good"] / len(subset)}
    filters = {"H": lambda r: True, "outside_text20": lambda r: not r["inside_text20"],
               "inside_text20": lambda r: r["inside_text20"],
               "respect_P_rejections": lambda r: r["P_status"] not in ("P_template_rejection", "P_low_grade_rejection"),
               "candidate_answer_checked_true": lambda r: r["c_answer_ok"] is True,
               "both_answers_checked_true": lambda r: r["q_answer_ok"] is True and r["c_answer_ok"] is True,
               "neither_answer_checked_false": lambda r: r["q_answer_ok"] is not False and r["c_answer_ok"] is not False,
               "query_no_figure": lambda r: r["q_has_figure"] is False}
    for threshold in (.5, .7, .8, .9):
        filters[f"p_good_ge_{threshold}"] = lambda r, t=threshold: r["p_good"] is not None and r["p_good"] >= t
    base = summarise(lists["P"], judged)
    variants = {"P": base | {"added": 0, "added_good": 0, "added_template": 0, "added_wrong": 0, "added_good_share": None}}
    for name, rule in filters.items():
        kept = {(r["qid"], r["cid"]) for r in rows if rule(r)}
        selected = {q: cs + [c for c in lists["H"][q][len(cs):] if (q, c) in kept] for q, cs in lists["P"].items()}
        cc = Counter(judged[p]["category"] for p in kept)
        variants[name] = summarise(selected, judged) | {"added": len(kept), "added_good": cc["good"], "added_template": cc["template"],
                                                        "added_wrong": cc["wrong"], "added_good_share": cc["good"] / len(kept) if kept else None}
    # With a fixed ideal pool and unchanged prefix, every appended nonnegative gain can only raise DCG.
    contribution = defaultdict(float)
    total_delta = 0.0
    for q in qs:
        pool_gains = [v["gain"] for (qq, _), v in judged.items() if qq == q]
        ideal = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(pool_gains, reverse=True)[:5]))
        for pos in range(len(lists["P"][q]), len(lists["H"][q])):
            row = judged[(q, lists["H"][q][pos])]
            delta = row["gain"] / math.log2(pos + 2) / ideal / len(qs) if ideal else 0
            contribution[row["category"]] += delta
            total_delta += delta
    if not math.isclose(total_delta, variants["H"]["ndcg"] - base["ndcg"], abs_tol=1e-12):
        raise ValueError("nDCG contribution accounting failed")
    floor = base["good_share"] - .03
    needed = math.ceil(floor * variants["H"]["shown"] - base["good"] - 1e-12)
    report = {"status": "post_hoc_development_only", "promoted": False, "new_judge_calls": 0, "query_count": len(qs),
              "judged_pairs": len(judged), "changed_queries": len({q for q, _ in added}), "prefix_preserved_queries": len(qs),
              "source_sha256": hashes, "groups": groups, "variants": variants,
              "addition_final_grade_histogram": {str(g): sum(r["final"] == g for r in rows) for g in sorted({r["final"] for r in rows})},
              "H_ndcg_gain_by_addition_category": {k: contribution[k] for k in ("good", "template", "wrong")},
              "precision_requirement": {"overall_good_share_floor": floor, "required_good_if_all_63_added": needed,
                                        "observed_good_added": counts["good"], "shortfall_good_if_all_added": needed - counts["good"]},
              "limitations": ["Same used eval9 queries and Claude-family labels; no human reference for these pairs.",
                              "Filters evaluated post hoc; no multiplicity correction, independent test, or adoption.",
                              "answer_ok is an answer-key match proxy, not verified solution correctness; null stays unknown.",
                              "Only saved H additions can be selected: no replacement candidates are simulated.",
                              "Rank missing from saved eligible top-50 implies outside top-20; DT z_rank is not text rank."]}
    OUT.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with OUT.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    md = ["# Дополнение выдачи: разбор 63 задач H на eval9", "", "Статус: исследовательский разбор после эксперимента. Внедрения нет; новых вызовов судей нет.", "",
          "80 запросов, 564 оценённые пары. Исходный список P сохранён префиксом во всех 80 запросах. H добавляет 63 задачи в 25 запросах: 22 полезные, 4 шаблона, 37 ошибок.", "",
          "Оценки принадлежат автоматическим судьям семейства Claude. Для этих 63 пар человеческая проверка ещё не выполнена.", "",
          "Это отдельный срез: только добавления H к коротким спискам P на eval9. Результат U с долями 0.667 вне текстового top-20 и 0.664 внутри получен на других 40 запросах eval7 и относится к другой выдаче. Эти наблюдения не объединяются в одну оценку. Дополнительный охват поиска и точность допуска кандидата измеряются отдельно.", "",
          "## Охват и точность", "", "Все варианты ниже получены на уже использованном eval9. Это описание возможных фильтров, без выбора победителя и без подтверждения на новых запросах.", "",
          "| Фильтр добавлений | Добавлено | Полезных среди добавлений | Точность добавлений | Полезных / показано всего | Доля полезных всего | nDCG@5 |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for name, v in variants.items():
        ap = f'{v["added_good_share"]:.1%}' if v["added_good_share"] is not None else "—"
        md.append(f'| {name} | {v["added"]} | {v["added_good"]} | {ap} | {v["good"]}/{v["shown"]} | {v["good_share"]:.1%} | {v["ndcg"]:.4f} |')
    md += ["", "## Откуда приходят добавления", ""]
    for feature, groups_ in groups.items():
        md += [f"### {feature}", "", "| Значение | Пар | Запросов | Полезные | Шаблоны | Ошибки |", "|---|---:|---:|---:|---:|---:|"]
        md += [f'| {value} | {v["n"]} | {v["queries"]} | {v["good"]} | {v["template"]} | {v["wrong"]} |' for value, v in groups_.items()]
        md.append("")
    md += ["## Почему рост nDCG не доказывает достаточную точность", "",
           "При неизменном префиксе P и общем идеальном списке добавление задачи с неотрицательным gain не может уменьшить DCG. Даже задача с оценкой 1 или 1.5, считающаяся нерелевантной при пороге 2, увеличивает nDCG. Поэтому для расширения выдачи нужна отдельная проверка точности добавлений.", "",
           "nDCG намеренно учитывает частичную релевантность; доля полезных использует отдельный порог final >= 2. Расхождение результатов связано с этими разными целями измерения. Название wrong здесь означает категорию замороженного протокола, а не установленную учителем непригодность задачи.", "",
           f'Из прироста nDCG {total_delta:.4f} полезные добавления дают {contribution["good"]:.4f}, ошибки с ненулевым gain — {contribution["wrong"]:.4f}, шаблоны — {contribution["template"]:.4f}.', "",
           f'Чтобы после добавления всех 63 задач доля полезных упала не более чем на 3 п.п. относительно P, требуется не менее {needed} полезных добавлений; наблюдаем 22. Целевая доля в общей выдаче: {floor:.1%}. Это арифметическое ограничение, не новая оценка качества.', "",
           "## Как использовать результат", "",
           "Сохранить P основным вариантом. Рассматривать расширение как отдельное решение о допуске кандидата: сначала проверить метод и отсутствие запрещённого шаблона, затем добавлять в выдачу. Согласовать с экспертом, какие ошибки здесь действительно ошибочны, а какие вызваны определением сходства. После фиксации этой границы проверить выбранное правило на новых запросах с человеческой разметкой.", "",
           "## Ограничения и воспроизводимость", "",
           "answer_ok означает совпадение извлечённого ответа с ключом и не доказывает корректность решения. Неизвестные значения не приравнены к ошибке. Группы малы, некоторые состоят из нескольких пар; причинность и переносимость фильтров не установлены. Пары одного запроса зависимы. Пропуск в сохранённом eligible top-50 означает только нахождение вне top-20.", "",
           "Все фильтры работают только с сохранёнными добавлениями H и не ищут замену отброшенным задачам. Нет новых расходов на судей и изменений production. JSON содержит SHA-256 всех входов, определения срезов и численные результаты; CSV — все 63 пары с признаками и исходными обоснованиями A/B.", "",
           "Команда: python -m pilot.backfill_diagnostics", ""]
    OUT.with_suffix(".md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps({"counts": dict(counts), "variants": variants, "ndcg_contributions": dict(contribution)}, indent=2))


if __name__ == "__main__":
    main()
