"""Post-hoc capacity audit of Claude's released F/eval11 result.

python -m pilot.filter_capacity_audit
Reads released labels and saved policy inputs; never runs judges or changes lists.
"""
from collections import Counter
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path

from pilot.strictqwen_report import frozen_label, pair_id, parse_json

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "data/bank/eval11"
OUT = ROOT / "results/pilot/filter_capacity_audit"


def judge_table(path):
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        fields = line.split("\t", 4)
        if len(fields) != 5 or fields[1] not in ("0", "1", "2", "3") or any(fields[i] not in ("0", "1") for i in (2, 3)):
            raise ValueError(f"invalid judge row: {path.name}")
        if fields[0] in result:
            raise ValueError(f"duplicate judge row: {path.name}")
        result[fields[0]] = fields
    return result


def main():
    import polars as pl
    query_path, rank_path = EV / "queries.json", EV / "rankings.json"
    qs = parse_json(query_path.read_text(encoding="utf-8"))["queries"]
    lists = parse_json(rank_path.read_text(encoding="utf-8"))
    if len(qs) != 80 or len(set(qs)) != 80 or any(set(v) != set(qs) for v in lists.values()):
        raise ValueError("released query snapshot mismatch")
    p, dt = lists["P"], lists["DT"]
    for system in (p, dt):
        if any(len(cs) > 5 or len(set(cs)) != len(cs) for cs in system.values()):
            raise ValueError("invalid saved list")
    judge_paths = [EV / "judg/pool" / f"{j}.tsv" for j in "ABC"]
    raw = {j: judge_table(path) for j, path in zip("ABC", judge_paths)}
    labels = {}
    for q in qs:
        for c in p[q]:
            pid = pair_id(q, c)
            if pid not in raw["A"] or pid not in raw["B"]:
                raise ValueError("unknown released pair judgment")
            a, b, third = raw["A"][pid], raw["B"][pid], raw["C"].get(pid)
            veto = any(row[i] == "1" for row in (a, b) for i in (2, 3))
            labels[q, c] = frozen_label(int(a[1]), int(b[1]), int(third[1]) if third else None, veto)
    prod_path = ROOT / "data/bank/rerank_final.parquet"
    grades = {(q, c): g for q, c, g in pl.read_parquet(prod_path).filter(pl.col("qid").is_in(qs)).select("qid", "cid", "grade").iter_rows()}
    if any((q, c) not in grades for q in qs for c in p[q]):
        raise ValueError("missing saved production grade")
    # The published F policy uses cached production grades, not new judge labels.
    f = {q: [c for c in p[q] if grades[q, c] == 3 or c in set(dt[q])] for q in qs}
    removed = {q: [c for c in p[q] if c not in set(f[q])] for q in qs}

    def category(q, c):
        row = labels[q, c]
        return "template" if row["template"] else ("good" if row["broad"] else "wrong")

    def stats(selected):
        counts = Counter(category(q, c) for q in qs for c in selected[q])
        n = sum(counts.values())
        return {"shown": n, **{k: counts[k] for k in ("good", "template", "wrong")},
                "precision_broad": counts["good"] / n if n else None,
                "strict": sum(labels[q, c]["strict"] for q in qs for c in selected[q]),
                "served_queries": sum(bool(selected[q]) for q in qs),
                "good_per_query": counts["good"] / len(qs)}

    summary = {"P": stats(p), "F": stats(f), "removed_P_minus_F": stats(removed)}
    published_path = ROOT / "results/pilot/consensus_filter_eval11.json"
    published = parse_json(published_path.read_text(encoding="utf-8"))
    for name in ("P", "F"):
        if summary[name]["shown"] != published[name]["shown"] or summary[name]["good"] != published[name]["good_count"]:
            raise ValueError("independent reconstruction disagrees with released report")
    assert (summary["P"]["good"], summary["P"]["template"], summary["P"]["wrong"]) == (243, 23, 75)
    assert (summary["F"]["good"], summary["F"]["template"], summary["F"]["wrong"]) == (130, 21, 13)
    oracle = {"F_delete_all_templates": stats({q: [c for c in f[q] if not labels[q, c]["template"]] for q in qs}),
              "F_keep_only_good": stats({q: [c for c in f[q] if labels[q, c]["broad"]] for q in qs}),
              "P_delete_all_templates": stats({q: [c for c in p[q] if not labels[q, c]["template"]] for q in qs})}
    n, g = summary["P"]["shown"], summary["P"]["good"]
    needed = (9 * n + 9) // 10  # ceil(0.9*n), exact integer arithmetic
    report = {"status": "posthoc_released_eval11_capacity_audit", "promoted": False,
              "label_source": "Claude automatic judgments, not human truth", "new_judge_calls": 0,
              "n_queries": len(qs), "summary": summary,
              "F_retains_P_templates": float(Fraction(summary["F"]["template"], summary["P"]["template"])),
              "F_retains_P_good": float(Fraction(summary["F"]["good"], g)),
              "oracle_deletion_only_not_a_detector": oracle,
              "P_volume_target": {"shown": n, "good_needed_for90": needed,
                   "minimum_additional_good_outside_judged_P": needed - g,
                   "scope": "optimistic necessary lower bound, retaining all current good; query/candidate constraints may require more"},
              "largest_filter_only_volume_if_all_P_good_retained_at90": (10 * g) // 9,
              "limits": ["F was fixed by Claude before fresh evaluation; this decomposition was written after release.",
                         "Oracle deletion uses known labels and is not an executable acceptance policy.",
                         "No bound here covers candidates outside the saved P list.",
                         "An identity or high broad grade does not decide the human template boundary."],
              "source_sha256": {}}
    sources = [Path(__file__), ROOT / "pilot/strictqwen_report.py", query_path, rank_path, prod_path, published_path, *judge_paths]
    report["source_sha256"] = {str(path.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    OUT.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with OUT.with_suffix(".csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["qid", "system", "shown", "good", "template", "wrong", "strict"])
        writer.writeheader()
        for q in qs:
            for name, selected in (("P", p[q]), ("F", f[q]), ("removed", removed[q])):
                counts = Counter(category(q, c) for c in selected)
                writer.writerow({"qid": q, "system": name, "shown": len(selected), **{k: counts[k] for k in ("good", "template", "wrong")}, "strict": sum(labels[q, c]["strict"] for c in selected)})
    lines = ["# F: проверка объёма и сохранённых шаблонов", "",
             "Post hoc после разрешённого раскрытия eval11. Исходные автоматические оценки Claude сохранены. Это проверка арифметики и ограничений, не новый тест метода.", "",
             "| Список | Показано | Good | Шаблоны | Wrong | Запросов с выдачей |", "|---|---:|---:|---:|---:|---:|"]
    for name, row in summary.items():
        lines.append(f"| {name} | {row['shown']} | {row['good']} | {row['template']} | {row['wrong']} | {row['served_queries']} |")
    ideal = oracle["F_delete_all_templates"]
    lines += ["", "F сохраняет 21/23=91.3% шаблонов P, но лишь130/243=53.5% его good-пар. Обогащение оставшегося списка шаблонами — описательный эффект отбора, не причинное объяснение модели.", "",
              f"Идеальное удаление всех F-шаблонов дало бы130/{ideal['shown']}={ideal['precision_broad']:.2%}, при {ideal['served_queries']}/80 обслуженных запросах. Это oracle по известным меткам, а не построенный детектор; объём существенно ниже исходных341 показов.", "",
              f"Чтобы показать341 результат с90% good, нужны{needed} good против известных243 в P. Необходимо минимум{needed-g} новых good вне этого списка при сохранении всех нынешних good. Это оптимистичная необходимая граница; дополнительные ограничения по запросам могут её увеличить. Удаление из P само по себе не может обеспечить90% на341 показе.", "",
              "Все source hashes, строгий срез и иные oracle-удаления находятся в JSON; CSV содержит разложение по запросам. Production и политика шаблона не менялись.", ""]
    OUT.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"summary": summary, "oracle_F_no_templates": ideal, "new_good_needed": needed - g}, ensure_ascii=False))


if __name__ == "__main__":
    main()
