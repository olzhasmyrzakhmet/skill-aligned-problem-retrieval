"""Audit existing human labels without replacing them with machine template flags.

python -m pilot.human_reference
python -m pilot.human_reference --review user_boundary_answers.json

Writes separate reports and a local review page. Never changes the original
exports, frozen gold judgments, preregistration, or production rankings.
"""
import argparse
import base64
from collections import Counter
import hashlib
import html
import json
from pathlib import Path

import numpy as np
import polars as pl

from pilot.config import ROOT
from pilot.eval_gold import final_grades, weighted_kappa
from pilot.metrics import graded_ndcg_at_k


def validate_export(rows: list[dict], keys: list[dict]) -> dict[str, dict]:
    by = {r["pair_id"]: r for r in keys}
    if len(by) != len(keys):
        raise ValueError("duplicate pair_id in the reference key")
    out = {}
    for r in rows:
        pid = r["pair_id"]
        if pid not in by or pid in out:
            raise ValueError(f"unknown or duplicate pair_id: {pid}")
        grade = r.get("grade")
        if type(grade) not in (int, float) or grade not in (0, 1, 2, 3):
            raise ValueError(f"invalid human grade: {pid}")
        for name in ("query_id", "cand_id"):
            if name in r and name in by[pid] and r[name] != by[pid][name]:
                raise ValueError(f"mismatched {name}: {pid}")
        out[pid] = dict(r)
    if set(out) != set(by):
        raise ValueError("missing human labels; refusing to treat them as grade zero")
    return out


def metrics_for_lists(human: dict[tuple[str, str], float], lists: dict[str, list[str]], queries: list[str]) -> dict:
    known = unknown = relevant = shown = complete = 0
    nd = []
    for q in queries:
        cs = lists.get(q, [])[:5]
        shown += len(cs)
        missing = [c for c in cs if (q, c) not in human]
        known += len(cs) - len(missing)
        unknown += len(missing) if q in lists else 5
        relevant += sum(human.get((q, c), -1) >= 2 for c in cs)
        if not missing and q in lists:
            complete += 1
            nd.append(graded_ndcg_at_k([human[q, c] for c in cs], [g for (qq, _), g in human.items() if qq == q]))
    total = 5 * len(queries)
    return {
        "n_queries": len(queries), "complete_queries": complete,
        "shown_slots": shown, "known_slots": known, "unknown_slots": unknown,
        "judged_at5": known / max(shown + 5 * sum(q not in lists for q in queries), 1),
        "ndcg_at5": float(np.mean(nd)) if complete == len(queries) and queries else None,
        "p_at5": relevant / total if unknown == 0 and total else None,
        "p_at5_bounds": [relevant / total, (relevant + unknown) / total] if total else [None, None],
        "scope": "raw human method grades; ideal pool is the labelled spot pool; no machine template flags",
    }


def merge_review(records: list[dict], export: dict) -> list[dict]:
    if export.get("version") != 1 or not isinstance(export.get("answers"), dict):
        raise ValueError("unsupported boundary-review export")
    by = {r["pair_id"]: r for r in records}
    if set(export["answers"]) - set(by):
        raise ValueError("review contains unknown pair IDs")
    out = []
    for record in records:
        r = dict(record)
        a = export["answers"].get(r["pair_id"], {})
        if "template" in a:
            if a["template"] is not None and type(a["template"]) is not bool:
                raise ValueError("template must be true, false, or null")
            r["human_template"] = a["template"]
        if a.get("grade") is not None:
            if type(a["grade"]) not in (int, float) or a["grade"] not in (0, 1, 2, 3):
                raise ValueError("invalid reviewed grade")
            r["human_grade"] = a["grade"]
        if a.get("context") not in (None, "ok", "missing", "unsure"):
            raise ValueError("invalid context label")
        if a.get("context") is not None:
            r["context"] = a["context"]
        if "comment" in a:
            r["review_comment"] = str(a["comment"])
        out.append(r)
    return out


RULES = [
    ("P01, P39, P40", "Совпадение операции недостаточно: важны её роль и цель в решении."),
    ("P26", "Один и тот же открывающий приём может объединять задачи с разными последующими вычислениями."),
    ("P03", "Общий ход с дополнительным содержательным методом может получить оценку 2; это не правило о любом лишнем вычислении."),
    ("P18", "Граница 2/3 бывает неопределённой: пользователь явно допускает обе оценки."),
    ("P04", "Тип пары, заданный при отборе, не подменяет человеческое суждение о методе."),
    ("P06, P09", "Отсутствие рисунка означает недостаточный контекст; такой ноль нельзя автоматически использовать как смысловой negative."),
]


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def review_namespace(hashes: dict) -> str:
    return "spr_boundary_v1:" + hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def build_report(review: Path | None = None) -> tuple[dict, list[dict]]:
    paths = {
        "pairs_export": ROOT / "user_pairs_answers.json",
        "pairs_key": ROOT / "data/gold/user_pairs_key.json",
        "spot_export": ROOT / "user_spot_answers.json",
        "spot_key": ROOT / "data/gold/user_spot.json",
        "machine_gold": ROOT / "data/gold/gold_judgments.parquet",
    }
    pk, sk = load_json(paths["pairs_key"]), load_json(paths["spot_key"])
    pa = validate_export(load_json(paths["pairs_export"]), pk)
    sa = validate_export(load_json(paths["spot_export"]), sk)
    gold = {r["pair_id"]: r for r in final_grades(pl.read_parquet(paths["machine_gold"])).to_dicts()}
    records = []
    for k in sk:
        pid = k["pair_id"]
        g = gold[pid]
        records.append({
            "pair_id": pid, "qid": k["query_id"], "cid": k["cand_id"],
            "original_human_grade": sa[pid]["grade"], "human_grade": sa[pid]["grade"],
            "human_comment": sa[pid].get("comment", ""), "human_template": None, "context": None,
            "machine_grade": g["final"], "machine_isomorph_or": bool(g["isomorph"]),
            "machine_copy_or": bool(g["copy"]), "machine_isomorph_and": bool(g["iso_and"]),
        })
    hashes = {name: digest(path) for name, path in paths.items()}
    images = {i: digest(ROOT / "data/pilot/crops" / f"{i}.webp") if (ROOT / "data/pilot/crops" / f"{i}.webp").exists() else None
              for i in sorted({k[x] for k in sk for x in ("query_id", "cand_id")})}
    hashes["spot_images"] = hashlib.sha256(json.dumps(images, sort_keys=True).encode()).hexdigest()
    translation_path = ROOT / "data/gold/user_boundary_translations_ru.json"
    if translation_path.exists():
        hashes["review_translations"] = digest(translation_path)
    if review:
        export = load_json(review)
        if export.get("source_hashes") != hashes:
            raise ValueError("review belongs to different source files")
        records = merge_review(records, export)
    human = {(r["qid"], r["cid"]): r["human_grade"] for r in records}
    queries = sorted({q for q, _ in human})
    u = np.array([r["human_grade"] for r in records], float)
    m = np.array([r["machine_grade"] for r in records], float)
    systems = {}
    for path in sorted((ROOT / "data/pilot").glob("nbrs_*.parquet")):
        f = pl.read_parquet(path).filter(pl.col("qid").is_in(queries) & (pl.col("rank") <= 5)).sort("qid", "rank")
        lists = {}
        for q, c in f.select("qid", "cid").iter_rows():
            lists.setdefault(q, []).append(c)
        systems[path.stem.removeprefix("nbrs_")] = metrics_for_lists(human, lists, queries)
    by_type = {}
    for kind in sorted({k["pair_type"] for k in pk}):
        values = [pa[k["pair_id"]]["grade"] for k in pk if k["pair_type"] == kind]
        by_type[kind] = {"n": len(values), "grades": dict(Counter(values)), "relevant_ge2": sum(g >= 2 for g in values)}
    strong = [r["pair_id"] for r in records if abs(r["human_grade"] - r["machine_grade"]) > 1]
    boundary = [r["pair_id"] for r in records if r["machine_isomorph_or"] or r["machine_copy_or"]]
    report = {
        "version": 1, "source_hashes": hashes, "human_grade_policy": "raw human labels; machine template flags do not erase grades",
        "agreement_reference": "human versus machine, not agreement between humans",
        "limits": [
            "The spot has 8 queries and is strongly positive; it is not a fresh test of P, U or DT.",
            "Human method grade is not a human template label. Unknown template is not false.",
            "Frozen spot_check uses machine flags to zero human gains; it remains unchanged as a policy sensitivity view.",
            "Incomplete human top-5 coverage yields null scores, not invented negatives.",
        ],
        "pairs": {"n": len(pa), "grades": dict(Counter(r["grade"] for r in pa.values())), "by_selection_type": by_type},
        "spot": {
            "n": len(records), "n_queries": len(queries), "grades": dict(Counter(r["human_grade"] for r in records)),
            "exact_grade_matches": int((u == m).sum()), "mean_absolute_error": float(np.abs(u - m).mean()),
            "relevant_agreement_ge2": int(((u >= 2) == (m >= 2)).sum()),
            "quadratic_kappa": weighted_kappa(u, m),
            "machine_flagged_pairs": len(boundary), "human_template_labels": sum(r["human_template"] is not None for r in records),
            "strong_disagreements": strong, "template_boundary_candidates": boundary,
        },
        "systems": systems, "rules_from_comments": [{"pairs": p, "rule": t} for p, t in RULES],
        "diagnostic_pairs": [dict(k, human_grade=pa[k["pair_id"]]["grade"], human_comment=pa[k["pair_id"]].get("comment", ""), human_template=None) for k in pk],
        "spot_records": records,
    }
    return report, records


def render_page(report: dict, records: list[dict]) -> str:
    images = {}
    for i in {r[x] for r in records for x in ("qid", "cid")}:
        p = ROOT / "data/pilot/crops" / f"{i}.webp"
        if p.exists():
            images[i] = "data:image/webp;base64," + base64.b64encode(p.read_bytes()).decode()
    # No machine grades, flags, or proposed explanations are exposed in the review page.
    rows = []
    for r in records:
        priority = 0 if abs(r["human_grade"] - r["machine_grade"]) > 1 else 1 if r["machine_isomorph_or"] and not r["machine_isomorph_and"] else 2 if r["machine_isomorph_or"] else 3
        rows.append({k: r[k] for k in ("pair_id", "qid", "cid", "human_grade")} | {"priority": priority})
    rows.sort(key=lambda r: (r["priority"], r["pair_id"]))
    translation_path = ROOT / "data/gold/user_boundary_translations_ru.json"
    translations = load_json(translation_path)["translations"] if translation_path.exists() else {}
    data = json.dumps({"rows": rows, "images": images, "translations": translations, "source_hashes": report["source_hashes"], "storage_key": review_namespace(report["source_hashes"])}, ensure_ascii=False).replace("</", "<\\/")
    page = r"""<!doctype html><html lang="ru"><meta charset="utf-8"><title>Уточнение ваших оценок</title>
<style>body{font:16px system-ui;max-width:1100px;margin:24px auto;padding:0 18px;background:#fafafa;color:#222}section{background:white;border:1px solid #ddd;border-radius:8px;padding:18px;margin:18px 0}.imgs{display:grid;grid-template-columns:1fr 1fr;gap:16px}img{max-width:100%;height:auto}label{display:block;margin:12px 0}select,textarea,button{font:inherit;padding:7px}textarea{width:95%}header{position:sticky;top:0;background:#fafafa;padding:12px 0;border-bottom:1px solid #ccc}.prior{color:#555}button{cursor:pointer}@media(max-width:650px){.imgs{grid-template-columns:1fr}}</style>
<h1>Уточнение ваших оценок</h1>
<p>Ваши прежние оценки сохраняются. Здесь отдельно уточняется шаблонность и полнота показанного условия. Неразмеченный ответ остаётся неизвестным. Это разбор уже просмотренных примеров, а не новый независимый тест.</p>
<p>Шаблон: те же отношения и решающие шаги после замены чисел, названий и обозначений. Дополнительное арифметическое действие само по себе не доказывает перенос. Если граница спорная — оставьте «не определено» и комментарий.</p>
<header><button id="save">Скачать ответы</button> <label style="display:inline"><input id="all" type="checkbox">Показать все 65 пар</label><span id="count"></span></header><main id="pairs"></main>
<script>const D=/*DATA*/;let A={};try{A=JSON.parse(localStorage.getItem(D.storage_key)||'{}')}catch(e){}
function el(t,txt){let x=document.createElement(t);if(txt!==undefined)x.textContent=txt;return x}
function remember(){localStorage.setItem(D.storage_key,JSON.stringify(A));count()}
function count(){document.getElementById('count').textContent=' Отмечена шаблонность: '+Object.values(A).filter(x=>x.template===true||x.template===false).length+' / '+D.rows.length}
function choice(s,pid,key,title,options){let l=el('label',title+' '),v=el('select');for(let [value,name]of options){let o=el('option',name);o.value=value;v.append(o)}let old=(A[pid]||{})[key];v.value=old===undefined||old===null?'':String(old);v.onchange=()=>{let x=v.value;A[pid]=A[pid]||{};A[pid][key]=x===''?null:key==='grade'?Number(x):key==='template'?x==='true':x;remember()};l.append(v);s.append(l)}
function draw(){let main=document.getElementById('pairs');main.replaceChildren();for(let r of D.rows){if(!document.getElementById('all').checked&&r.priority>1)continue;let s=el('section');s.append(el('h2',r.pair_id));let pics=el('div');pics.className='imgs';for(let [key,title]of [['qid','Запрос'],['cid','Кандидат']]){let d=el('div');d.append(el('b',title));if(D.images[r[key]]){let im=el('img');im.src=D.images[r[key]];im.alt=title;d.append(im)}else d.append(el('p','Изображение недоступно: контекст нужно проверить.'));if(D.translations[r[key]])d.append(el('p','Перевод помощника по изображению: '+D.translations[r[key]]));pics.append(d)}s.append(pics);s.append(el('p','Ваша прежняя оценка сходства: '+r.human_grade));
choice(s,r.pair_id,'grade','Исправить оценку сходства:', [['', 'Сохранить прежнюю'],['0','0 — не связано / невозможно оценить'],['1','1 — общая тема'],['2','2 — близкие намерение или приём'],['3','3 — те же намерение и решающий приём']]);
choice(s,r.pair_id,'template','Это тот же шаблон?', [['','Не определено'],['true','Да'],['false','Нет']]);
choice(s,r.pair_id,'context','Достаточно ли условия и рисунка?', [['','Не определено'],['ok','Да'],['missing','Нет, не хватает контекста'],['unsure','Не уверен']]);
let t=el('textarea');t.placeholder='Что совпадает? Какое содержательное решение отличается?';t.value=(A[r.pair_id]||{}).comment||'';t.oninput=()=>{A[r.pair_id]=A[r.pair_id]||{};A[r.pair_id].comment=t.value;remember()};s.append(t);main.append(s)}count()}
document.getElementById('all').onchange=draw;document.getElementById('save').onclick=()=>{let b=new Blob([JSON.stringify({version:1,source_hashes:D.source_hashes,answers:A},null,2)],{type:'application/json'});let a=el('a');a.href=URL.createObjectURL(b);a.download='user_boundary_answers.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};draw();
</script></html>"""
    return page.replace("/*DATA*/", data)


def markdown(report: dict) -> str:
    s = report["spot"]
    lines = [
        "# Проверка человеческой разметки partner", "",
        "Источник эталона — существующие оценки пользователя. Автоматические флаги не обнуляют эти оценки.", "",
        f"Диагностические пары: {report['pairs']['n']}. Spot: {s['n']} пар, {s['n_queries']} запросов.",
        f"Точное совпадение с судьями: {s['exact_grade_matches']}/{s['n']}; совпадение релевантности ≥2: {s['relevant_agreement_ge2']}/{s['n']}; κ={s['quadratic_kappa']:.4f}.",
        "", "## Оценка только по человеческим баллам", "",
        "| Система | Известные top-5 слоты | Human nDCG@5 | Human P@5 | Границы P@5 |",
        "|---|---:|---:|---:|---:|",
    ]
    fmt = lambda v: "не определено" if v is None else f"{v:.4f}"
    for name, r in report["systems"].items():
        lines.append(f"| {name} | {r['known_slots']}/{r['shown_slots']} | {fmt(r['ndcg_at5'])} | {fmt(r['p_at5'])} | {fmt(r['p_at5_bounds'][0])}…{fmt(r['p_at5_bounds'][1])} |")
    lines += ["", "Все оценки относятся к небольшому положительно смещённому spot-пулу. Они не доказывают качество финальных P/U/DT и не оценивают исключение шаблонов.",
              f"У {s['machine_flagged_pairs']} пар есть автоматический флаг, но человеческая template-метка отсутствует, пока её не указали отдельно.",
              "", "## Правила из комментариев", ""]
    lines += [f"- **{r['pairs']}**: {r['rule']}" for r in report["rules_from_comments"]]
    lines += ["", "## Ограничения и происхождение", "",
              "Старый frozen spot_check сохранён без изменений: его human gains обнуляются по автоматическим флагам. Это смешанная оценка политики, не чисто человеческий результат.",
              "Страница [уточнения границы](../../demo/user_boundary_review.html) содержит 12 приоритетных пар и доступ ко всем 65; ответов по умолчанию нет.",
              "Правила извлечены из уже просмотренных примеров: новый независимый контроль ими не подменяется.",
              "", "В JSON сохранены исходные комментарии, оценки, автоматические признаки в отдельных полях и SHA-256 исходных файлов."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--review", type=Path)
    a = ap.parse_args()
    report, records = build_report(a.review)
    out = ROOT / "results/pilot"
    stem = "human_reference_reviewed" if a.review else "human_reference"
    (out / f"{stem}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / f"{stem}.md").write_text(markdown(report), encoding="utf-8")
    if not a.review:
        (ROOT / "demo/user_boundary_review.html").write_text(render_page(report, records), encoding="utf-8")
    print(json.dumps({"spot": report["spot"], "outputs": [f"results/pilot/{stem}.json", f"results/pilot/{stem}.md"]}, ensure_ascii=True))


if __name__ == "__main__":
    main()
