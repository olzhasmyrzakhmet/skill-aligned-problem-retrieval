"""Replay the existing candidate pool without template/T2 effects or APIs.

python -m bank.idea_a_baseline

Saved grades remain OLD-rubric grades. This only prepares a comparator for
future Idea A judgements; it does not evaluate retrieval quality.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

SEMESTERS = ('중1-1', '중1-2', '중2-1', '중2-2', '중3-1', '중3-2')
ROOT = Path(__file__).resolve().parents[1]


def build_baseline(rows, items):
    """Re-sort OLD grades descending / z_rank ascending; keep old grade>=2.

    Hard metadata filters implement section 6.2. The proposed support audit
    is deliberately NOT used. Numeric/template flags, weak and new_rank are
    not consulted. The original pool's upstream exclusions cannot be undone.
    """
    by_id = {}
    for item in items:
        if not isinstance(item.get('id'), str) or item['id'] in by_id:
            raise ValueError('duplicate or missing item metadata id')
        by_id[item['id']] = item
    grouped = defaultdict(list)
    seen = set()
    rejections = Counter()
    pool = []
    checked_metadata = set()

    def metadata(i):
        if i not in by_id:
            raise ValueError(f'missing metadata for {i}')
        r = by_id[i]
        if i not in checked_metadata:
            if not r.get('workbookId') or not r.get('school') or not r.get('dup_group'):
                raise ValueError(f'incomplete metadata for {i}')
            if r.get('majorUnit') not in SEMESTERS:
                raise ValueError(f'unknown semester for {i}')
            checked_metadata.add(i)
        return r

    for row in rows:
        q, c = row['qid'], row['cid']
        if (q, c) in seen:
            raise ValueError(f'duplicate pair {(q,c)}')
        seen.add((q, c))
        grade, z_rank = row['grade'], row['z_rank']
        if type(grade) is not int or grade not in range(4):
            raise ValueError('invalid legacy grade')
        if type(z_rank) is not int or z_rank < 1:
            raise ValueError('invalid original candidate rank')
        a, b = metadata(q), metadata(c)
        reason = None
        if q == c:
            reason = 'self'
        elif a['school'] != b['school']:
            reason = 'different_school_level'
        elif a['workbookId'] == b['workbookId']:
            reason = 'same_workbook'
        elif a['dup_group'] == b['dup_group']:
            reason = 'same_duplicate_family'
        elif b.get('type') in ('EXCLUDED_A', 'EXCLUDED_B'):
            reason = 'excluded_type'
        elif SEMESTERS.index(b['majorUnit']) > SEMESTERS.index(a['majorUnit']):
            reason = 'later_semester'
        if reason:
            rejections[reason] += 1
        clean = {'qid': q, 'cid': c, 'grade': grade, 'z_rank': z_rank,
                 'eligible': reason is None, 'exclusion_reason': reason or ''}
        pool.append(clean)
        grouped[q].append(clean)

    rankings = {}
    for q, candidates in sorted(grouped.items()):
        result, families = [], set()
        # Explicit tie-breaking makes the result independent of parquet row order.
        for r in sorted(candidates, key=lambda r: (-r['grade'], r['z_rank'], r['cid'])):
            if not r['eligible'] or r['grade'] < 2:
                continue
            family = by_id[r['cid']]['dup_group']
            if family in families:
                continue
            families.add(family)
            result.append(r['cid'])
            if len(result) == 5:
                break
        rankings[q] = result
    return {
        'status': 'offline_old_rubric_baseline_prepared',
        'label_semantics': 'legacy_rubric_not_idea_a',
        'idea_a_quality_evaluated': False,
        'query_count': len(rankings), 'input_pair_count': len(pool),
        'eligible_pair_count': sum(r['eligible'] for r in pool),
        'rejections': dict(sorted(rejections.items())),
        'rankings': rankings, 'pool': pool,
    }


def write_baseline(source, metadata, output):
    import polars as pl
    source, metadata, output = map(Path, (source, metadata, output))
    raw = pl.read_parquet(source, columns=['qid', 'cid', 'grade', 'z_rank'])
    items = pl.read_parquet(metadata)
    result = build_baseline(raw.to_dicts(), items.to_dicts())
    output.parent.mkdir(parents=True, exist_ok=True)
    stem = str(output)
    schema = {'qid': pl.String, 'cid': pl.String, 'grade': pl.Int8,
              'z_rank': pl.Int32, 'eligible': pl.Boolean, 'exclusion_reason': pl.String}
    pl.DataFrame(result.pop('pool'), schema=schema).write_parquet(stem+'_pool.parquet')
    meta = {r['id']: r for r in items.to_dicts()}
    per_semester = []
    for sem in SEMESTERS:
        qs = [q for q in result['rankings'] if meta[q]['majorUnit'] == sem]
        per_semester.append({'semester': sem, 'queries': len(qs),
                             'shown': sum(len(result['rankings'][q]) for q in qs),
                             'empty_lists': sum(not result['rankings'][q] for q in qs)})
    result.update({
        'shown_count': sum(map(len, result['rankings'].values())),
        'empty_lists': sum(not x for x in result['rankings'].values()),
        'per_semester': per_semester,
        'policy': {'order': 'legacy grade descending, original z_rank ascending, cid tie-break',
                   'legacy_grade_threshold': 2, 'top_k': 5,
                   'ignored_columns': ['template', 't2', 'weak', 'new_rank'],
                   'same_workbook_excluded': True, 'later_semester_excluded': True,
                   'proposed_support_filter_applied': False,
                   'candidate_pool_expanded': False},
        'sources': {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (source, metadata, Path(__file__))},
        'limitations': [
            'OLD grades were assigned under a different rubric; not Idea A verdicts.',
            'Pool already excludes same workbook/sib_cluster, same dup_group and near-exact char-5 Jaccard>=0.90 copies.',
            'Dropping template flags cannot restore candidates removed upstream.',
            'Availability/semantics of condition, context, figure and worked solution are not established by replay.',
            'No API calls, no human or automated Idea A quality judgements, no production changes.',
        ],
    })
    Path(stem+'_rankings.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    report = {k: v for k, v in result.items() if k != 'rankings'}
    Path(stem+'.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    lines = [
        '# Базовая линия: сохранённые оценки без template/T2', '',
        '**Оценки ставились по старой шкале. Качество Идеи А не оценивалось.**', '',
        'Старый new_rank нельзя переиспользовать: он уже содержит понижение шаблонов. '
        'Порядок восстановлен по grade по убыванию, затем исходному z_rank. '
        'Порог старой оценки >=2 сохранён как техническая базовая линия, не как новый вердикт.', '',
        'Сохранён прежний пул. Кандидаты не добавлялись; другая тетрадь обязательна. '
        'Применены фильтры ступени, дублей, типа и доступного семестра из 6.2. '
        'Предложенное правило поддерживаемого входа НЕ применяется.', '',
        f"Запросов: {result['query_count']}; исходных пар: {result['input_pair_count']}; "
        f"пар после метаданных: {result['eligible_pair_count']}; показов: {result['shown_count']}; "
        f"пустых списков: {result['empty_lists']}.", '',
        '| Семестр | Запросы | Показано | Пусто |', '|---|---:|---:|---:|',
    ]
    for row in per_semester:
        lines.append(f"| {row['semester']} | {row['queries']} | {row['shown']} | {row['empty_lists']} |")
    lines += ['', 'Это объём выдачи и происхождение данных, а не точность, полезность или учебный эффект.', '',
              'Ограничения прежнего пула: та же тетрадь/sib_cluster, dup_group и почти точные '
              'копии с Jaccard>=0.90 были удалены до сохранения. Числовые варианты, потерянные '
              'на этом этапе, отключением флагов не возвращаются. Нужна будущая оценка обеих '
              'систем по новой шкале на общих новых запросах.', '']
    Path(stem+'.md').write_text('\n'.join(lines), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT/'data/bank/rerank_final.parquet')
    parser.add_argument('--items', type=Path, default=ROOT/'data/bank/items.parquet')
    parser.add_argument('--out', type=Path, default=ROOT/'results/pilot/idea_a_baseline')
    args = parser.parse_args()
    result = write_baseline(args.source, args.items, args.out)
    print(json.dumps({k: result[k] for k in ['status','query_count','input_pair_count','eligible_pair_count','shown_count','empty_lists']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
