"""Offline saved-pool replay must not inherit template-based order or filtering."""
from copy import deepcopy
import json

import polars as pl
import pytest

from bank.idea_a_baseline import build_baseline, write_baseline


def item(i, *, wb=None, sem='중2-1', dup=None, school='middle', kind='NORMAL'):
    return {'id': i, 'workbookId': wb or f'wb-{i}', 'majorUnit': sem,
            'dup_group': dup or i, 'school': school, 'type': kind}


def pair(q, c, grade, rank, **extra):
    return {'qid': q, 'cid': c, 'grade': grade, 'z_rank': rank, **extra}


def test_template_flags_and_saved_rank_never_change_replayed_order():
    items = [item(i) for i in ['q', 'a', 'b', 'c']]
    rows = [pair('q', 'a', 3, 2, template=1, t2=1, weak=1, new_rank=20),
            pair('q', 'b', 3, 1, template=0, t2=0, weak=0, new_rank=1),
            pair('q', 'c', 2, 3, template=0, t2=0, weak=0, new_rank=2)]
    original = deepcopy(rows)
    first = build_baseline(rows, items)
    assert first['rankings'] == {'q': ['b', 'a', 'c']}
    for r in rows:
        r.update(template=1-r['template'], t2=1-r['t2'], weak=1-r['weak'], new_rank=99)
    assert build_baseline(rows, items)['rankings'] == first['rankings']
    assert original[0]['new_rank'] == 20


def test_contract_filters_but_retains_same_earlier_semesters_and_numeric_variants():
    items = [item('q', wb='same', dup='family'), item('wb', wb='same'),
             item('dup', dup='family'), item('future', sem='중2-2'),
             item('earlier', sem='중1-2'), item('same'), item('excluded_a', kind='EXCLUDED_A'),
             item('reserved', kind='EXCLUDED_B'), item('other', school='high')]
    rows = [pair('q', i['id'], 3, n+1) for n, i in enumerate(items)]
    result = build_baseline(rows, items)
    assert result['rankings'] == {'q': ['earlier', 'same']}
    assert result['rejections']['self'] == 1
    assert result['rejections']['same_workbook'] == 1
    assert result['rejections']['same_duplicate_family'] == 1
    assert result['rejections']['later_semester'] == 1
    assert result['rejections']['excluded_type'] == 2
    assert result['rejections']['different_school_level'] == 1


def test_grade_threshold_top_five_and_explicit_empty_queries():
    items = [item(i) for i in ['q', 'empty', *map(str, range(8))]]
    rows = [pair('q', str(n), 3 if n < 7 else 0, n+1) for n in range(8)]
    rows += [pair('empty', '7', 1, 1)]
    out = build_baseline(rows, items)
    assert out['rankings'] == {'empty': [], 'q': ['0', '1', '2', '3', '4']}
    assert out['query_count'] == 2
    assert out['input_pair_count'] == 9


@pytest.mark.parametrize('rows,items,match', [
    ([pair('q','missing',3,1)],[item('q')], 'metadata'),
    ([pair('q','c',4,1)],[item('q'),item('c')], 'grade'),
    ([pair('q','c',3,1),pair('q','c',2,2)],[item('q'),item('c')], 'duplicate pair'),
    ([pair('q','c',3,1)],[item('q',sem='unknown'),item('c')], 'semester'),
])
def test_malformed_source_fails_instead_of_silent_pool_changes(rows,items,match):
    with pytest.raises(ValueError, match=match):
        build_baseline(rows, items)


def test_offline_artifacts_report_old_rubric_and_preserve_inputs(tmp_path):
    source = tmp_path/'rerank.parquet'
    meta = tmp_path/'items.parquet'
    pl.DataFrame([pair('q','c',3,1,template=1,t2=1,new_rank=20)]).write_parquet(source)
    pl.DataFrame([item('q'),item('c')]).write_parquet(meta)
    before = source.read_bytes()
    result = write_baseline(source, meta, tmp_path/'idea_a_baseline')
    assert source.read_bytes() == before
    saved = json.loads((tmp_path/'idea_a_baseline_rankings.json').read_text(encoding='utf-8'))
    assert saved['rankings'] == {'q': ['c']}
    assert saved['idea_a_quality_evaluated'] is False
    assert result['label_semantics'] == 'legacy_rubric_not_idea_a'
    assert 'старой шкале' in (tmp_path/'idea_a_baseline.md').read_text(encoding='utf-8')
    assert set(pl.read_parquet(tmp_path/'idea_a_baseline_pool.parquet').columns) >= {'qid','cid','grade','z_rank','eligible','exclusion_reason'}
