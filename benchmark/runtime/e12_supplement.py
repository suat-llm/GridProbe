"""Pure E12 supplements of existing v0.6 strict score rows.

Count, describe the complete fixed design and select deterministic examples.
No model, I/O, rescoring or additional bootstrap is performed here.
"""
import itertools
from collections import Counter, defaultdict


CONDITIONS = [f'img_{skin}_{grid}{ruler}' for skin in ('flat', 'warehouse')
              for grid in ('line', 'noline') for ruler in ('', '_ruler')] + ['text', 'text_ruler']


BUCKETS = {
    'object_wrong_coordinate_right': '对象错但坐标对',
    'object_right_distance_one': '对象对但坐标偏一格',
    'object_right_distance_more_than_one': '对象对但坐标偏多格',
    'both_wrong': '对象与坐标均错',
    'coordinate_format_or_truncated': '坐标格式或截断失败',
}


def legal_position(value, n, m):
    return decoded_position(value) and 1 <= value[0] <= n and 1 <= value[1] <= m


def decoded_position(value):
    """Shape of a scored pred_position: source as_pos output, which may lie off the board."""
    return isinstance(value, list) and len(value) == 2 and all(type(x) is int for x in value)


def displacement(row):
    p = row['pred_position']
    if not decoded_position(p):
        return None
    t = row['truth']['position']
    return p[0]-t[0], p[1]-t[1]


def ratio(numerator, denominator):
    return {'numerator': numerator, 'denominator': denominator, 'value': numerator/denominator if denominator else None}


def is_refusal(row):
    raw = row.get('raw', {})
    return raw.get('refusal') is True or any('REFUS' in str(x).upper() for x in (
        row.get('parse_error', ''), row.get('response_status', ''), row.get('error_category', ''), raw.get('response_status', ''), raw.get('protocol_status', ''), raw.get('error_category', '')))


def group_stats(rows, expected):
    wrong = [r for r in rows if r['position'] == 0]
    valid = [r for r in wrong if displacement(r) is not None]
    delta = [displacement(r) for r in valid]
    one = sum(abs(dr)+abs(dc) == 1 for dr, dc in delta)
    signed = Counter(delta)
    return dict(expected=expected, observed=len(rows), coverage=len(rows)/expected if expected else None,
                object_correct=sum(r['object'] for r in rows), position_correct=sum(r['position'] for r in rows),
                joint_correct=sum(r['joint'] for r in rows), object_errors_total=sum(not r['object'] for r in rows),
                joint_errors_total=sum(not r['joint'] for r in rows), coordinate_errors_total=len(wrong),
                valid_coordinate_errors=len(valid), invalid_coordinate_answers=sum(displacement(r) is None for r in rows),
                invalid=sum(r['invalid'] for r in rows), truncated=sum(r['truncated'] for r in rows),
                refusal=sum(is_refusal(r) for r in rows), distance_one=one,
                distance_one_share_all_errors=ratio(one,len(wrong)), distance_one_share_valid_errors=ratio(one,len(valid)),
                row_only=sum(dr != 0 and dc == 0 for dr,dc in delta),
                column_only=sum(dr == 0 and dc != 0 for dr,dc in delta),
                both_axes=sum(dr != 0 and dc != 0 for dr,dc in delta),
                directions=dict(up=sum(dr<0 for dr,dc in delta), down=sum(dr>0 for dr,dc in delta),
                                left=sum(dc<0 for dr,dc in delta), right=sum(dc>0 for dr,dc in delta)),
                signed_error_histogram=[dict(dr=dr,dc=dc,count=count) for (dr,dc),count in sorted(signed.items())],
                manhattan_histogram=dict(sorted(Counter(str(abs(dr)+abs(dc)) for dr,dc in delta).items(),key=lambda x:int(x[0]))),
                reason_counts=dict(sorted(Counter(r['parse_error'] for r in rows if r.get('parse_error')).items())))


def summarize_groups(rows, public):
    names = {q['condition']['name'] for q in public.values()}
    if names != set(CONDITIONS):
        raise ValueError(f'Frozen E12 conditions mismatch: {sorted(names)}')
    modalities = {c:{q['condition']['modality'] for q in public.values() if q['condition']['name']==c} for c in CONDITIONS}
    if sum(v == {'image'} for v in modalities.values()) != 8 or sum(v == {'text'} for v in modalities.values()) != 2:
        raise ValueError('Expected eight image and two text conditions from public metadata')
    specs = [(c, lambda q,c=c:q['condition']['name']==c, lambda r,c=c:r['condition']==c) for c in CONDITIONS]
    specs += [('IMAGE_ALL',lambda q:q['condition']['modality']=='image',lambda r:r['modality']=='image'),
              ('TEXT_ALL',lambda q:q['condition']['modality']=='text',lambda r:r['modality']=='text'),
              ('ALL',lambda q:True,lambda r:True)]
    return [dict(group=name, **group_stats([r for r in rows if keep(r)], sum(expected(q) for q in public.values()))) for name,expected,keep in specs]


def design_crosstabs(index, rows):
    boards, cases = {}, {}
    for ix in index.values():
        for dest,key,fields in [(boards,'board_id',('n','k','quadrant')),(cases,'base_case_id',('n','category','query_quadrant'))]:
            values = tuple(ix[f] for f in fields)
            if ix[key] in dest and dest[ix[key]] != values:
                raise ValueError(f'E12_INCONSISTENT_DEDUPLICATION: {key} {ix[key]}')
            dest[ix[key]] = values
    bc, cc = Counter(boards.values()), Counter(cases.values())
    sizes = sorted({v[0] for v in boards.values()})
    ks = sorted({v[1] for v in boards.values()})
    quadrants = ('TL','TR','BL','BR')
    categories = sorted({v[1] for v in cases.values()})
    mappings = defaultdict(set)
    for n,k,q in boards.values():mappings[(n,k)].add(q)
    dependence = []
    for n in sizes:
        table = Counter((k,q) for size,k,q in boards.values() if size==n)
        total = sum(table.values())
        by_k = Counter();by_q = Counter()
        for (k,q),count in table.items():by_k[k]+=count;by_q[q]+=count
        independent = all(table[k,q]*total == by_k[k]*by_q[q] for k in by_k for q in by_q)
        dependence.append(dict(size=n,n_boards=total,product_proportions_equal=independent))
    confounded = any(not item['product_proportions_equal'] for item in dependence)
    associations = {}
    for field in ('n','category','query_quadrant','quadrant','k'):
        values = sorted({ix[field] for ix in index.values()},key=str)
        associations[field] = [dict(value=value, **group_stats([r for r in rows if r[field]==value],sum(ix[field]==value for ix in index.values()))) for value in values]
    return dict(unique_boards=len(boards),unique_cases=len(cases),
                board_size_k_player_quadrant=[dict(size=n,k=k,player_quadrant=q,n_boards=bc[n,k,q]) for n,k,q in itertools.product(sizes,ks,quadrants)],
                case_size_category_query_quadrant=[dict(size=n,category=c,query_quadrant=q,n_cases=cc[n,c,q]) for n,c,q in itertools.product(sizes,categories,quadrants)],
                k_player_quadrant_confound=dict(detected=confounded,
                    detection='Exact fixed-design count table check within each size: n(k,q)*N equals n(k)*n(q); no sampling test or causal estimate.',
                    by_size=dependence,
                    mapping=[dict(size=n,k=k,player_quadrants=sorted(qs)) for (n,k),qs in sorted(mappings.items())],
                    interpretation=('k 与玩家象限在完整设计内混杂，不能独立归因箱子数与玩家位置。' if confounded else '当前交叉表未检测到尺寸内的经验分布依赖；这不构成独立因果识别。')),
                associations=associations,
                interpretation='按 board_id 去重检查设计；query_quadrant 是查询格位置，quadrant 是玩家位置。条件间同一 base_case 的 10 条配对仍成立；分组关系仅为关联，不是因果。')


def select_gallery(rows, effects):
    buckets = {key:[] for key in BUCKETS}
    by_case = defaultdict(dict)
    for r in sorted(rows,key=lambda r:r['sample_id']):
        if r['condition'] in by_case[r['base_case_id']]:
            raise ValueError('Duplicate base case/condition')
        by_case[r['base_case_id']][r['condition']] = r
        delta = displacement(r)
        distance = sum(map(abs,delta)) if delta is not None else None
        # A truncated reply that still parsed is scored like any other; only a missing coordinate is a format failure.
        if delta is None:key='coordinate_format_or_truncated'
        elif not r['object'] and r['position']:key='object_wrong_coordinate_right'
        elif r['object'] and distance==1:key='object_right_distance_one'
        elif r['object'] and distance>1:key='object_right_distance_more_than_one'
        elif not r['object'] and not r['position']:key='both_wrong'
        else:continue
        buckets[key].append(r['sample_id'])
    pair = {'count':0, 'selection':'lexicographically first (base_case_id, effect_name) among original two-condition +/-1 effects with joint 1 versus 0'}
    found = False
    for case, by in sorted(by_case.items()):
        for name, stats in sorted(effects.items()):
            coeff = stats['joint']['coefficients']
            if len(coeff)!=2 or sorted(coeff.values()) != [-1,1] or not set(coeff)<=set(by):continue
            a,b = [by[c] for c in sorted(coeff)]
            if {a['joint'],b['joint']} != {0,1}:continue
            factor = name.split(':')[0]
            if factor not in ('grid','ruler','whole-skin','image-text'):continue
            pair.update(count=1,base_case_id=case,effect_name=name,changed_factor=factor,
                        coefficients=dict(coeff),sample_ids=[a['sample_id'],b['sample_id']])
            found=True;break
        if found:break
    return dict(buckets={k:dict(label=BUCKETS[k],count=len(v),sample_ids=v[:3]) for k,v in buckets.items()},paired_example=pair,
                selection='five exclusive buckets; lexicographically first three sample IDs per bucket')


def _indexed(records, label):
    if isinstance(records, dict):
        result = dict(records)
        if any(row.get('sample_id', sid) != sid for sid, row in result.items()):
            raise ValueError('E12_' + label + '_ID_MISMATCH')
        return result
    result = {}
    for record in records:
        sid = record.get('sample_id')
        if not isinstance(sid, str) or not sid or sid in result:
            raise ValueError('E12_DUPLICATE_OR_MISSING_' + label + '_ID')
        result[sid] = record
    return result


def summarize_e12(rows, public, index, effects):
    """Return ``(summary, {csv_filename: rows})`` from scored primary rows.

    The full public/index input defines all expected counts and both deduplicated
    design tables. Observed rows may be partial or empty. Existing effects are
    consumed only for deterministic sample selection; their estimates and CIs
    are neither recalculated nor changed.
    """
    public, index = _indexed(public, 'PUBLIC'), _indexed(index, 'INDEX')
    if set(public) != set(index):
        raise ValueError('E12_PUBLIC_INDEX_ID_MISMATCH')
    for sid, q in public.items():
        expected_modality = 'image' if q['condition']['name'].startswith('img_') else 'text'
        if q.get('task', 'E12') != 'E12' or q['condition']['modality'] != expected_modality:
            raise ValueError('E12_PUBLIC_TASK_OR_MODALITY')
        if index[sid]['base_case_id'] != q['base_case_id']:
            raise ValueError('E12_CASE_REFERENCE_MISMATCH')
    scored = _indexed(rows, 'SCORE')
    if not set(scored) <= set(public):
        raise ValueError('E12_UNKNOWN_SCORED_ID')
    joined = []
    for sid, row in sorted(scored.items()):
        q, reference = public[sid], index[sid]
        if row.get('repeat', 0) != 0:
            raise ValueError('E12_PRIMARY_REPEAT_ONLY')
        expected = dict(base_case_id=q['base_case_id'], condition=q['condition']['name'],
                        **{field: reference[field] for field in ('board_id', 'n', 'k', 'category', 'query_quadrant')})
        if any(row.get(field) != value for field, value in expected.items()):
            raise ValueError('E12_SCORED_METADATA_MISMATCH:' + sid)
        if any(type(row.get(metric)) is not int or row[metric] not in (0, 1) for metric in ('object', 'position', 'joint')):
            raise ValueError('E12_EXPECTED_BINARY_SCORES:' + sid)
        if any(type(row.get(field)) is not bool for field in ('invalid', 'truncated')):
            raise ValueError('E12_EXPECTED_BOOLEAN_FLAGS:' + sid)
        if not legal_position(row['truth']['position'], reference['n'], reference.get('m', reference['n'])):
            raise ValueError('E12_INVALID_TRUTH_COORDINATE:' + sid)
        if row.get('pred_position') is not None and not decoded_position(row['pred_position']):
            raise ValueError('E12_INVALID_SCORED_COORDINATE:' + sid)
        joined.append(dict(row, modality=q['condition']['modality'], quadrant=reference['quadrant'],
                           m=reference.get('m', reference['n']), d0=reference.get('d0')))
    groups = summarize_groups(joined, public)
    design = design_crosstabs(index, joined)
    gallery = select_gallery(joined, effects)
    confusion = [dict(modality=modality, truth=truth, pred=pred, count=count)
                 for (modality, truth, pred), count in sorted(Counter(
                     (r['modality'], r['truth']['object'], r['pred_object']) for r in joined).items())]
    status = 'COMPLETE' if joined and len(joined) == len(public) else 'INTERIM' if joined else 'NOT_RUN'
    summary = dict(status=status, expected_count=len(public), observed_count=len(joined),
                   missing_count=len(public) - len(joined), groups=groups, design=design,
                   object_confusion=confusion, gallery=gallery,
                   interpretation='Counts describe saved primary responses; expected counts and design cross-tabs use the complete supplied question bank. Existing main scores and CIs are authoritative.',
                   definitions=dict(coordinate_errors_total='All position==0, including invalid/truncated responses',
                       valid_coordinate_errors='position==0 and decoded pred_position (source as_pos; may be off the board)',
                       distance_one='Legal coordinate with Manhattan distance exactly one',
                       direction='Predicted minus true row/column; a diagonal contributes on both axes',
                       overlap='Invalid, truncation and refusal flags may overlap; do not sum them as coordinate errors'))
    associations = [dict(field=field, **row) for field, values in design['associations'].items() for row in values]
    pair_rows = [dict(gallery['paired_example'])] if gallery['paired_example']['count'] else []
    return summary, {'e12_error_breakdown.csv': groups,
                     'e12_board_design.csv': design['board_size_k_player_quadrant'],
                     'e12_case_design.csv': design['case_size_category_query_quadrant'],
                     'e12_design_associations.csv': associations,
                     'e12_object_confusion.csv': confusion,
                     'e12_paired_example.csv': pair_rows}
