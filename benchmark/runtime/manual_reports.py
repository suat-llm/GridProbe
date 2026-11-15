"""HTML-manual report tables from scored rows, without inference or rescoring.

summarize_manual(task, rows, expected_cases) returns (tables, summary).
Tables maps CSV filenames to ordinary row dictionaries; the caller owns CSV I/O
and attaches run/model/input/scorer provenance. expected_cases is the complete
set of logical case IDs, including cases absent from both paired conditions.
"""
from collections import Counter, defaultdict
from itertools import product
from .statistics import cluster_ci, paired

SKINS = ('img_warehouse_line', 'img_warehouse_noline', 'img_flat_line', 'img_flat_noline')
E12_CONDITIONS = tuple(f'img_{skin}_{grid}{ruler}' for skin in ('flat', 'warehouse')
                       for grid in ('line', 'noline') for ruler in ('', '_ruler')) + ('text', 'text_ruler')
CATEGORIES = ('wall', 'floor', 'goal', 'box', 'player')
TYPES = ('walk', 'wall', 'push', 'box_wall', 'box_box')
OUTCOMES = ('success', 'deadlock', 'unfinished', 'no_push', 'no_output')
D0_BINS = tuple(range(0, 17, 2))
D0_BIN_LABELS = {b: f'{b}-{b+1}' if b < 16 else '16+' for b in D0_BINS}


def d0_bin(d0):
    """score_e2.py: min(d0 // 2 * 2, 16)."""
    return min(int(d0) // 2 * 2, 16)


def _stats(rows, metric):
    groups = defaultdict(list)
    for row in rows:
        groups[row.get('board_id', row.get('wall_family_id'))].append(row[metric])
    values = cluster_ci(groups)
    return dict(values, n_items=len(rows), boards=len(groups), cluster_unit='board_id',
                ci_low=values['low'], ci_high=values['high'])


def _binary(rows, predicate):
    return _stats([dict(r, _value=int(bool(predicate(r)))) for r in rows], '_value')


def _conditions(rows, conditions, metric, expected):
    out = []
    for condition in conditions:
        selected = [r for r in rows if r['condition'] == condition]
        stat = _stats(selected, metric)
        observed = len({r['base_case_id'] for r in selected})
        out.append(dict(stat, condition=condition, expected_cases=len(expected),
                        observed_cases=observed, missing_cases=len(expected)-observed,
                        coverage=observed/len(expected) if expected else None,
                        status='NOT_RUN' if not selected else 'COMPLETE' if observed == len(expected) else 'PARTIAL'))
    return out


def _strata(rows, conditions, field, metric, alias, values=None):
    out = []
    values = values if values is not None else sorted({r.get(field) for r in rows if r.get(field) is not None}, key=str)
    for condition in conditions:
        for value in values:
            selected = [r for r in rows if r['condition'] == condition and r.get(field) == value]
            stat = _stats(selected, metric)
            out.append(dict(stat, condition=condition, **{field:value, alias:stat['mean']}))
    return out


def _effects(rows, comparisons, metric, expected):
    out = []
    for name, coefficients in comparisons:
        value = paired(rows, coefficients, metric, expected_cases=expected)
        out.append(dict(value, comparison=name, metric=metric, diff=value['mean'],
                        ci_low=value['low'], ci_high=value['high'], cluster_unit='board_id'))
    return out


def _factor_comparisons():
    out = []
    for skin in ('flat', 'warehouse'):
        for ruler in ('', '_ruler'):
            out.append((f'grid:{skin}{ruler}', {f'img_{skin}_line{ruler}':1, f'img_{skin}_noline{ruler}':-1}))
        for grid in ('line', 'noline'):
            out.append((f'ruler:{skin}:{grid}', {f'img_{skin}_{grid}_ruler':1, f'img_{skin}_{grid}':-1}))
            for ruler in ('', '_ruler'):
                out.append((f'image-text:{skin}:{grid}{ruler}', {f'img_{skin}_{grid}{ruler}':1, 'text'+ruler:-1}))
        out.append((f'grid-ruler-interaction:{skin}', {f'img_{skin}_line_ruler':1,
                    f'img_{skin}_noline_ruler':-1, f'img_{skin}_line':-1, f'img_{skin}_noline':1}))
    for grid, ruler in product(('line','noline'), ('','_ruler')):
        out.append((f'whole-skin:{grid}{ruler}', {f'img_warehouse_{grid}{ruler}':1, f'img_flat_{grid}{ruler}':-1}))
    return out + [('ruler:text', {'text_ruler':1,'text':-1})]


def _confusion(rows, conditions, labels, truth, prediction):
    out = []
    for condition in conditions:
        for label in labels:
            selected = [r for r in rows if r['condition']==condition and r.get(truth)==label]
            for pred in (*labels, 'INVALID'):
                stat = _binary(selected, lambda r: r.get(prediction, 'INVALID')==pred)
                count = sum(r.get(prediction, 'INVALID')==pred for r in selected)
                out.append(dict(stat, condition=condition, truth=label, pred=pred, count=count,
                                truth_count=len(selected), row_rate=stat['mean']))
    return out


def _ladder(rows, metric, image_condition):
    # Legacy reports may lack the registry used by model_reports. Only the exact
    # previously confirmed Thinking model has a legacy VLM role; names never
    # establish any other model's role.
    def role(row):
        if row.get('model_role_confirmed') is True and row.get('model_role') in ('pure_text','vlm'):
            return row['model_role']
        if row.get('model_id') == 'Qwen/Qwen3-VL-8B-Thinking':
            return 'vlm'
        return None
    out = [dict(tier='algorithm', label='Algorithm', mean=1.0, low=1.0, high=1.0,
                ci_low=1.0, ci_high=1.0, n_items=None, status='REFERENCE_CEILING')]
    for tier, model_role, condition in [('text_model_text','pure_text','text'),
                                       ('vlm_text','vlm','text'), ('vlm_image','vlm',image_condition)]:
        selected = [r for r in rows if r['condition']==condition and role(r)==model_role]
        unknown = any(r['condition']==condition and role(r) is None for r in rows)
        # This legacy table represents a single run. Mixed model/run evidence
        # requires the dedicated per-run aggregation API, never silent pooling.
        identities = {(r.get('model_id'),r.get('revision'),r.get('run_id')) for r in selected}
        mixed = len(identities)>1
        out.append(dict(_stats([] if mixed else selected,metric), tier=tier, label=tier, condition=condition,
                        status='MULTIPLE_RUNS_REQUIRE_MODEL_REPORT' if mixed else 'OBSERVED' if selected else
                        'UNCONFIRMED_ROLE' if unknown and model_role=='vlm' else 'NOT_RUN'))
    return out


def summarize_manual(task, rows, expected_cases):
    """Return explicit original report families plus scientifically named extras."""
    rows = list(rows)
    expected = set(expected_cases)
    conditions = SKINS+('text',) if task=='E0' else E12_CONDITIONS if task=='E12' else ('image','text')
    if task not in ('E0','E12','E3'):
        raise ValueError('MANUAL_REPORT_TASK:'+str(task))
    seen = set()
    for row in rows:
        key = row['base_case_id'], row['condition']
        if key in seen:
            raise ValueError('DUPLICATE_MANUAL_CASE_CONDITION')
        if row['base_case_id'] not in expected:
            raise ValueError('UNKNOWN_MANUAL_CASE')
        if row['condition'] not in conditions:
            raise ValueError('UNKNOWN_MANUAL_CONDITION')
        seen.add(key)
    tables = {}
    if task=='E0':
        success = _conditions(rows,conditions,'success',expected)
        for r in success:r['success']=r['mean']
        by_case = defaultdict(dict)
        for row in rows:by_case[row['base_case_id']][row['condition']]=row
        average = []
        for case, by in sorted(by_case.items()):
            if all(c in by for c in SKINS):
                average.append(dict(by[SKINS[0]], success=sum(by[c]['success'] for c in SKINS)/4))
        avg = _stats(average,'success')
        success.append(dict(avg, condition='image_four_skin_average', success=avg['mean'],
                            expected_cases=len(expected), observed_cases=len(average),
                            missing_cases=len(expected)-len(average),
                            coverage=len(average)/len(expected) if expected else None,
                            status='NOT_RUN' if not average else 'COMPLETE' if len(average)==len(expected) else 'PARTIAL'))
        tables['e0_success.csv'] = success
        tables['e0_success_grid.csv'] = []
        for condition,n,k in product(conditions,(6,8,10),(1,2,3)):
            selected=[r for r in rows if r['condition']==condition and r.get('n')==n and r.get('k')==k]
            stat=_stats(selected,'success')
            tables['e0_success_grid.csv'].append(dict(stat,condition=condition,n=n,k=k,success=stat['mean']))
        tables['e0_by_pstar.csv'] = _strata(rows,conditions,'p_star','success','success',range(1,21))
        tables['e0_effects.csv'] = _effects(rows,[(c+'-text',{c:1,'text':-1}) for c in SKINS],'success',expected)
        # analysis.e0_outcomes owns the wide e0_outcomes.csv (counts, rates, deadlock subtypes, solver-limit note);
        # this long per-outcome table with board-bootstrap intervals uses its own name so neither overwrites the other.
        tables['e0_outcomes_long.csv'] = []
        for condition in conditions:
            selected=[r for r in rows if r['condition']==condition]
            for outcome in OUTCOMES:
                stat=_binary(selected,lambda r:r.get('outcome')==outcome)
                tables['e0_outcomes_long.csv'].append(dict(stat,condition=condition,outcome=outcome,
                    count=sum(r.get('outcome')==outcome for r in selected),rate=stat['mean']))
        tables['e0_deadlock_steps.csv'] = []
        tables['e0_deadlock_types.csv'] = []
        for condition in conditions:
            selected=[r for r in rows if r['condition']==condition and r.get('outcome')=='deadlock']
            for field, values, filename in [('dead_at', sorted({r.get('dead_at') for r in selected if r.get('dead_at') is not None}), 'e0_deadlock_steps.csv'),
                                            ('dead_type', ('corner','wall','freeze','deep'), 'e0_deadlock_types.csv')]:
                for value in values:
                    stat=_binary(selected,lambda r:r.get(field)==value)
                    tables[filename].append(dict(stat,condition=condition,**{field:value},count=sum(r.get(field)==value for r in selected),rate=stat['mean']))
        tables['e0_detail.csv']=rows
        tables['e0_score_ladder.csv']=_ladder(rows,'success','img_warehouse_line')
    elif task=='E12':
        for prefix,metric,alias in [('e1','object','accuracy'),('e2','position','exact')]:
            acc=_conditions(rows,conditions,metric,expected)
            for r in acc:
                r[alias]=r['mean']
                if prefix=='e1':r['analysis_role']='CHECK_ONLY' if r['condition'].startswith('text') else 'PRIMARY_IMAGE'
            tables[prefix+'_accuracy.csv']=acc
            tables[prefix+'_effects.csv']=_effects(rows,_factor_comparisons(),metric,expected)
            tables[prefix+'_by_size.csv']=_strata(rows,conditions,'n',metric,alias,(6,8,10,12))
            tables[prefix+'_detail.csv']=rows
        tables['e1_confusion.csv']=_confusion(rows,conditions,CATEGORIES,'category','pred_object')
        # Reference score_e2.py bins d0 in pairs capped at 16 (16 = 16+); raw d0 stays in its own table.
        binned=[dict(r,d0=d0_bin(r['d0']),d0_raw=r['d0']) for r in rows if r.get('d0') is not None]
        tables['e2_by_d0.csv']=[dict(r,d0_bin=D0_BIN_LABELS[r['d0']]) for r in _strata(binned,conditions,'d0','position','exact',D0_BINS)]
        tables['e2_by_d0_raw.csv']=_strata(rows,conditions,'d0','position','exact',range(23))
        tables['e2_cross_e1.csv']=[]
        tables['e2_errorhist.csv']=[]
        tables['e2_coordinate_errors.csv']=[]
        for accuracy in tables['e2_accuracy.csv']:
            condition=accuracy['condition']; selected=[r for r in rows if r['condition']==condition]
            right=[r for r in selected if r['object']]
            wrong=[r for r in selected if not r['position']]
            # score_e2.py: wrong = not exact and not parse_fail; parse_fail is an unparseable position (manhattan None).
            valid_wrong=[r for r in wrong if r.get('manhattan') is not None]
            for name,metric in [('row_ok','row'),('col_ok','column')]:
                stat=_stats(selected,metric);accuracy[name]=stat['mean'];accuracy[name+'_low']=stat['low'];accuracy[name+'_high']=stat['high']
            off=_binary(valid_wrong,lambda r:r.get('manhattan')==1)
            alloff=_binary(wrong,lambda r:r.get('manhattan')==1)
            invalid=sum(r.get('manhattan') is None for r in selected)
            accuracy.update(off1_share_of_errors=off['mean'],
                            off1_share_of_errors_ci_low=off['low'],off1_share_of_errors_ci_high=off['high'],
                            off1_share_all_errors=alloff['mean'],
                            off1_share_all_errors_ci_low=alloff['low'],off1_share_all_errors_ci_high=alloff['high'],
                            valid_coordinate_errors=len(valid_wrong),all_coordinate_errors=len(wrong),
                            parse_fail=invalid,invalid_coordinates=invalid)
            conditional=_stats(right,'position');joint=_stats(selected,'joint')
            tables['e2_cross_e1.csv'].append(dict(conditional, condition=condition,
                object_correct_items=len(right),position_also_correct=conditional['mean'],
                position_also_correct_count=sum(r['position'] for r in right),
                joint_accuracy=joint['mean'],joint_low=joint['low'],joint_high=joint['high'],total_items=len(selected)))
            tables['e2_coordinate_errors.csv'].append(dict(accuracy))
            counts=Counter((r.get('dr'),r.get('dc')) for r in selected if r.get('dr') is not None and r.get('dc') is not None)
            for (dr,dc),count in sorted(counts.items()):
                tables['e2_errorhist.csv'].append(dict(condition=condition,dr=dr,dc=dc,manhattan=abs(dr)+abs(dc),count=count,
                    valid_coordinates=sum(counts.values()),total_items=len(selected)))
        for field in ('category','query_quadrant'):
            for metric in ('object','position','joint'):
                tables[f'e12_{metric}_by_{field}.csv']=_strata(rows,conditions,field,metric,metric)
    else:
        tables['e3_type_acc.csv']=[]
        for condition in conditions:
            for typ in ('ALL',*TYPES):
                selected=[r for r in rows if r['condition']==condition and (typ=='ALL' or r.get('true_type')==typ)]
                stat=_stats(selected,'type')
                tables['e3_type_acc.csv'].append(dict(stat,condition=condition,true_type=typ,type_acc=stat['mean']))
        tables['e3_confusion.csv']=_confusion(rows,conditions,TYPES,'true_type','pred_type')
        tables['e3_confusion_diff.csv']=[]
        matrix={(r['condition'],r['truth'],r['pred']):r for r in tables['e3_confusion.csv']}
        for truth,pred in product(TYPES,(*TYPES,'INVALID')):
            image=matrix['image',truth,pred];text=matrix['text',truth,pred]
            cell_rows=[dict(r,_cell=int(r.get('pred_type','INVALID')==pred)) for r in rows if r.get('true_type')==truth]
            cell_cases={r['base_case_id'] for r in cell_rows}
            cell_diff=paired(cell_rows,{'image':1,'text':-1},'_cell',expected_cases=cell_cases)
            tables['e3_confusion_diff.csv'].append(dict(truth=truth,pred=pred,image_count=image['count'],text_count=text['count'],
                image_denominator=image['truth_count'],text_denominator=text['truth_count'],
                image_rate=image['row_rate'],text_rate=text['row_rate'],
                paired_diff=cell_diff['mean'],paired_ci_low=cell_diff['low'],paired_ci_high=cell_diff['high'],
                paired_cases=cell_diff['paired_cases'],missing_observed_truth_pairs=cell_diff['missing_cases'],
                image_minus_text=image['row_rate']-text['row_rate'] if image['row_rate'] is not None and text['row_rate'] is not None else None,
                normalization='per-condition row rate over observed true-type rows; unmatched rows retained'))
        tables['e3_start_effect.csv']=[];tables['e3_combos.csv']=[];tables['e3_consistency.csv']=[]
        for condition in conditions:
            selected=[r for r in rows if r['condition']==condition]
            for flag in (0,1):
                subset=[r for r in selected if r['start']==flag];stat=_stats(subset,'type')
                tables['e3_start_effect.csv'].append(dict(stat,condition=condition,start=flag,type_acc=stat['mean'],total_items=len(selected)))
            for start,typ,end in product((0,1),repeat=3):
                stat=_binary(selected,lambda r:(r['start'],r['type'],r['end'])==(start,typ,end))
                tables['e3_combos.csv'].append(dict(stat,condition=condition,start_ok=start,type_ok=typ,end_ok=end,
                    count=sum((r['start'],r['type'],r['end'])==(start,typ,end) for r in selected),share=stat['mean']))
            stat=_stats(selected,'consistent');tables['e3_consistency.csv'].append(dict(stat,condition=condition,consistent=stat['mean']))
        tables['e3_effects.csv']=sum((_effects(rows,[('image-text',{'image':1,'text':-1})],metric,expected)
                                    for metric in ('type','start','end','joint','consistent')),[])
        by_case=defaultdict(dict)
        for r in rows:by_case[r['base_case_id']][r['condition']]=r
        both={case for case,by in by_case.items() if all(c in by and by[c]['start'] for c in conditions)}
        tables['e3_both_start_cases.csv']=[dict(base_case_id=case,image_sample_id=by_case[case]['image']['sample_id'],text_sample_id=by_case[case]['text']['sample_id']) for case in sorted(both)]
        tables['e3_both_start_effects.csv']=_effects([r for r in rows if r['base_case_id'] in both],
            [('image-text|both-start-correct',{'image':1,'text':-1})],'type',both)
        tables['e3_score_ladder.csv']=_ladder(rows,'type','image')
        tables['e3_detail.csv']=rows
    summary=dict(task=task,expected_cases=len(expected),observed_rows=len(rows),
                 expected_rows=len(expected)*len(conditions),tables={name:len(value) for name,value in tables.items()},
                 bootstrap_unit='board_id',bootstrap_replicates=10000,
                 note='Scored primary rows only; full report generation never dispatches model requests.')
    return tables,summary
