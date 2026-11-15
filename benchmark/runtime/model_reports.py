"""Offline, provenance-preserving four-tier model reports.

``aggregate_model_reports(task, runs, expected_cases, model_registry=...)`` returns
(tables, summary), without reading files, rescoring, or dispatching inference.
Each run is ``{'metadata': {...}, 'rows': [scored primary rows]}``. Required
metadata: run_id, model_id; revision and actual_generation are preserved even
when unavailable. Registry entries are explicit human confirmations keyed by
model_id: {role: 'pure_text'|'vlm', confirmed: True, family_id, pairing_id}.
Names are never used to infer role or family. A nonempty comparison_config must
record the common dataset, protocol, scorer, and other comparison settings.
Differences in that object or actual generation settings prohibit comparisons.
Runs are always separate estimates; the function never pools their outcomes.
"""
import json
import math
from collections import defaultdict
from itertools import product
from .statistics import cluster_ci

DEFAULT_METRICS = {'E0': ('success',), 'E12': ('object', 'position', 'joint'),
                   'E3': ('type',), 'E4': ('strict_final_exact',)}
ALLOWED_METRICS = {'E0': {'success'}, 'E12': {'object','position','joint','row','column'},
                   'E3': {'type','start','end','joint','consistent'},
                   'E4': {'strict_final_exact','strict_trajectory_exact','strict_start','start',
                          'manual_final_exact','manual_trajectory_exact'}}
CONDITIONS = {'E0': ('text','img_warehouse_line','img_warehouse_noline','img_flat_line','img_flat_noline'),
              'E12': ('text','text_ruler') + tuple('img_'+s+'_'+g+r for s,g,r in
                       product(('flat','warehouse'),('line','noline'),('','_ruler'))),
              'E3': ('text','image'), 'E4': ('text','text_ruler','image','image_ruler')}
IMAGE = {'E0':'img_warehouse_line', 'E12':'img_warehouse_line', 'E3':'image', 'E4':'image'}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',',':'), allow_nan=False)


def _estimate(rows, metric, expected):
    valid = [r for r in rows if r.get(metric) is not None]
    groups = defaultdict(list)
    for row in valid:
        value = row[metric]
        if not isinstance(value, (int,float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('INVALID_MODEL_METRIC:'+metric)
        groups[row['board_id']].append(value)
    stat = cluster_ci(groups, n_boot=10000)
    observed = len({r['base_case_id'] for r in rows})
    complete = bool(expected) and observed == len(expected) and len(valid) == len(expected)
    status = 'NOT_RUN' if not rows else 'COMPLETE' if complete else 'PARTIAL'
    return dict(stat, observed_mean=stat['mean'], final_mean=stat['mean'] if complete else None,
                final_ci_low=stat['low'] if complete else None, final_ci_high=stat['high'] if complete else None,
                ci_low=stat['low'], ci_high=stat['high'], n_items=len(rows), n_scored=len(valid),
                observed_cases=observed, expected_cases=len(expected), missing_cases=len(expected)-observed,
                unscored_cases=len(rows)-len(valid), coverage=observed/len(expected) if expected else None,
                status=status, cluster_unit='board_id',
                error_rows=sum(bool(r.get('invalid')) or bool(r.get('error_category')) or
                               r.get('response_status') not in (None,'COMPLETED') for r in rows))


def _compatibility(left, right):
    a,b=left['metadata'],right['metadata']
    if not a.get('family_id') or not b.get('family_id'):
        return 'NOT_COMPARABLE_MISSING_FAMILY'
    if a['family_id'] != b['family_id']:
        return 'NOT_COMPARABLE_DIFFERENT_FAMILY'
    if not a.get('pairing_id') or a.get('pairing_id') != b.get('pairing_id'):
        return 'NOT_COMPARABLE_MISSING_PAIRING'
    if not a.get('comparison_config') or not b.get('comparison_config') or a.get('actual_generation') is None or b.get('actual_generation') is None:
        return 'NOT_COMPARABLE_MISSING_CONFIG'
    if a.get('heterogeneous_actual_generation') or b.get('heterogeneous_actual_generation'):
        return 'NOT_COMPARABLE_CONFIG'
    if _canonical(a['comparison_config']) != _canonical(b['comparison_config']) or _canonical(a['actual_generation']) != _canonical(b['actual_generation']):
        return 'NOT_COMPARABLE_CONFIG'
    return 'COMPARABLE'


def _difference(left, right, lc, rc, metric, expected):
    status = _compatibility(left,right)
    result = dict(left_run_id=left['metadata']['run_id'],right_run_id=right['metadata']['run_id'],
                  left_model_id=left['metadata']['model_id'],right_model_id=right['metadata']['model_id'],
                  left_revision=left['metadata'].get('revision'),right_revision=right['metadata'].get('revision'),
                  left_actual_generation=left['metadata'].get('actual_generation'),
                  right_actual_generation=right['metadata'].get('actual_generation'),
                  left_condition=lc,right_condition=rc,metric=metric,comparison_status=status,
                  mean=None,observed_mean=None,final_mean=None,low=None,high=None,
                  ci_low=None,ci_high=None,paired_cases=0,missing_cases=len(expected),
                  cluster_unit='board_id',bootstrap_replicates=10000,status='NOT_COMPARABLE')
    if status != 'COMPARABLE':return result
    a={r['base_case_id']:r for r in left['rows'] if r['condition']==lc}
    b={r['base_case_id']:r for r in right['rows'] if r['condition']==rc}
    paired=[]
    for case in sorted(expected):
        if case not in a or case not in b or a[case].get(metric) is None or b[case].get(metric) is None:continue
        if a[case]['board_id'] != b[case]['board_id']:raise ValueError('MODEL_PAIR_BOARD_MISMATCH')
        paired.append(dict(base_case_id=case,board_id=a[case]['board_id'],difference=a[case][metric]-b[case][metric]))
    groups=defaultdict(list)
    for row in paired:groups[row['board_id']].append(row['difference'])
    stat=cluster_ci(groups,n_boot=10000)
    result.update(stat,observed_mean=stat['mean'],final_mean=stat['mean'] if len(paired)==len(expected) and expected else None,
                  ci_low=stat['low'],ci_high=stat['high'],paired_cases=len(paired),missing_cases=len(expected)-len(paired),
                  status='NOT_RUN' if not paired else 'COMPLETE' if len(paired)==len(expected) else 'PARTIAL')
    return result


def aggregate_model_reports(task, runs, expected_cases, *, model_registry=None, metrics=None):
    """Return separate per-run scores, ladders, comparisons, and provenance.

    ``mean`` and confidence intervals describe observed scored rows only;
    ``final_mean`` remains null until the full expected condition is scored.
    Error responses remain ordinary scored rows, including zero-credit errors.
    E4 ruler and no-ruler ladders are separate, as are strict/manual metrics.
    """
    if task not in DEFAULT_METRICS:raise ValueError('MODEL_REPORT_TASK:'+str(task))
    metrics=tuple(DEFAULT_METRICS[task] if metrics is None else metrics)
    if not metrics or len(metrics)!=len(set(metrics)) or not set(metrics)<=ALLOWED_METRICS[task]:
        raise ValueError('MODEL_REPORT_METRICS')
    expected=set(expected_cases); registry=model_registry or {}; prepared=[]; run_ids=set()
    tables={name:[] for name in ('model_runs.csv','model_scores.csv','model_score_ladder.csv','model_comparisons.csv')}
    for run in runs:
        meta=dict(run['metadata']); rows=[dict(r) for r in run['rows']]
        if not meta.get('run_id') or not meta.get('model_id'):raise ValueError('MISSING_MODEL_RUN_METADATA')
        if meta['run_id'] in run_ids:raise ValueError('DUPLICATE_MODEL_RUN_ID')
        run_ids.add(meta['run_id']); entry=registry.get(meta['model_id'],{})
        confirmed=entry.get('confirmed') is True and entry.get('role') in ('pure_text','vlm')
        meta.update(model_role=entry.get('role') if confirmed else None,
                    role_status='CONFIRMED' if confirmed else 'UNCONFIRMED_ROLE',
                    family_id=entry.get('family_id') if confirmed else None,
                    pairing_id=entry.get('pairing_id') if confirmed else None)
        seen=set(); actual=set()
        if meta.get('actual_generation') is not None:actual.add(_canonical(meta['actual_generation']))
        for row in rows:
            key=(row['base_case_id'],row['condition'])
            if key in seen:raise ValueError('DUPLICATE_MODEL_CASE_CONDITION')
            seen.add(key)
            if row['base_case_id'] not in expected:raise ValueError('UNKNOWN_MODEL_CASE')
            if row['condition'] not in CONDITIONS[task]:raise ValueError('UNKNOWN_MODEL_CONDITION')
            if not row.get('board_id'):raise ValueError('MISSING_MODEL_BOARD_ID')
            if row.get('repeat',0) != 0:raise ValueError('MODEL_REPORT_PRIMARY_REPEAT_ONLY')
            if meta['model_role']=='pure_text' and not row['condition'].startswith('text'):
                raise ValueError('PURE_TEXT_MODEL_IMAGE_CONDITION')
            for field in ('run_id','model_id','revision'):
                if row.get(field) is not None and row[field]!=meta.get(field):raise ValueError('MODEL_ROW_METADATA_MISMATCH:'+field)
            if row.get('actual_generation') is not None:actual.add(_canonical(row['actual_generation']))
        meta['heterogeneous_actual_generation']=len(actual)>1
        meta['actual_generation_observed']=[json.loads(v) for v in sorted(actual)]
        prepared.append(dict(metadata=meta,rows=rows)); tables['model_runs.csv'].append(dict(meta,observed_rows=len(rows)))
        for metric,condition in product(metrics,CONDITIONS[task]):
            selected=[r for r in rows if r['condition']==condition]
            score=dict(meta,metric=metric,condition=condition,**_estimate(selected,metric,expected))
            tables['model_scores.csv'].append(score)
    # Registry members without evidence define missing slots, never completed scores.
    groups=defaultdict(list)
    for run in prepared:
        m=run['metadata'];groups[m.get('pairing_id') or 'unpaired:'+m['model_id']].append(run)
    for model,entry in registry.items():
        if entry.get('confirmed') is True and entry.get('role') in ('pure_text','vlm'):
            groups.setdefault(entry.get('pairing_id') or 'unpaired:'+model,[])
    if not groups:groups['unassigned']=[]
    for pairing_id,members in sorted(groups.items()):
        rulers=(False,True) if task in ('E12','E4') else (False,)
        for metric,ruler in product(metrics,rulers):
            suffix='_ruler' if ruler else ''; text='text'+suffix; image=IMAGE[task]+suffix
            tables['model_score_ladder.csv'].append(dict(pairing_id=pairing_id,metric=metric,ruler=ruler,
                tier='algorithm',label='Algorithm',condition=None,mean=1.0,observed_mean=1.0,final_mean=1.0,
                low=1.0,high=1.0,ci_low=1.0,ci_high=1.0,n_items=None,status='REFERENCE_CEILING'))
            for tier,role,condition in [('text_model_text','pure_text',text),('vlm_text','vlm',text),('vlm_image','vlm',image)]:
                matching=[r for r in members if r['metadata']['model_role']==role]
                for member in matching:
                    score=next(s for s in tables['model_scores.csv'] if s['run_id']==member['metadata']['run_id'] and s['metric']==metric and s['condition']==condition)
                    tables['model_score_ladder.csv'].append(dict(score,tier=tier,label=tier,ruler=ruler))
                if not matching:
                    unknown=any(r['metadata']['role_status']=='UNCONFIRMED_ROLE' for r in members)
                    tables['model_score_ladder.csv'].append(dict(_estimate([],metric,expected),pairing_id=pairing_id,
                        metric=metric,ruler=ruler,tier=tier,label=tier,condition=condition,
                        status='UNCONFIRMED_ROLE' if unknown else 'NOT_RUN'))
            vlms=[r for r in members if r['metadata']['model_role']=='vlm']
            pure=[r for r in members if r['metadata']['model_role']=='pure_text']
            for vlm in vlms:
                tables['model_comparisons.csv'].append(dict(_difference(vlm,vlm,image,text,metric,expected),comparison='vlm_image-minus-vlm_text',ruler=ruler,pairing_id=pairing_id))
                for language in pure:
                    for condition,label in ((text,'vlm_text-minus-pure_text'),(image,'vlm_image-minus-pure_text')):
                        tables['model_comparisons.csv'].append(dict(_difference(vlm,language,condition,text,metric,expected),comparison=label,ruler=ruler,pairing_id=pairing_id))
    summary=dict(task=task,expected_cases=len(expected),run_count=len(prepared),metrics=list(metrics),
        bootstrap_unit='board_id',bootstrap_replicates=10000,score_unit='fraction',algorithm_reference_percent=100,
        role_registry_required=True,observed_rows=sum(len(r['rows']) for r in prepared),
        run_ids=sorted(run_ids),tables={k:len(v) for k,v in tables.items()},
        note='Offline scored primary rows only. Runs are never pooled. Partial observed estimates are not final results.')
    return tables,summary
