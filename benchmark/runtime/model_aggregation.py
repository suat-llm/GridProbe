"""Read saved *real* reports and publish a separate offline model comparison.

This adapter never imports a runner or rescores responses. Source reports and
public data are read-only. All writes are confined to reports/real/<task>/models.
"""
import csv
import html
import json
import math
from pathlib import Path

from .model_reports import aggregate_model_reports, ALLOWED_METRICS

THINKING_MODEL='Qwen/Qwen3-VL-8B-Thinking'
JSON_FIELDS={'actual_generation','comparison_config','e4_observed_prefix','e4_manual',
             'truth','step_exact','prefix_survival','processed_image_sizes','original_image_sizes',
             'image_grid_thw','report_run_ids','report_model_ids','pred_trajectory','pred_position'}
NUMBER_FIELDS=set.union(*ALLOWED_METRICS.values()) | {'repeat','n','m','k','h','p_star','d0','attempt',
    'seed','input_tokens','output_tokens','elapsed_seconds','wall_seconds','visual_tokens','strict_start'}
BOOL_FIELDS={'invalid','truncated','model_role_confirmed','role_confirmed','independent_final','constructed'}
NULL_TEXT={'','null','None'}


def _json(path):
    with path.open(encoding='utf-8-sig') as stream:return json.load(stream)


def _cell(key,value):
    if value is None or value in NULL_TEXT:return None
    if key in JSON_FIELDS:
        try:return json.loads(value)
        except (ValueError,TypeError) as exc:raise ValueError('INVALID_SAVED_JSON:'+key) from exc
    if key in NUMBER_FIELDS:
        try:
            number=float(value)
            if not math.isfinite(number):raise ValueError('nonfinite')
            return int(number) if number.is_integer() else number
        except (ValueError,TypeError) as exc:raise ValueError('INVALID_SAVED_NUMBER:'+key) from exc
    if key in BOOL_FIELDS:
        if value in ('true','True','1'):return True
        if value in ('false','False','0'):return False
        raise ValueError('INVALID_SAVED_BOOLEAN:'+key)
    return value


def _unique(values,field):
    clean=[v for v in values if v is not None and v not in ('','None','null')]
    serialized={json.dumps(v,sort_keys=True,ensure_ascii=False) for v in clean}
    if len(serialized)>1:raise ValueError('MIXED_SAVED_RUN_METADATA:'+field)
    return clean[0] if clean else None


def _read_run(directory,task,public):
    metrics=_json(directory/'metrics.json')
    provenance=metrics.get('analysis_provenance',{})
    if metrics.get('task',task)!=task:raise ValueError('SAVED_REPORT_TASK_MISMATCH')
    if metrics.get('source',provenance.get('source'))!='real':raise ValueError('MOCK_OR_UNCONFIRMED_SAVED_REPORT')
    if provenance.get('source') not in (None,'real'):raise ValueError('MOCK_SAVED_PROVENANCE')
    rows=[];seen=set()
    # Scored final strings can exceed csv's small default field bound.
    csv.field_size_limit(max(csv.field_size_limit(),16*1024*1024))
    with (directory/'per-item.csv').open(encoding='utf-8-sig',newline='') as stream:
        for record in csv.DictReader(stream):
            row={key:_cell(key,value) for key,value in record.items()}
            sample=row.get('sample_id')
            if sample in seen:raise ValueError('DUPLICATE_SAVED_SAMPLE:'+str(sample))
            seen.add(sample)
            if sample not in public:raise ValueError('UNKNOWN_SAVED_SAMPLE:'+str(sample))
            q=public[sample];condition=q.get('condition')
            condition=condition.get('name') if isinstance(condition,dict) else condition
            if row.get('base_case_id')!=q['base_case_id'] or condition is not None and row.get('condition')!=condition:
                raise ValueError('SAVED_SAMPLE_DATASET_MISMATCH:'+sample)
            if row.get('source') not in (None,'real') or row.get('report_source') not in (None,'real'):
                raise ValueError('MOCK_SAVED_ROW')
            if row.get('repeat') not in (None,0):raise ValueError('SAVED_REPORT_PRIMARY_REPEAT_ONLY')
            row['repeat']=0
            if task=='E4':
                observed=row.get('e4_observed_prefix')
                if observed is not None and not isinstance(observed,dict):raise ValueError('INVALID_SAVED_E4_OBSERVED_PREFIX')
                # These are stored diagnostic values, not new scorer outputs.
                # Current scorer saves diagnostic_final_exact. No trajectory
                # counterpart exists in the current observed-prefix schema.
                row['manual_final_exact']=observed.get('diagnostic_final_exact') if observed else None
                row['manual_trajectory_exact']=None
            rows.append(row)
    metadata={}
    for field,plural in [('run_id','run_ids'),('model_id','model_ids'),('revision','revisions')]:
        metadata[field]=_unique([r.get(field) for r in rows]+provenance.get(plural,[]),field)
    if not metadata['run_id'] and not metadata['model_id'] and not rows:return None
    if not metadata['run_id'] or not metadata['model_id']:raise ValueError('MISSING_SAVED_RUN_IDENTITY')
    metadata['source']='real';metadata['analysis_provenance']=provenance
    metadata['execution_state']=metrics.get('execution_state')
    # Preserve actual settings and fingerprints; never fabricate missing settings.
    generations=[r['actual_generation'] for r in rows if r.get('actual_generation') is not None]
    unique={json.dumps(v,sort_keys=True) for v in generations}
    metadata['actual_generation']=generations[0] if len(unique)==1 and len(generations)==len(rows) else None
    for field in ('input_freeze_sha256','code_build_sha256','protocol_id','input_manifest_version','resolved_config_fingerprint','score_version'):
        metadata[field]=_unique([r.get(field) for r in rows],field)
    explicit=provenance.get('comparison_config',metrics.get('comparison_config'))
    explicit=_unique([explicit]+[r.get('comparison_config') for r in rows],'comparison_config')
    if explicit is not None:
        if not isinstance(explicit,dict):raise ValueError('INVALID_SAVED_COMPARISON_CONFIG')
        metadata['comparison_config']=explicit
    elif all(metadata.get(k) for k in ('input_freeze_sha256','code_build_sha256','protocol_id','resolved_config_fingerprint')):
        metadata['comparison_config']={k:metadata[k] for k in ('input_freeze_sha256','code_build_sha256','protocol_id','resolved_config_fingerprint','score_version')}
    else:metadata['comparison_config']=None
    metadata['configuration_status']='RECORDED' if metadata['comparison_config'] and metadata['actual_generation'] is not None else 'MISSING_COMPARISON_CONFIG'
    return dict(metadata=metadata,rows=rows)


def _write_csv(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row)) or ['status']
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict,tuple)) else v for k,v in row.items()})


def _page(task,tables,summary):
    escape=lambda value:html.escape(str(value))
    tiers={'algorithm':'算法参考上限','text_model_text':'纯文本模型＋文本','vlm_text':'多模态模型＋文本','vlm_image':'多模态模型＋主图像'}
    def percent(value):return '—' if value is None else f'{value*100:.2f}%'
    parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        '<title>'+escape(task)+' 多模型四档比较</title>',
        '<style>body{font:16px/1.6 system-ui,sans-serif;max-width:1400px;margin:32px auto;padding:0 20px;color:#182230;background:#f6f8fb}table{border-collapse:collapse;background:white;width:100%}th,td{border:1px solid #d6deea;padding:9px;text-align:left;vertical-align:top}th{background:#e8eef6}code{overflow-wrap:anywhere}h1{font-size:28px}.scroll{overflow-x:auto}small{color:#526174}</style>',
        '<h1>'+escape(task)+' 多模型四档比较</h1>',
        '<p>仅汇总已保存的真实运行报告。模型与运行分别统计；算法 100% 为参考上限。部分运行的观察值可见，正式成绩保持空值。缺失实验显示 NOT_RUN；角色未确认显示 UNCONFIRMED_ROLE。</p>',
        '<p>预期逻辑样本：'+str(summary['expected_cases'])+'；独立运行：'+str(summary['run_count'])+'。置信区间按 board_id 聚类，bootstrap 10,000 次。</p>']
    if task=='E4':parts.append('<p>严格终点／轨迹与手册终点指标分别呈现。手册终点取已存 e4_observed_prefix.diagnostic_final_exact，分母为该条件全部已评分主样本（含起点错误）；原手册按起点正确筛选的条件终点表另行保留。当前未保存手册轨迹指标，保持空值。标尺与无标尺条件分别比较。</p>')
    parts.append('<div class="scroll"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in ('档位','配对组','指标','标尺','模型／版本','运行','条件','观察成绩','95% CI','正式成绩','覆盖','状态'))+'</tr></thead><tbody>')
    for row in tables['model_score_ladder.csv']:
        reference=row['tier']=='algorithm'
        ci='—' if row.get('ci_low') is None else percent(row['ci_low'])+' – '+percent(row['ci_high'])
        cells=[tiers[row['tier']],row.get('pairing_id','—'),row['metric'],'有' if row.get('ruler') else '无',
               (row.get('model_id') or '—')+' / '+(row.get('revision') or '—'),row.get('run_id') or '—',row.get('condition') or '—',
               percent(row.get('observed_mean')),ci,percent(row.get('final_mean')),
               '参考' if reference else str(row.get('observed_cases',0))+'/'+str(row.get('expected_cases',0)),row['status']]
        parts.append('<tr>'+''.join('<td>'+escape(c)+'</td>' for c in cells)+'</tr>')
    parts.append('</tbody></table></div><h2>比较有效性</h2><ul>')
    for row in tables['model_comparisons.csv']:
        text=f"{row['comparison']} · {row['left_run_id']} / {row['right_run_id']} · {row['metric']} · {row['comparison_status']} · 已配对 {row['paired_cases']} · 观察差值 {percent(row.get('mean'))}"
        parts.append('<li>'+escape(text)+'</li>')
    parts.append('</ul><p>配置、家族或配对信息缺失时，不生成可比较的差值。参数与来源见运行表。</p><ul>')
    parts.extend('<li><a href="'+escape(name)+'">'+escape(name)+'</a></li>' for name in (*tables,'summary.json'))
    parts.append('</ul></html>');return '\n'.join(parts)


def aggregate_saved_reports(root, task, report_directories=None, model_registry=None):
    """Write six derived artifacts and return summary; all inputs stay unchanged.

    Exact duplicate report aliases for one run are counted once and recorded.
    Conflicting snapshots for the same run are rejected rather than merged.
    """
    root=Path(root).resolve()
    if task not in ALLOWED_METRICS:raise ValueError('MODEL_REPORT_TASK:'+str(task))
    public_path=root/'data/public'/f'{task}.jsonl'
    public={}
    with public_path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if not line.strip():continue
            question=json.loads(line);sample=question['sample_id']
            if sample in public:raise ValueError('DUPLICATE_PUBLIC_SAMPLE')
            public[sample]=question
    expected={q['base_case_id'] for q in public.values()}
    source=root/'reports/real'/task
    if report_directories is None:
        directories=([source] if (source/'metrics.json').is_file() or (source/'per-item.csv').is_file() else [])
        directories+=sorted(p for p in (source/'runs').glob('*') if p.is_dir())
    else:
        directories=[Path(p) if Path(p).is_absolute() else root/Path(p) for p in report_directories]
    runs=[];identities={};aliases=[];skipped=[];input_directories=[]
    for directory in dict.fromkeys(d.resolve() for d in directories):
        if not (directory/'metrics.json').is_file() or not (directory/'per-item.csv').is_file():
            raise ValueError('INCOMPLETE_SAVED_REPORT:'+str(directory))
        run=_read_run(directory,task,public);input_directories.append(str(directory))
        if run is None:skipped.append(dict(directory=str(directory),reason='NO_MODEL_EVIDENCE'));continue
        run_id=run['metadata']['run_id']
        # Analysis timestamps and storage locations can differ for the same
        # snapshot; scored rows and experiment metadata must be identical.
        identity=dict(metadata={k:v for k,v in run['metadata'].items() if k!='analysis_provenance'},
                      rows=sorted(run['rows'],key=lambda r:r['sample_id']))
        signature=json.dumps(identity,sort_keys=True,ensure_ascii=False)
        if run_id in identities:
            if identities[run_id]!=signature:raise ValueError('CONFLICTING_SAVED_RUN:'+run_id)
            aliases.append(dict(run_id=run_id,directory=str(directory)));continue
        identities[run_id]=signature;runs.append(run)
    if model_registry is None:
        registry_path=root/'configs/models.json'
        saved_registry=_json(registry_path) if registry_path.is_file() else {}
        registry=dict(saved_registry.get('models',saved_registry))
    else:registry=dict(model_registry.get('models',model_registry))
    # The previous formal Thinking run is the only preconfirmed legacy role.
    # No family or pairing is fabricated for it.
    if any(run['metadata']['model_id']==THINKING_MODEL for run in runs):
        registry.setdefault(THINKING_MODEL,dict(role='vlm',confirmed=True,legacy_confirmation=True))
    requested_metrics=['strict_final_exact','strict_trajectory_exact','manual_final_exact','manual_trajectory_exact'] if task=='E4' else None
    tables,summary=aggregate_model_reports(task,runs,expected,model_registry=registry,metrics=requested_metrics)
    output=source/'models'
    summary.update(output_directory=str(output),input_report_directories=input_directories,
        expected_cases_source=str(public_path),duplicate_report_aliases=aliases,skipped_reports=skipped,
        source='real',network_calls=0,model_calls=0,
        e4_manual_mapping={'manual_final_exact':'e4_observed_prefix.diagnostic_final_exact',
                           'manual_trajectory_exact':None,
                           'denominator':'all scored primary rows per condition, including incorrect starts; not the start_ok-conditioned manual table'} if task=='E4' else None)
    # Complete validation and computations precede any output mutation.
    output.mkdir(parents=True,exist_ok=True)
    for name,rows in tables.items():_write_csv(output/name,rows)
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (output/'index.html').write_text(_page(task,tables,summary),encoding='utf-8')
    return summary
