"""Supplemental manual-required SVG figures, reading report tables only.

render_manual draws from the table dictionaries analysis.py writes to CSV;
render_from_reports (scripts/plot_e*.py) reloads those reports/ CSVs instead.
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from html import escape
from pathlib import Path

COLORS=('#3278a1','#b25f26','#278657','#aa4e83','#6c64a5','#c08a19','#267d83','#9c6449','#475569','#c43d45')


def _text(x,y,text,size=13,**attributes):
    attrs=' '.join(f'{key.replace("_","-")}="{escape(str(value),quote=True)}"' for key,value in attributes.items())
    return f'<text x="{x}" y="{y}" font-size="{size}" {attrs}>{escape(str(text))}</text>'


def _svg(title,body,height=520,width=1100):
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="white"/><g font-family="system-ui,sans-serif" fill="#222">'+_text(24,30,title,18)+body+'</g></svg>'


def _bars(title,rows,label,value='mean'):
    body='' if rows else _text(200,100,'NOT_RUN / no eligible rows',16,fill='#777');height=max(160,100+len(rows)*38)
    for index,row in enumerate(rows):
        y=70+index*38;v=row.get(value);name=label(row)
        body+=_text(24,y+16,name,12)
        if v is None:
            body+=_text(400,y+16,'NOT_RUN / no eligible rows',12,fill='#777');continue
        width=590*max(0,min(1,v))
        body+=f'<rect x="400" y="{y}" width="590" height="22" fill="#eef1f4"/><rect x="400" y="{y}" width="{width}" height="22" fill="{COLORS[index%len(COLORS)]}"/>'
        low=row.get('low');high=row.get('high')
        if low is not None and high is not None:
            body+=f'<line x1="{400+590*low}" y1="{y+11}" x2="{400+590*high}" y2="{y+11}" stroke="#222" stroke-width="2"/>'
        body+=_text(1000,y+16,f'{v:.1%}',12)
    return _svg(title,body,height)


def _heatmap(title,rows,xfield,yfield,value,xvalues,yvalues,difference=False):
    lookup={(r[yfield],r[xfield]):r.get(value) for r in rows};body=''
    left=195;top=90;cw=115;ch=65
    for j,x in enumerate(xvalues):body+=_text(left+j*cw+cw/2,top-12,x,12,text_anchor='middle')
    for i,y in enumerate(yvalues):
        body+=_text(left-12,top+i*ch+40,y,12,text_anchor='end')
        for j,x in enumerate(xvalues):
            v=lookup.get((y,x));color='#eeeeee'
            if v is not None:
                strength=min(1,abs(v));base=(190,64,60) if difference and v<0 else (45,113,155)
                color='#'+''.join(f'{int(255+(c-255)*strength):02x}' for c in base)
            body+=f'<rect x="{left+j*cw}" y="{top+i*ch}" width="{cw-2}" height="{ch-2}" fill="{color}"/>'
            body+=_text(left+j*cw+cw/2,top+i*ch+38,'—' if v is None else f'{v:.1%}',14,text_anchor='middle')
    body+=_text(24,top+len(yvalues)*ch+35,'No eligible data: —; INVALID is retained in the denominator. '+('Signed row-rate difference (image minus text).' if difference else 'Cell values are observed rates.'),12)
    return _svg(title,body,max(230,top+len(yvalues)*ch+65))


def _natural(name):
    return tuple(int(part) if index%2 else part for index,part in enumerate(re.split(r'(\d+)',name)))


def _ceiling(rows,value,percent):
    return 1 if percent else max([float(r.get('high') or r.get(value) or 0) for r in rows]+[1])


def _panel(rows,xfield,value,group,percent,xs,ceiling,left=80,top=70,width=730,height=320,colors=None,tick_label=str):
    by=defaultdict(list)
    for row in rows:by[str(row.get(group,'ALL'))].append(row)
    lo=min(xs) if xs else 0;hi=max(xs) if xs else 1
    xpos=lambda x:left+(x-lo)/(hi-lo or 1)*width
    ypos=lambda v:top+height-height*v/ceiling
    body=f'<path d="M{left} {top} V{top+height} H{left+width}" fill="none" stroke="#888"/>'
    for tick in (0,.25,.5,.75,1):body+=_text(left-12,top+height+4-height*tick,(f'{tick:.0%}' if percent else f'{tick*ceiling:.2g}'),11,text_anchor='end')
    for tick in xs:
        if len(xs)<=12 or tick%2==0:body+=_text(xpos(tick),top+height+22,tick_label(tick),11,text_anchor='middle')
    for index,(name,values) in enumerate(sorted(by.items(),key=lambda item:_natural(item[0]))):
        color=(colors or {}).get(name,COLORS[index%len(COLORS)]);points=[]
        for row in sorted(values,key=lambda r:r[xfield]):
            v=row.get(value)
            if v is None:continue
            x=xpos(row[xfield]);y=ypos(v);points.append(f'{x},{y}')
            if row.get('low') is not None and row.get('high') is not None:
                body+=f'<line x1="{x}" x2="{x}" y1="{ypos(row["low"])}" y2="{ypos(row["high"])}" stroke="{color}" opacity=".45"/>'
            body+=f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"/>'
        if points:body+=f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2"/>'
        body+=_text(left+width+25,top+5+index*28,name,11,fill=color)
    if not any(r.get(value) is not None for r in rows):body+=_text(left+220,top+height//2,'NOT_RUN / no eligible rows',18,fill='#777')
    return body


def _lines(title,rows,xfield,value,group='condition',percent=True,tick_label=str,xtitle=None,notes=()):
    xs=sorted({r[xfield] for r in rows if r.get(xfield) is not None})
    body=_panel(rows,xfield,value,group,percent,xs,_ceiling(rows,value,percent),tick_label=tick_label)
    body+=_text(80,452,xtitle or xfield,14)+_text(80,485,'Observed rates with board bootstrap 95% intervals; missing cells are omitted.',12)
    for index,note in enumerate(notes):body+=_text(80,510+index*22,note,12)
    return _svg(title,body,520+22*len(notes))


def _facet_lines(title,facets,xfield,value,group,percent,note):
    """Vertically stacked panels sharing x values, y scale and series colors; empty panels say NOT_RUN."""
    rows=[r for _,facet_rows in facets for r in facet_rows]
    xs=sorted({r[xfield] for r in rows if r.get(xfield) is not None});ceiling=_ceiling(rows,value,percent)
    names=sorted({str(r.get(group,'ALL')) for r in rows},key=_natural)
    colors={name:COLORS[index%len(COLORS)] for index,name in enumerate(names)};body=''
    for index,(label,facet_rows) in enumerate(facets):
        top=60+index*290;body+=_text(24,top+18,label,14)
        body+=_panel(facet_rows,xfield,value,group,percent,xs,ceiling,top=top+40,height=200,colors=colors)
    bottom=60+len(facets)*290
    body+=_text(80,bottom+5,xfield,14)+_text(24,bottom+35,note,12)
    return _svg(title,body,bottom+60)


E4_FACETS=(('image','image (VLM, image_ruler)'),('text','text (VLM, text_ruler)'),('text_only_model','text-only model (pure-text LLM, text_ruler)'))


def _e4_facet(row,vlm_models,model_roles):
    """Image rows come from VLMs; text rows need a role from the caller, a confirmed row role, or the model's own image rows."""
    if str(row.get('condition','')).startswith('image'):return 'image'
    model=row.get('model');role=(model_roles or {}).get(model)
    if role is None and row.get('model_role') in ('pure_text','vlm') and True in (row.get('model_role_confirmed'),row.get('role_confirmed')):role=row['model_role']
    if role is None and model in vlm_models:role='vlm'
    return {'vlm':'text','pure_text':'text_only_model'}.get(role,'text_role_unconfirmed')


def _e4_deviation_facets(rows,model_roles=None):
    rows=[r for r in rows if r.get('h') is not None]
    vlm_models={r.get('model') for r in rows if str(r.get('condition','')).startswith('image')}
    several=len({r.get('model') for r in rows})>1
    series=[dict(r,series=(f'{r.get("model")} ' if several else '')+f'length {r["h"]}') for r in rows]
    by=defaultdict(list)
    for row in series:by[_e4_facet(row,vlm_models,model_roles)].append(row)
    facets=[(label,by[key]) for key,label in E4_FACETS]
    if by['text_role_unconfirmed']:facets.append(('text · model role unconfirmed (not assigned to VLM or text-only)',by['text_role_unconfirmed']))
    return facets


def _errors(title,rows,axis,panels=None):
    """Signed error histograms; panels=[(label, condition predicate)] pools conditions, else one panel per condition."""
    grouped=defaultdict(lambda:defaultdict(int))
    if panels is None:panels=[(condition,lambda c,condition=condition:c==condition) for condition in sorted({r['condition'] for r in rows})]
    for label,match in panels:
        grouped[label]
        for row in rows:
            if match(row['condition']):grouped[label][row[axis]]+=row['count']
    if not panels:return _svg(title,_text(200,150,'NOT_RUN / no valid coordinates',18),220)
    keys=sorted({error for counts in grouped.values() for error in counts});lo=min(keys,default=0);hi=max(keys,default=1);body=''
    for index,(label,_) in enumerate(panels):
        top=65+index*145;counts=grouped[label];maxcount=max(counts.values(),default=1)
        body+=_text(25,top,label,12)
        body+=f'<path d="M80 {top+12} V{top+104} H1000" fill="none" stroke="#aaa"/>'
        if not counts:body+=_text(400,top+70,'NOT_RUN / no valid coordinates',14,fill='#777')
        for error,count in sorted(counts.items()):
            x=100+(error-lo)/(hi-lo or 1)*850;height=count/maxcount*75
            body+=f'<rect x="{x}" y="{top+104-height}" width="16" height="{height}" fill="{COLORS[index%len(COLORS)]}"/>'
            body+=_text(x+8,top+120,error,10,text_anchor='middle')
        body+=_text(550,top+10,f'valid coordinate records={sum(counts.values())}; maximum bin count={maxcount}',11)
    return _svg(title,body,100+len(panels)*145)


def _stacks(title,rows):
    by=defaultdict(list)
    for row in rows:by[row['condition']].append(row)
    body=''
    for index,(condition,values) in enumerate(sorted(by.items())):
        y=70+index*48;x=300;body+=_text(24,y+18,condition,12)
        if all(r.get('rate') is None for r in values):body+=_text(x,y+18,'NOT_RUN',13);continue
        for j,row in enumerate(values):
            v=row.get('rate') or 0;width=700*v
            body+=f'<rect x="{x}" y="{y}" width="{width}" height="28" fill="{COLORS[j]}"><title>{escape(row["outcome"])}: {row["count"]}</title></rect>';x+=width
    for j,outcome in enumerate(('success','deadlock','unfinished','no_push','no_output')):
        body+=_text(24+j*177,100+len(by)*48,outcome,11,fill=COLORS[j])
    return _svg(title,body,140+len(by)*48)


E4_SERIES={'image':'image (VLM)','text':'text (VLM)','text_only_model':'text-only model','text_role_unconfirmed':'text (role unconfirmed)'}


def _fmt(value):
    return 'NA' if value is None else value if isinstance(value,str) else f'{value:.4g}'


def _e4_newerror_pooled(rows,slopes,model_roles=None):
    """Manual E4 Figure 2 as E4/score.py e4_curve_newerror: lengths pooled (h empty), one line per input, logistic slope noted."""
    vlm_models={r.get('model') for r in rows if str(r.get('condition','')).startswith('image')}
    pooled=[r for r in rows if r.get('h') is None];several=len({r.get('model') for r in pooled})>1
    label=lambda r:(f'{r.get("model")} ' if several else '')+E4_SERIES[_e4_facet(r,vlm_models,model_roles)]+f' · {r.get("condition")}'
    series=[dict(r,series=label(r)) for r in pooled];names={(r.get('model'),r.get('condition')):r['series'] for r in series}
    notes=[f"{names.get((s.get('model'),s.get('condition')),str(s.get('model'))+' '+str(s.get('condition')))}: "
           f"logistic new_error ~ t + length, coef_t={_fmt(s.get('coef_t'))}, 95% CI [{_fmt(s.get('ci_low'))}, {_fmt(s.get('ci_high'))}], {s.get('status')}"
           for s in slopes if s.get('metric')=='new_error_logistic_t_coefficient']
    return series,notes or ['e4_slope: no logistic new-error slope rows (NOT_RUN)']


SKIN_LABELS={'img_flat_line':'flat · grid','img_flat_noline':'flat · no grid','img_warehouse_line':'warehouse · grid (main skin)','img_warehouse_noline':'warehouse · no grid'}
E2_ERROR_PANELS=(('image, no row/column numbers (4 skins pooled)',lambda c:c.startswith('img_') and not c.endswith('_ruler')),
                 ('text, no row/column numbers',lambda c:c=='text'))


def _e1_skin_facets(rows):
    """Manual E1 figure: accuracy vs size, one line per skin; ruler absent / present in separate panels; text is check-only."""
    return [(label,[dict(r,series=SKIN_LABELS[r['condition'][:len(r['condition'])-len(ruler)]]) for r in rows
                    if r['condition'] in {c+ruler for c in SKIN_LABELS}])
            for ruler,label in (('','image, no row/column numbers'),('_ruler','image, with row/column numbers'))]


def render_manual(task,tables,out,source,model_roles=None):
    """Write supplemental SVGs and manual-charts.html; return relative filenames.

    model_roles optionally maps E4 model ids to 'vlm' or 'pure_text' for the text facets.
    """
    out=Path(out);out.mkdir(parents=True,exist_ok=True);paths=[]
    prefix='MOCK / NOT MODEL RESULTS' if source=='mock' else 'SAVED OBSERVATIONS / final scores require complete coverage'
    def save(name,svg):
        (out/name).write_text(svg,encoding='utf-8');paths.append(name)
    if task not in ('E0','E1','E2','E12','E3','E4'):raise ValueError('MANUAL_PLOT_TASK:'+str(task))
    if task=='E0':
        save('e0-score-ladder.svg',_bars(prefix+' · E0 score ladder',tables['e0_score_ladder.csv'],lambda r:r['label']))
        for condition in ('img_warehouse_line','text'):
            save('e0-grid-'+condition+'.svg',_heatmap(prefix+' · E0 '+condition,
                 [r for r in tables['e0_success_grid.csv'] if r['condition']==condition],'k','n','success',(1,2,3),(6,8,10)))
        save('e0-by-pstar.svg',_lines(prefix+' · E0 minimum pushes',tables['e0_by_pstar.csv'],'p_star','success'))
        save('e0-outcome-stacks.svg',_stacks(prefix+' · E0 five outcomes',tables['e0_outcomes_long.csv']))
        save('e0-deadlock-steps.svg',_bars(prefix+' · E0 confirmed deadlock step distribution',tables['e0_deadlock_steps.csv'],lambda r:f'{r["condition"]} step {r["dead_at"]}','rate'))
        save('e0-deadlock-types.svg',_bars(prefix+' · E0 deadlock subtype distribution',tables['e0_deadlock_types.csv'],lambda r:f'{r["condition"]} {r["dead_type"]}','rate'))
    if task in ('E1','E12'):
        labels=('wall','floor','goal','box','player')
        for condition in sorted({r['condition'] for r in tables['e1_confusion.csv']}):
            save('e1-confusion-'+condition+'.svg',_heatmap(prefix+' · E1 '+condition+(' (main skin)' if condition=='img_warehouse_line' else ''),
                 [r for r in tables['e1_confusion.csv'] if r['condition']==condition],'pred','truth','row_rate',(*labels,'INVALID'),labels))
        save('e1-by-size.svg',_facet_lines(prefix+' · E1 accuracy by size, one line per skin',_e1_skin_facets(tables['e1_by_size.csv']),
             'n','accuracy','series',True,'Text inputs are a check only and are not drawn. Board-bootstrap 95% intervals; an empty panel is NOT_RUN.'))
    if task in ('E2','E12'):
        save('e2-by-size.svg',_lines(prefix+' · E2 by size',tables['e2_by_size.csv'],'n','exact'))
        save('e2-by-d0.svg',_lines(prefix+' · E2 distance from upper-left',tables['e2_by_d0.csv'],'d0','exact',
             tick_label=lambda d:'16+' if d==16 else f'{d}-{d+1}',xtitle='d0 = (row-1)+(col-1), bins of 2 as in score_e2.py'))
        for axis,name in (('dr','row'),('dc','column')):
            save(f'e2-signed-{name}-errors.svg',_errors(prefix+f' · E2 signed {name} error: image vs text, no row/column numbers',
                 tables['e2_errorhist.csv'],axis,E2_ERROR_PANELS))
            save(f'e2-signed-{name}-errors-by-condition.svg',_errors(prefix+f' · E2 signed {name} error by input',tables['e2_errorhist.csv'],axis))
        save('e2-given-object-correct.svg',_bars(prefix+' · E2 P(position correct | object correct)',tables['e2_cross_e1.csv'],lambda r:f'{r["condition"]} eligible={r["object_correct_items"]}','position_also_correct'))
    if task=='E3':
        labels=('walk','wall','push','box_wall','box_box')
        save('e3-score-ladder.svg',_bars(prefix+' · E3 score ladder',tables['e3_score_ladder.csv'],lambda r:r['label']))
        for condition in ('image','text'):
            save('e3-confusion-'+condition+'.svg',_heatmap(prefix+' · E3 '+condition,
                 [r for r in tables['e3_confusion.csv'] if r['condition']==condition],'pred','truth','row_rate',(*labels,'INVALID'),labels))
        save('e3-confusion-difference.svg',_heatmap(prefix+' · E3 image minus text',tables['e3_confusion_diff.csv'],
             'pred','truth','image_minus_text',(*labels,'INVALID'),labels,True))
        save('e3-start-effect.svg',_bars(prefix+' · E3 conditioned on start correctness',tables['e3_start_effect.csv'],
             lambda r:f'{r["condition"]} start={r["start"]} n={r["n_items"]}','type_acc'))
        save('e3-type-accuracy.svg',_bars(prefix+' · E3 per-type accuracy',tables['e3_type_acc.csv'],lambda r:r['condition']+' '+r['true_type'],'type_acc'))
    if task=='E4':
        # Manual E4 Figure 1: mean deviation vs t, one line per length, faceted image / text / text-only model.
        save('e4-curve-deviation.svg',_facet_lines(prefix+' · E4 mean Manhattan deviation',
             _e4_deviation_facets(tables['e4_curve_deviation.csv'],model_roles),'t','mean','series',False,
             'One line per requested length; board-bootstrap 95% intervals. A facet with no rows is NOT_RUN.'))
        # Manual E4 Figure 2: new-error rate vs t with the e4_slope logistic t coefficient; per-length curves are supplementary.
        rows,notes=_e4_newerror_pooled(tables['e4_curve_newerror.csv'],tables['e4_slope.csv'],model_roles)
        save('e4-curve-newerror.svg',_lines(prefix+' · E4 new-error rate (lengths pooled)',rows,'t','mean',group='series',percent=True,notes=notes))
        rows=[dict(r,series=r['condition']+' h='+str(r['h'])) for r in tables['e4_curve_newerror.csv'] if r.get('h') is not None]
        save('e4-curve-newerror-by-length.svg',_lines(prefix+' · E4 new-error rate by requested length',rows,'t','mean',group='series',percent=True))
        rows=[dict(r,label=r['condition']+' '+r['type_model']) for r in tables['e4_by_type.csv']]
        save('e4-model-eye-by-type.svg',_bars(prefix+' · E4 new errors by model-eye type',rows,lambda r:r['label']))
        rows=[dict(r,mean=r['start_acc'],low=None,high=None) for r in tables['e4_start.csv']]
        save('e4-start.svg',_bars(prefix+' · E4 independently graded start',rows,lambda r:r['condition']))
        save('e4-final.svg',_bars(prefix+' · E4 final exact given independently correct start',tables['e4_final.csv'],lambda r:r['condition']+' h='+str(r['h'])))
        rows=[dict(r,series=r['condition']) for r in tables['e4_curve_deviation.csv'] if r.get('t')==5]
        save('e4-t5-by-length.svg',_lines(prefix+' · E4 deviation at t=5 across requested length',rows,'h','mean',group='series',percent=False))
        text='';slopes=tables['e4_slope.csv']
        for index,row in enumerate(slopes):
            message=f"{row['condition']} · {row['metric']}: coef_t={row.get('coef_t')}; 95% CI [{row.get('ci_low')}, {row.get('ci_high')}]; {row.get('status')}"
            text+=_text(24,75+index*35,message,12)
        if not slopes:text=_text(200,100,'NOT_RUN / no eligible transitions',16)
        text+=_text(24,110+len(slopes)*35,'New-error logistic slope and deviation drift are separate behavioral diagnostics.',12)
        save('e4-slopes.svg',_svg(prefix+' · E4 fitted slopes and uncertainty',text,max(200,150+len(slopes)*35)))
    links=''.join(f'<section><h2>{escape(name)}</h2><img loading="lazy" style="max-width:100%" src="{escape(name,quote=True)}" alt="{escape(name,quote=True)}"></section>' for name in paths)
    tables_links=' · '.join(f'<a href="{escape(name,quote=True)}">{escape(name)}</a>' for name in sorted(tables))
    page='<!doctype html><meta charset="utf-8"><title>'+escape(task+' manual figures')+'</title><style>body{font:16px system-ui;margin:24px}section{margin:30px 0}h2{font-size:15px}p{max-width:1100px}</style><h1>'+escape(prefix+' · '+task)+'</h1><p>Figures consume scored report tables only. Algorithm is a reference ceiling. Unrun model controls remain NOT_RUN. No inference is performed by this renderer.</p><p>'+tables_links+'</p>'+links
    page_name='manual-charts-'+task.lower()+'.html' if task in ('E1','E2') else 'manual-charts.html'
    (out/page_name).write_text(page,encoding='utf-8');paths.append(page_name)
    return paths


# Tables each renderer reads; the plot entry scripts load exactly these CSVs.
REPORT_TABLES={
    'E0':('e0_score_ladder.csv','e0_success_grid.csv','e0_by_pstar.csv','e0_outcomes_long.csv','e0_deadlock_steps.csv','e0_deadlock_types.csv'),
    'E1':('e1_confusion.csv','e1_by_size.csv'),
    'E2':('e2_by_size.csv','e2_by_d0.csv','e2_errorhist.csv','e2_cross_e1.csv'),
    'E12':('e1_confusion.csv','e1_by_size.csv','e2_by_size.csv','e2_by_d0.csv','e2_errorhist.csv','e2_cross_e1.csv'),
    'E3':('e3_score_ladder.csv','e3_confusion.csv','e3_confusion_diff.csv','e3_start_effect.csv','e3_type_acc.csv'),
    'E4':('e4_curve_deviation.csv','e4_curve_newerror.csv','e4_by_type.csv','e4_start.csv','e4_final.csv','e4_slope.csv'),
}
_INTEGER=re.compile(r'-?\d+')
_FLOAT=re.compile(r'-?(\d+\.\d*|\.\d+|\d+)([eE][-+]?\d+)?')


def _cell(text):
    """Invert analysis.csv_write: '' is None, JSON for lists/dicts, numbers and booleans restored."""
    if text is None or text=='':return None
    if text in ('True','False'):return text=='True'
    if _INTEGER.fullmatch(text):return int(text)
    if _FLOAT.fullmatch(text):return float(text)
    if text[:1] in '[{':
        try:return json.loads(text)
        except ValueError:return text
    return text


def load_report_tables(task,directory):
    """Read the report CSVs a task's figures need; a missing CSV is an error, never an empty figure."""
    if task not in REPORT_TABLES:raise ValueError('MANUAL_PLOT_TASK:'+str(task))
    tables={}
    for name in REPORT_TABLES[task]:
        path=Path(directory)/name
        if not path.is_file():raise FileNotFoundError('MANUAL_PLOT_TABLE_MISSING:'+str(path))
        with path.open(encoding='utf-8-sig',newline='') as f:
            tables[name]=[{key:_cell(value) for key,value in row.items()} for row in csv.DictReader(f)]
    return tables


def render_from_reports(task,directory,out=None,source=None,model_roles=None):
    """Render manual figures from reports/ CSVs only: no rescoring, no inference."""
    tables=load_report_tables(task,directory)
    if source is None:
        sources={row.get('report_source') for rows in tables.values() for row in rows}-{None}
        if len(sources)!=1:raise ValueError('MANUAL_PLOT_SOURCE_UNKNOWN:'+','.join(sorted(map(str,sources))))
        source=sources.pop()
    if source not in ('mock','real'):raise ValueError('MANUAL_PLOT_SOURCE:'+str(source))
    return render_manual(task,tables,Path(out if out is not None else directory),source,model_roles=model_roles)


def plot_main(task,argv=None):
    parser=argparse.ArgumentParser(description=f'{task} manual figures from an existing report directory (CSV only).')
    parser.add_argument('report_dir',help='directory holding the report CSVs, e.g. reports/mock/'+('E12' if task in ('E1','E2') else task))
    parser.add_argument('--out',help='figure directory (default: report_dir)')
    parser.add_argument('--source',choices=('mock','real'),help='default: the CSV report_source column')
    if task=='E4':parser.add_argument('--model-role',action='append',default=[],metavar='MODEL=ROLE',
                                      help="assign a text-condition model to 'vlm' or 'pure_text' (repeatable)")
    args=parser.parse_args(argv)
    roles={}
    for item in getattr(args,'model_role',[]):
        model,_,role=item.rpartition('=')
        if not model or role not in ('vlm','pure_text'):parser.error('--model-role expects MODEL=vlm or MODEL=pure_text')
        roles[model]=role
    paths=render_from_reports(task,args.report_dir,args.out,args.source,roles or None)
    print('\n'.join(str(Path(args.out or args.report_dir)/name) for name in paths))
    return 0
