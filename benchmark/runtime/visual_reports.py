"""Small standalone SVG charts; every mock graphic explicitly labelled."""
import html
from .common import write_bytes
def render(task,result,out,source):
 label='MOCK / 非模型结果' if source=='mock' else '真实正式输出（未全量时仅观测值）'
 charts=[]
 for metric,values in result['metrics'].items():
  cells=values['by_condition'];height=110+len(cells)*38
  parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" viewBox="0 0 1000 {height}"><rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" fill="#222"><text x="20" y="26" font-size="18">{html.escape(label)} · {task} · {metric}</text><text x="20" y="50" font-size="13">样本行微平均；墙家族聚类 bootstrap 10000次，95%区间；图横轴0–100%</text>']
  for j,(cond,v) in enumerate(cells.items()):
   y=78+j*38;x=300;scale=600;mean=v['mean'];lo=v['low'];hi=v['high']
   parts.append(f'<text x="20" y="{y+16}" font-size="13">{html.escape(cond)}</text><rect x="{x}" y="{y}" width="{scale}" height="23" fill="#f0f2f4"/><rect x="{x}" y="{y}" width="{scale*mean}" height="23" fill="#3d779f"/><line x1="{x+scale*lo}" y1="{y+11}" x2="{x+scale*hi}" y2="{y+11}" stroke="#111" stroke-width="3"/><text x="915" y="{y+16}" font-size="13">{mean:.1%}</text>')
  parts.append('</g></svg>');name=f'{metric}-conditions.svg';write_bytes(out/name,''.join(parts).encode());charts.append(name)
 if task=='E4' and result.get('curves'):
  curves=result['curves'];parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="700" viewBox="0 0 1100 700"><rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" fill="#222">',f'<text x="25" y="30" font-size="20">{label} · E4 按长度的逐步准确率与前缀存活</text>']
  for col,metric in enumerate(('step_exact','prefix_survival')):
   for row,h in enumerate((5,10,15,20)):
    x=70+col*540;y=85+row*150;parts.append(f'<text x="{x}" y="{y-12}" font-size="14">h={h} · {metric} · 全体（包括格式失败）</text><path d="M{x} {y} v100 h420" fill="none" stroke="#888"/>')
    for cond,color in [('image_ruler','#3278a1'),('text_ruler','#b25f26')]:
     rs=[r for r in curves if r['subset']=='all' and r['h']==h and r['condition']==cond];points=' '.join(f'{x+r["t"]/h*420},{y+100-r[metric]*100}' for r in rs)
     parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
    parts.append(f'<text x="{x}" y="{y+119}" font-size="12">t=0</text><text x="{x+400}" y="{y+119}" font-size="12">t={h}</text>')
  parts.append('<text x="25" y="686" font-size="13">蓝色图片；棕色文字。起点条件化、双方起点交集与条件风险分母见 curves-by-h.csv。不能由曲线推断记忆衰减。</text></g></svg>');write_bytes(out/'trajectory-curves.svg',''.join(parts).encode());charts.append('trajectory-curves.svg')
 if task=='E0':
  outcomes=('success','deadlock','unfinished','no_push','no_output');colors=('#218c50','#c34139','#dfab36','#437ca8','#9466ac')
  groups=result.get('outcomes_by_condition',{});height=155+len(groups)*42
  parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="{height}" viewBox="0 0 1100 {height}"><rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" fill="#222">',f'<text x="20" y="28" font-size="18">{html.escape(label)} · E0 五类结局</text>']
  for j,(name,color) in enumerate(zip(outcomes,colors)):
   x=20+j*205;parts.append(f'<rect x="{x}" y="44" width="15" height="15" fill="{color}"/><text x="{x+20}" y="57" font-size="13">{name}</text>')
  for j,(cond,g) in enumerate(groups.items()):
   y=85+j*42;x=300
   parts.append(f'<text x="20" y="{y+18}" font-size="13">{html.escape(cond)} (n={g["total"]})</text>')
   for name,color in zip(outcomes,colors):
    width=650*g['rates'][name];parts.append(f'<rect x="{x}" y="{y}" width="{width}" height="25" fill="{color}"><title>{name}: {g["counts"][name]}</title></rect>');x+=width
  parts.append(f'<text x="20" y="{height-18}" font-size="12">求解器达到状态上限时按“仍可解”计入 unfinished（条数见 oracle_limit_unfinished_count）；dead_at 为首次确认无解的步数。五类统计见 e0_outcomes.csv，死锁子类型和步数见 e0_deadlocks.csv。</text></g></svg>')
  write_bytes(out/'e0-outcomes.svg',''.join(parts).encode());charts.append('e0-outcomes.svg')
 write_bytes(out/'charts.html',('<!doctype html><meta charset="utf-8"><h1>'+html.escape(label+' · '+task)+'</h1>'+''.join(f'<p><img style="max-width:100%" src="{name}"></p>' for name in charts)).encode())
