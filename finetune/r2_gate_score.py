"""v12 R2 checkpoint gate (b)/(c): score formal E3 records (code-v11 runtime.schemas.score, truth code-v11/data/private) for one
modality, compare with the formal base Qwen3-VL-8B-Thinking E3 run (repeat 0) on the SAME sample ids (and R1 on the same ids for context).
Usage: r2_gate_score.py IMAGE_RUN_DIR TEXT_RUN_DIR OUT_JSON
Gate v2: (b) image: non-empty think (>=5 chars) >= 95% and type acc >= base on the same items (think-length ratio recorded only);
      (c) text: type accuracy within base +-5 points."""
import json, sys, glob, statistics
from pathlib import Path
R = Path('/path/to/gridprobe-workdir'); sys.path.insert(0, str(R / 'code-v11'))
from runtime.analysis import load_task
from runtime.schemas import score
BASE = R / 'code/runs/formal/formal-Qwen--Qwen3-VL-8B-Thinking-E3'; R1 = R / 'code-v11/runs/v12-ft/v12ft-R1-E3'
pub, ix, truth = load_task('E3')


def recs(d, mod, keep=None):
    out = {}
    for p in glob.glob(str(Path(d) / '**/raw/*.json'), recursive=True):
        r = json.load(open(p))
        if r.get('repeat', 0) != 0 or not r['sample_id'].endswith('__' + mod): continue
        if keep is None or r['sample_id'] in keep: out[r['sample_id']] = r
    return out


def summ(rs):
    rows = [(r, score('E3', truth[s], ix[s], r)) for s, r in sorted(rs.items())]
    n = len(rows)
    if not n: return dict(n=0)
    th = [len((r.get('thinking') or '').strip()) for r, _ in rows]
    return dict(n=n, type_acc=round(100 * sum(s['type'] for _, s in rows) / n, 2), start_acc=round(100 * sum(s['start'] for _, s in rows) / n, 2),
                joint_acc=round(100 * sum(s['joint'] for _, s in rows) / n, 2), invalid=sum(bool(s['invalid']) for _, s in rows),
                nonempty_think_rate=round(100 * sum(t >= 5 for t in th) / n, 2), median_thinking_chars=statistics.median(th),
                median_out_tokens=statistics.median(r.get('output_tokens') or 0 for r, _ in rows), truncated=sum(bool(r.get('truncated')) for r, _ in rows))


if __name__ == '__main__':
    img_run, txt_run, out = sys.argv[1:4]
    ni, nt = recs(img_run, 'image'), recs(txt_run, 'text')
    res = dict(scorer='code-v11 runtime.schemas.score (formal)', base_run=str(BASE),
               image=dict(run=img_run, ft=summ(ni), base_same_items=summ(recs(BASE, 'image', set(ni))), r1_same_items=summ(recs(R1, 'image', set(ni)))),
               text=dict(run=txt_run, ft=summ(nt), base_same_items=summ(recs(BASE, 'text', set(nt)))))
    fi, bi, ft, bt = res['image']['ft'], res['image']['base_same_items'], res['text']['ft'], res['text']['base_same_items']
    ok_n = fi.get('n') == 200 and ft.get('n') == 100 and bi.get('n') == 200 and bt.get('n') == 100
    ratio = fi['median_thinking_chars'] / bi['median_thinking_chars'] if ok_n and bi['median_thinking_chars'] else None
    gb = ok_n and fi['nonempty_think_rate'] >= 95 and fi['type_acc'] >= bi['type_acc']   # v2 2026-11-01 user "放宽并跑全量": length rule dropped (ratio still recorded)
    res['gate_rule'] = ('v2 (user decision 2026-11-01, post-hoc after checkpoint-400: think 0.14x base but E3 image type 49->87; the +-30% length rule was meant to '
                        'catch R1-style accuracy loss): (b) E3 image non-empty think >= 95% AND type acc >= base on the same 200 items; (c) E3 text type within base +-5. '
                        'Old rule v1 (copy r2_gate_score.py.v1-lengthrule): (b) median think chars within +-30% of base.')
    gc = ok_n and abs(ft['type_acc'] - bt['type_acc']) <= 5
    res['gate'] = dict(complete=ok_n, b_nonempty_think=fi.get('nonempty_think_rate'), b_median_think_ratio_vs_base=None if ratio is None else round(ratio, 3),
                       b_pass=bool(gb), c_text_type_delta=round(ft['type_acc'] - bt['type_acc'], 2) if ok_n else None, c_pass=bool(gc),
                       image_start_delta=round(fi['start_acc'] - bi['start_acc'], 2) if ok_n else None,
                       image_type_delta=round(fi['type_acc'] - bi['type_acc'], 2) if ok_n else None, pass_bc=bool(gb and gc))
    json.dump(res, open(out, 'w'), indent=1); print(json.dumps(res['gate']))
    sys.exit(0)
