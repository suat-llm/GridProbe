"""v12 exp1-backup gate part 2: score E3 text records with the formal scorer (code-v11 runtime.schemas.score, truth from
code-v11/data/private) and report type accuracy, joint, non-empty-think rate; base reference = formal Qwen3-VL-8B-Thinking E3
run on the SAME sample ids. Usage: e3_gate_score.py RUN_DIR OUT_JSON [BASE_RUN_DIR]"""
import json, sys, glob, statistics
from pathlib import Path
R = Path('/path/to/gridprobe-workdir'); sys.path.insert(0, str(R / 'code-v11'))
from runtime.analysis import load_task
from runtime.schemas import score
BASE = R / 'code/runs/formal/formal-Qwen--Qwen3-VL-8B-Thinking-E3'
pub, ix, truth = load_task('E3')


def recs(d, keep=None):
    out = {}
    for p in glob.glob(str(Path(d) / '**/raw/*.json'), recursive=True):
        r = json.load(open(p))
        if r.get('repeat', 0) != 0 or not r['sample_id'].endswith('__text'): continue
        if keep is None or r['sample_id'] in keep: out[r['sample_id']] = r
    return out


def summ(rs):
    rows = [(r, score('E3', truth[s], ix[s], r)) for s, r in rs.items()]
    n = len(rows)
    if not n: return dict(n=0)
    th = [len((r.get('thinking') or '').strip()) for r, _ in rows]
    return dict(n=n, type_acc=round(100 * sum(s['type'] for _, s in rows) / n, 2), joint_acc=round(100 * sum(s['joint'] for _, s in rows) / n, 2),
                start_acc=round(100 * sum(s['start'] for _, s in rows) / n, 2), invalid=sum(bool(s['invalid']) for _, s in rows),
                nonempty_think_rate=round(100 * sum(t >= 5 for t in th) / n, 2), median_thinking_chars=statistics.median(th),
                median_out_tokens=statistics.median(r.get('output_tokens') or 0 for r, _ in rows),
                truncated=sum(bool(r.get('truncated')) for r, _ in rows))


if __name__ == '__main__':
    run, out = sys.argv[1], sys.argv[2]; base = Path(sys.argv[3]) if len(sys.argv) > 3 else BASE
    new = recs(run); keep = set(new)
    res = dict(run=str(run), scorer='code-v11 runtime.schemas.score (formal)', ft=summ(new),
               base_same_items=summ(recs(base, keep)), base_all_text=summ(recs(base)), base_run=str(base))
    json.dump(res, open(out, 'w'), indent=1); print(json.dumps(res))
