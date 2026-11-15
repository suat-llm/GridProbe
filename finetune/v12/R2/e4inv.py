import json, glob, sys, collections
sys.path.insert(0, '/path/to/gridprobe-workdir/code-v11')
from runtime.analysis import load_task
from runtime.schemas import score
q, ix, t = load_task('E4')
for name, d in [('base', '/path/to/gridprobe-workdir/code/runs/formal/formal-Qwen--Qwen3-VL-8B-Thinking-E4'), ('R1', '/path/to/gridprobe-workdir/code-v11/runs/v12-ft/v12ft-R1-E4')]:
    c = collections.Counter(); ex = None; trunc = 0; tlen = collections.Counter()
    for p in glob.glob(d + '/**/raw/*.json', recursive=True):
        r = json.load(open(p)); s = r['sample_id']
        if r.get('repeat', 0) or ix[s]['condition']['modality'] != 'image': continue
        x = score('E4', t[s], ix[s], r)
        if x['invalid']:
            k = (str(x.get('parse_error'))[:40], str(x.get('format_error'))[:40]); c[k] += 1
            if name == 'R1' and ex is None: ex = (r['final'][:300], x.get('format_error'), json.loads(t[s]['trajectory']) if isinstance(t[s]['trajectory'], str) else t[s]['trajectory'])
        trunc += bool(r.get('truncated'))
    print(name, 'truncated', trunc, c.most_common(6)); print(' example', ex)
