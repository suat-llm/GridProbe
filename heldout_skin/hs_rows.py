#!/usr/bin/env python3
"""Per-item E12 rows with the formal scorer (runtime.schemas.score, repeat 0) for one run dir, using the task data of CODE.
usage: hs_rows.py CODE RUN_DIR MODEL_LABEL SKIN_LABEL OUT_JSON [CONDITIONS,comma]"""
import glob, json, sys
from pathlib import Path
code, run, model, skin, out = sys.argv[1:6]; conds = set(sys.argv[6].split(',')) if len(sys.argv) > 6 else None
sys.path.insert(0, code)
from runtime.analysis import load_task
from runtime.schemas import score
pub, ix, truth = load_task('E12'); cond = {q['sample_id']: q['condition'] for q in pub}
recs = {}
for p in glob.glob(str(Path(run) / '**/raw/*.json'), recursive=True):
    r = json.load(open(p))
    if r.get('repeat', 0) == 0: recs[r['sample_id']] = r
rows = []
for sid, r in sorted(recs.items()):
    if sid not in truth or (conds and cond[sid]['name'] not in conds): continue
    s = score('E12', truth[sid], ix[sid], r)
    rows.append(dict(sample_id=sid, base_case_id=ix[sid]['base_case_id'], board_id=ix[sid]['board_id'], n=ix[sid]['n'],
                     category=ix[sid]['category'], ruler=int(bool(cond[sid]['ruler'])), model=model, skin=skin,
                     position=int(bool(s.get('position'))), object=int(bool(s.get('object'))), joint=int(bool(s.get('joint'))),
                     truncated=int(bool(r.get('truncated')) or r.get('finish_reason') == 'length'), output_tokens=r.get('output_tokens')))
json.dump(rows, open(out, 'w')); print(model, skin, len(rows))
