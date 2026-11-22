#!/usr/bin/env python3
"""gp1118 experiment 6 (P1 text-format control, advisor list item 6 + answers 11-18): the formal E12 'text' items (240 = 120 boards x 2
marks) re-written so that no separate mark layer is needed: the marked cell is written inside the board as [c] (c = the cell's own
character), every other cell unchanged. Prompt edits (each source sentence must occur exactly once; everything else byte-identical):
  1. mark-layer sentence  -> bracket sentence (NEW_MARK below)
  2. the 'Mark layer:' block is removed (the board block now carries the mark)
  3. 'about the cell marked X in the mark layer' -> 'about the cell written in square brackets'
Answers (object + position) unchanged. Condition name: text_inline. Usage: build_p1fmt.py <code-v11> <new code dir (copy of code-v11)>
"""
import hashlib, json, sys
from pathlib import Path
SRC, DST = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(DST / 'shared'))
from soko_map import to_text, mark_layer
rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
wl = lambda p, rows: Path(p).write_text(''.join(json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':')) + '\n' for x in rows))
OLD_MARK = "The mark layer below has the same shape as the board: X marks one cell, and - means no mark."
NEW_MARK = ("One cell of the board is written in square brackets: [c] is that cell, and c is what the cell contains. "
            "The brackets take no space: every other character is one cell.")
OLD_ASK, NEW_ASK = "about the cell marked X in the mark layer.", "about the cell written in square brackets."
pub = [r for r in rd(SRC / 'data/public/E12.jsonl') if r['condition']['name'] == 'text']
idx = {r['sample_id']: r for r in rd(SRC / 'data/private/E12-index.jsonl')}
ans = {r['sample_id']: r for r in rd(SRC / 'data/private/E12-answers.jsonl')}
assert len(pub) == 240
op, oi, oa = [], [], []
for r in pub:
    sid = r['sample_id']; ix = idx[sid]; rows = [x.replace(' ', '_') for x in ix['rows']]; rr, cc = ix['dot']
    board = to_text(rows); marks = mark_layer(rows, {(rr, cc): 'X'})
    old_block = f"Board:\n```\n{board}\n```\nMark layer:\n```\n{marks}\n```"
    lines = board.split('\n'); ln = lines[rr - 1]; lines[rr - 1] = ln[:cc - 1] + '[' + ln[cc - 1] + ']' + ln[cc:]
    new_block = "Board:\n```\n" + '\n'.join(lines) + "\n```"
    p = r['prompt']
    for a in (OLD_MARK, old_block, OLD_ASK): assert p.count(a) == 1, (sid, a[:40])
    p = p.replace(OLD_MARK, NEW_MARK).replace(old_block, new_block).replace(OLD_ASK, NEW_ASK)
    assert 'Mark layer' not in p and 'mark layer' not in p
    new = f"{r['base_case_id']}__text_inline"; cond = dict(r['condition'], name='text_inline')
    op.append(dict(r, sample_id=new, condition=cond, prompt=p)); oi.append(dict(ix, sample_id=new, condition=cond, p1fmt_source_sample_id=sid))
    oa.append(dict(ans[sid], sample_id=new))
for p in ('data/public/E12.jsonl', 'data/private/E12-index.jsonl', 'data/private/E12-answers.jsonl'):
    q = DST / p; q.rename(q.with_name(q.name + '.formal-v11'))
wl(DST / 'data/public/E12.jsonl', op); wl(DST / 'data/private/E12-index.jsonl', oi); wl(DST / 'data/private/E12-answers.jsonl', oa)
files = {p: sha(DST / p) for p in ('data/public/E12.jsonl', 'data/private/E12-index.jsonl', 'data/private/E12-answers.jsonl', 'shared/prompts.py')}
fz = dict(files=files, fingerprint=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(), protocol_id=op[0]['protocol_id'],
          scope_id='gp1118-p1fmt', created_by='gp1118 experiment 6 P1 text-format control (advisor 2026-11-18)',
          edits=dict(mark_sentence=[OLD_MARK, NEW_MARK], ask=[OLD_ASK, NEW_ASK], removed='Mark layer block'))
(DST / 'manifests/input-freeze-gp1118-p1fmt.json').write_text(json.dumps(fz, ensure_ascii=False, indent=1) + '\n')
print('items', len(op)); print(op[0]['prompt'])
