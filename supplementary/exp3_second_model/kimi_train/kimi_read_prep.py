"""gp1118 exp 3: Read fine-tuning data for Kimi-VL-A3B-Thinking-2506 = the R2 (Read) data unchanged except the chat format (the same 20,000 board-reading items; only the chat template changes):
  R2 target  '<think>\n\n</think>\n\n' + answer JSON      (Qwen3-VL-Thinking empty-think format)
  Kimi target '◁think▷◁/think▷' + answer JSON              (Kimi-VL-Thinking writes ◁think▷ ... ◁/think▷answer, seen in its outputs)
User turn (prompt text with <image>) and images unchanged; image paths remapped to $GP_WORK/gp1118/kimi/r2data. The empty think block is
excluded from the loss as in R2: one regex for Kimi's markers is added to swift's ignore_empty_think.json (see TEMPLATE check)."""
import json, sys
from pathlib import Path
import os; os.environ.setdefault('CUDA_VISIBLE_DEVICES','')
SRC = Path(os.environ.get('GP_WORK', 'work') + '/gp1118/kimi/r2data'); OUT = Path(os.environ.get('GP_WORK', 'work') + '/gp1118/kimi/read'); OUT.mkdir(exist_ok=True)
QW = '<think>\n\n</think>\n\n'; KM = '◁think▷◁/think▷'
for split in ('train', 'val'):
    n = 0
    with open(OUT / f'{split}_swift.jsonl', 'w') as f:
        for l in open(SRC / f'data-think/{split}_image_swift.jsonl'):
            r = json.loads(l); a = r['messages'][-1]; assert a['role'] == 'assistant' and a['content'].startswith(QW), a['content'][:40]
            a['content'] = KM + a['content'][len(QW):]
            r['images'] = [str(SRC / 'data/images' / Path(p).name) for p in r['images']]
            assert all(Path(p).exists() for p in r['images'])
            f.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1
    print(split, n)
# swift loss rule for Kimi's empty think (added next to the Qwen '<think></think>' rule; nothing else changes)
import swift, os
cfg = Path(swift.__file__).parent / 'loss_scale/config/ignore_empty_think.json'
d = json.load(open(cfg)); k = '^◁think▷\\s*◁/think▷\\s*'
if k not in d: d[k] = [0.0]; json.dump(d, open(cfg, 'w'), ensure_ascii=False, indent=4)
print('loss rule', cfg, list(d))
