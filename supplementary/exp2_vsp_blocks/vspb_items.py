"""Item list for gp1118 experiment 2 (advisor answers 2026-11-18, table "按环节重新对应"):
  P1  task1  levels 3/4/5, ids 0-49 each (150)            answer = colour (annotation.txt)
  P2  task1r the same 150, reversed: "Where is the <answer colour> block?" -> stack/level of the task1 question
  P3  task4  level 1, ids 0-99 (100; 50 legal / 50 illegal by annotation.txt)
  P4  task4  levels 3/5/7: per level the first 25 legal + first 25 illegal ids (50 each, 150; balanced like level 1)
  main task-main levels 1/3/5/7, ids 0-49 each (200)       gold = info.txt states, scored by replay (eval.py rules)
Each item x {img, text}: 750 x 2 = 1,500 calls per model."""
import re
from vspb_prompts import BLOCKS


def items():
    out = []
    for L in (3, 4, 5):
        ann = (BLOCKS / f'task1/maps/level{L}/annotation.txt').read_text().split('\n')[:-1]
        for i in range(50):
            q = (BLOCKS / f'task1/maps/level{L}/text_input/{i}.txt').read_text()
            s, l = map(int, re.search(r'stack (\d+), level (\d+)', q).groups())
            out.append(dict(probe='P1', task='task1', level=L, id=i, gold=ann[i].strip().lower()))
            out.append(dict(probe='P2', task='task1r', level=L, id=i, color=ann[i].strip().lower(), gold=[s, l]))
    for L in (1, 3, 5, 7):
        legal = set((BLOCKS / f'task4/maps/level{L}/annotation.txt').read_text().split('\n')[:-1])
        ids = list(range(100)) if L == 1 else ([i for i in range(100) if str(i) in legal][:25] + [i for i in range(100) if str(i) not in legal][:25])
        for i in sorted(ids):
            out.append(dict(probe='P3' if L == 1 else 'P4', task='task4', level=L, id=i, gold='yes' if str(i) in legal else 'no'))
    for L in (1, 3, 5, 7):
        info = (BLOCKS / f'task-main/maps/level{L}/info.txt').read_text().split('\n')[:-1]
        for i in range(50):
            rec = info[i].split('\t')
            out.append(dict(probe='main', task='task-main', level=L, id=i, gold=dict(start=rec[0], end=rec[2], shortest=int(rec[4]), refs=rec[5:])))
    for k, it in enumerate(out): it['key'] = f"{it['task']}-L{it['level']}-{it['id']}"
    return out


if __name__ == '__main__':
    from collections import Counter
    it = items(); print(len(it), Counter(x['probe'] for x in it), Counter((x['probe'], x['gold']) for x in it if x['task'] == 'task4'))
