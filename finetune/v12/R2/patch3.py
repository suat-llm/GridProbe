p = "/path/to/gridprobe-workdir/ft-v11/r2_gate_score.py"; s = open(p).read()
old = "    gb = ok_n and fi['nonempty_think_rate'] >= 95 and ratio is not None and 0.7 <= ratio <= 1.3\n"
new = ("    gb = ok_n and fi['nonempty_think_rate'] >= 95 and fi['type_acc'] >= bi['type_acc']   # v2 2026-11-01 user \"放宽并跑全量\": length rule dropped (ratio still recorded)\n"
       "    res['gate_rule'] = ('v2 (user decision 2026-11-01, post-hoc after checkpoint-400: think 0.14x base but E3 image type 49->87; the +-30% length rule was meant to '\n"
       "                        'catch R1-style accuracy loss): (b) E3 image non-empty think >= 95% AND type acc >= base on the same 200 items; (c) E3 text type within base +-5. '\n"
       "                        'Old rule v1 (copy r2_gate_score.py.v1-lengthrule): (b) median think chars within +-30% of base.')\n")
assert s.count(old) == 1; s = s.replace(old, new)
s = s.replace("Gate: (b) image: non-empty think (>=5 chars) >= 95% and median thinking chars within +-30% of base on the same items;",
              "Gate v2: (b) image: non-empty think (>=5 chars) >= 95% and type acc >= base on the same items (think-length ratio recorded only);")
open(p, "w").write(s); print("ok")
