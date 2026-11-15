p = "/path/to/gridprobe-workdir/ft-v11/r2_select.py"; s = open(p).read()
old = "out = dict(rule='gate (b) E3 image 200: non-empty think >= 95% and median thinking chars within +-30% of base on the same items; '"
new = ("out = dict(rule_change='2026-11-01 user decision (\"放宽并跑全量\"), post-hoc after seeing checkpoint-400 (think 0.14x base but E3 image type 49->87): '\n"
       "                'the +-30% think-length rule (meant to catch R1-style accuracy loss) replaced by type acc >= base; think_ratio still recorded',\n"
       "           rule='gate v2 (b) E3 image 200: non-empty think >= 95% and type acc >= base on the same items; '")
assert s.count(old) == 1; s = s.replace(old, new); open(p, "w").write(s); print("ok")
