p = "/path/to/gridprobe-workdir/ft-v11/ft_r2_queue.sh"; s = open(p).read()
old = """grep -q "loss_scale='default+ignore_empty_think'\\|loss_scale='ignore_empty_think'" """
new = """grep -q "^loss_scale=ignore_empty_think,\\|^loss_scale=default+ignore_empty_think," """
assert s.count(old) == 1, "notfound"
i = s.index(old); assert i > s.index("rc=$?")
f = open(p, "r+"); f.write(s.replace(old, new)); f.truncate(); f.close(); print("patched at", i)
