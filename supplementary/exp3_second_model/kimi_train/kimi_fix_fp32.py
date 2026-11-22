"""gp1118: swift export (--torch_dtype bfloat16) wrote the frozen LM's MoE router buffers language_model.*.mlp.gate.e_score_correction_bias
as BF16; the original Kimi checkpoint stores them in F32. The LM is frozen, so restore the exact base F32 tensors into the merged shards
(rewrites only shards that contain them; index total_size updated). usage: kimi_fix_fp32.py MERGED_DIR BASE_DIR"""
import json, sys
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import load_file, save_file
M, B = Path(sys.argv[1]), Path(sys.argv[2])
def idx(d): return json.loads((d / 'model.safetensors.index.json').read_text())
im, ib = idx(M), idx(B)
fix = {}
for k, f in ib['weight_map'].items():
    if k not in im['weight_map']: continue
    with safe_open(str(B / f), 'pt') as hb, safe_open(str(M / im['weight_map'][k]), 'pt') as hm:
        if hb.get_slice(k).get_dtype() != hm.get_slice(k).get_dtype():
            fix.setdefault(im['weight_map'][k], []).append((k, f))
n = 0
for mf, ks in fix.items():
    t = load_file(str(M / mf))
    for k, bf in ks:
        with safe_open(str(B / bf), 'pt') as hb: t[k] = hb.get_tensor(k); n += 1
    save_file(t, str(M / (mf + '.tmp')), metadata={'format': 'pt'}); (M / (mf + '.tmp')).rename(M / mf)
tot = 0
for f in sorted(set(im['weight_map'].values())):
    with safe_open(str(M / f), 'pt') as h:
        for k in h.keys(): s = h.get_slice(k); tot += __import__('math').prod(s.get_shape()) * {'BF16': 2, 'F32': 4, 'F16': 2}[s.get_dtype()]
im.setdefault('metadata', {})['total_size'] = tot; (M / 'model.safetensors.index.json').write_text(json.dumps(im, indent=2))
print('restored', n, 'tensors in', len(fix), 'shards; dtypes', sorted({d for d in []}))
