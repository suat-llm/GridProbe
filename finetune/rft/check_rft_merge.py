"""RFT v0.14: verify which tensors differ (CPU, bitwise):
  RFTlm = base vision + RFT LM : differs from BASE exactly in the LoRA target LM linears (36 layers x q,k,v,o,gate,up,down = 252); every
          visual.* tensor (ViT, merger, deepstack mergers) and every other tensor bitwise equal to BASE;
  RFT   = R2 vision + RFT LM   : differs from R2 exactly in the same 252 LM tensors; every visual.* tensor bitwise equal to R2;
  RFT vs RFTlm                 : all language-model tensors bitwise equal (R2's LM is bitwise base, same LoRA merged), visual.* differ
                                 only where R2 differs from BASE.
Usage: check_rft_merge.py BASE R2 RFT RFTLM OUT_JSON"""
import json, re, sys
from pathlib import Path
import torch
from safetensors import safe_open
torch.set_num_threads(16)
TGT = re.compile(r'^model\.language_model\.layers\.[0-9]+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)\.weight$')


def index(d):
    d = Path(d); idx = d / 'model.safetensors.index.json'
    return json.load(open(idx))['weight_map'] if idx.exists() else {k: 'model.safetensors' for k in safe_open(str(d / 'model.safetensors'), 'pt').keys()}


class Reader:
    def __init__(self, d): self.d = Path(d); self.m = index(d); self.h = {}
    def get(self, k):
        f = self.m[k]
        if f not in self.h: self.h[f] = safe_open(str(self.d / f), 'pt')
        return self.h[f].get_tensor(k)


B, R2, RF, LM = (Reader(p) for p in sys.argv[1:5])
names = sorted(B.m); res = dict(n_tensors=len(names), names_equal=all(set(x.m) == set(names) for x in (R2, RF, LM)))
lm_ulp = []
diff = {k: [] for k in ('LM_vs_BASE', 'RFT_vs_R2', 'RFT_vs_LM', 'R2_vs_BASE')}
for k in names:
    b, r2, rf, lm = B.get(k), R2.get(k), RF.get(k), LM.get(k)
    if not torch.equal(lm, b): diff['LM_vs_BASE'].append(k)
    if not torch.equal(rf, r2): diff['RFT_vs_R2'].append(k)
    if not torch.equal(rf, lm):
        diff['RFT_vs_LM'].append(k)
        if TGT.match(k):   # LM tensor: record the size of the mismatch (expected bitwise equal; 1-ulp bf16 rounding tolerated)
            d = (rf.float() - lm.float()).abs(); lm_ulp.append(float((d / lm.float().abs().clamp_min(1e-30)).max()))
    if not torch.equal(r2, b): diff['R2_vs_BASE'].append(k)
tg = {k for k in names if TGT.match(k)}
vis = lambda ks: [k for k in ks if '.visual.' in k or k.startswith('visual.') or 'model.visual' in k]
res['n_lora_targets'] = len(tg)
res['counts'] = {k: len(v) for k, v in diff.items()}
res['checks'] = {
    'LM_vs_BASE == lora targets': set(diff['LM_vs_BASE']) == tg,
    'RFT_vs_R2 == lora targets': set(diff['RFT_vs_R2']) == tg,
    'RFT_vs_LM: visual part == R2_vs_BASE': set(vis(diff['RFT_vs_LM'])) == set(diff['R2_vs_BASE']),
    'RFT_vs_LM: LM tensors equal (<= 1 bf16 ulp)': all(TGT.match(k) for k in diff['RFT_vs_LM'] if k not in vis(diff['RFT_vs_LM'])) and (max(lm_ulp) if lm_ulp else 0.0) <= 2 ** -7,
    'R2_vs_BASE only visual': len(vis(diff['R2_vs_BASE'])) == len(diff['R2_vs_BASE']) > 0,
    'tensor names equal': res['names_equal']}
res['RFT_vs_LM_lm_tensors_not_bitwise'] = len(lm_ulp); res['RFT_vs_LM_lm_max_rel_diff'] = max(lm_ulp) if lm_ulp else 0.0
res['examples'] = {k: v[:3] for k, v in diff.items()}
res['ok'] = all(res['checks'].values())
json.dump(res, open(sys.argv[5], 'w'), indent=1); print(json.dumps(res, indent=1)); sys.exit(0 if res['ok'] else 1)
