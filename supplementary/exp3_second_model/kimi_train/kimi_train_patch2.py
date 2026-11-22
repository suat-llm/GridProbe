"""gp1118 Kimi training patch 2 (training VM only): use the inference expert path moe_infer in train mode too (sorted, contiguous
expert batches; same arithmetic as at inference) instead of the slow per-expert masked loop, with gradients enabled:
 - drop @torch.no_grad() from moe_infer;  - MoE.forward always calls moe_infer;  - moe_infer's in-place .mul_ by the routing
 weights -> out-of-place .mul (the in-place version blocks autograd). Routing, weights and outputs are unchanged."""
import os
import shutil
from pathlib import Path
p = Path(os.environ.get('GP_WORK', 'work') + '/gp1118/kimi/train-model/aa1730989e7558695b44ee493623e03bd325a994/modeling_kimi_vl.py'); s = p.read_text()
if 'gp1118 patch2' not in s:
    reps = [("    @torch.no_grad()\n    def moe_infer(self, x, topk_ids, topk_weight):", "    def moe_infer(self, x, topk_ids, topk_weight):  # gp1118 patch2: no_grad removed"),
            ("        if self.training:\n            flat_topk_idx = topk_idx.view(-1)", "        if False:  # gp1118 patch2: always moe_infer\n            flat_topk_idx = topk_idx.view(-1)"),
            ("            .mul_(topk_weight.unsqueeze(dim=-1))", "            .mul(topk_weight.unsqueeze(dim=-1))  # gp1118 patch2: out-of-place")]
    for a, b in reps:
        assert s.count(a) == 1, a; s = s.replace(a, b)
    p.write_text(s)
shutil.rmtree(os.environ.get('GP_WORK', 'work') + '/ft-v11/cache/hf/modules/transformers_modules', ignore_errors=True); print('patched2')
