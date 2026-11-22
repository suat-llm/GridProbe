"""gp1118: Kimi-VL modeling patch for Read training ONLY (training VM gp-train; eval uses vLLM's own Kimi-VL implementation).
Kimi's DeepSeek-V3 MoE gate asserts not-training for its noaux_tc routing, and its inference expert path (moe_infer) is @torch.no_grad,
which would cut the gradient from the answer loss back to the vision tokens. With the LM frozen (as in Read):
 1. routing = the inference routing (noaux_tc) also in train mode (assert removed);
 2. no MoE auxiliary loss (the loss stays answer-only cross-entropy, as R2);
 3. experts run through the differentiable train-mode branch (same arithmetic as moe_infer: same top-k experts and weights).
Run once on the model dir; clears the HF dynamic-module cache so the patched file is used."""
import os
import shutil
from pathlib import Path
p = Path(os.environ.get('GP_WORK', 'work') + '/gp1118/kimi/train-model/aa1730989e7558695b44ee493623e03bd325a994/modeling_kimi_vl.py')
s = p.read_text()
if 'gp1118' not in s:
    shutil.copy2(p, p.with_name('modeling_kimi_vl.py.orig'))
    reps = [("            assert not self.training\n", "            pass  # gp1118: inference routing also in train mode (LM frozen, Read training)\n"),
            ("        if self.training and self.alpha > 0.0:", "        if False and self.training and self.alpha > 0.0:  # gp1118: no MoE aux loss (answer-only loss, LM frozen)"),
            ("            y = AddAuxiliaryLoss.apply(y, aux_loss)", "            if aux_loss is not None: y = AddAuxiliaryLoss.apply(y, aux_loss)  # gp1118")]
    for a, b in reps:
        assert s.count(a) == 1, a; s = s.replace(a, b)
    p.write_text(s)
import re
seg = s[s.index('if False and self.training and self.alpha'):][:3000]
print('else-branch:', re.findall(r'\n        else:\n            aux_loss = None', seg)[:1])
shutil.rmtree(os.environ.get('GP_WORK', 'work') + '/ft-v11/cache/hf/modules/transformers_modules', ignore_errors=True); print('patched')
