"""v0.18 E0-plus K=3 for the other 9 fine-tuned models (user 2026-11-12: "还有别的微调模型都跑一次e0+" -> design shown -> "开跑").
Same design as R2 / E0-SFT (r2e0plus-v17): config root formal-config-v18-ft-e0plus = copy of formal-config-v11-e0plus run gate
+ the 9 model configs byte-copied from the config roots used for their formal evals. code-v11e, K=3, img_warehouse_line + text_current,
225 levels each (r2e0plus-v17/levels.json; 'all' = a+b sorted for the 1-GPU Instruct runs). Per-turn budget runtime/e0plus.py
(instruct 1024, thinking 32768)."""
import json, hashlib, shutil
from pathlib import Path
R = Path("/path/to/gridprobe-workdir"); src = R/"formal-config-v11-e0plus"; dst = R/"formal-config-v18-ft-e0plus"
MODELS = {"ft11/Qwen3-VL-8B-Thinking-V": "formal-config-v11-ft", "ft11/Qwen3-VL-8B-Thinking-R1": "formal-config-v12-ft",
          "ft11/Qwen3-VL-8B-Thinking-A": "formal-config-v11-ft", "ft11/Qwen3-VL-8B-Thinking-B": "formal-config-v11-ft",
          "ft11/Qwen3-VL-8B-Instruct-A": "formal-config-v12-ft", "ft11/Qwen3-VL-8B-Instruct-B": "formal-config-v12-ft",
          "ft13/Qwen3-VL-8B-Instruct-A-SFT": "formal-config-v13-rl", "ft13/Qwen3-VL-8B-Instruct-A-RL": "formal-config-v13-rl",
          "ft15/Qwen3-VL-8B-Instruct-E2rule": "formal-config-v15-exp2"}
assert not dst.exists(); dst.mkdir(); (dst/"models").mkdir()
fams, cfgs, info = {}, {}, {}
for m, root in MODELS.items():
    mf = m.replace("/", "--") + ".json"; shutil.copy2(R/root/"models"/mf, dst/"models"/mf)
    sha = hashlib.sha256((dst/"models"/mf).read_bytes()).hexdigest(); c = json.load(open(dst/"models"/mf))
    assert Path(c["model_path"]).is_dir(), m
    fams[m] = json.load(open(R/root/"models.json"))["models"][m]; cfgs[m] = {"config": "models/" + mf, "sha256": sha}
    info[m] = dict(src=root, kind=c["decode_kind"], tp=c["tensor_parallel_size"], sha=sha[:12])
json.dump({"models": fams}, open(dst/"models.json", "w"), indent=1)
s = json.load(open(src/"run-scope.json"))
s.update(purpose="v0.18 E0-plus K=3 x img_warehouse_line/text_current, 225 levels, for 9 fine-tuned models (same design as v0.17 R2/E0-SFT). User approved 2026-11-12 (\"开跑\").",
         authorized_at="2026-11-12", allowed_models=sorted(MODELS), allowed_gpus=[0,1,2,3,4,5,6,7],
         output_root=str(R/"code-v11e/runs/e0plus-v18"), configs=cfgs)
json.dump(s, open(dst/"run-scope.json", "w"), indent=1)
lv = json.load(open(R/"r2e0plus-v17/levels.json"))
for c, v in lv["levels"].items(): v["all"] = sorted(v["a"] + v["b"]); assert len(v["all"]) == 225
lv["rule"] = __doc__ + "\n(levels a/b copied from r2e0plus-v17/levels.json)"
json.dump(lv, open(R/"ft-e0plus-v18/levels.json", "w"), indent=1)
print(json.dumps(info, indent=1))
