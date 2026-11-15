"""R2 E0-plus K=3 (user 2026-11-11: "开跑，E0+先K3"). Config root formal-config-v17-r2-e0plus = copy of formal-config-v11-e0plus
(same code-v11e, run gate, freeze) + model ft11/Qwen3-VL-8B-Thinking-R2 (config byte-copied from formal-config-v12-ft, the one used for all R2 evals).
Levels: all 225 E0 base_case_ids per condition (img_warehouse_line, text_current) from code-v11e/data/v06/private/E0-index.jsonl,
sorted, a=[0::2], b=[1::2] (same split rule as the InternVL rest runs). 32768 tokens per turn (runtime/e0plus.py), K=3."""
import json, hashlib, shutil, collections
from pathlib import Path
R = Path("/path/to/gridprobe-workdir"); src = R/"formal-config-v11-e0plus"; dst = R/"formal-config-v17-r2-e0plus"
M = "ft11/Qwen3-VL-8B-Thinking-R2"; mf = "ft11--Qwen3-VL-8B-Thinking-R2.json"
assert not dst.exists(); dst.mkdir(); (dst/"models").mkdir()
shutil.copy2(R/"formal-config-v12-ft/models"/mf, dst/"models"/mf)
sha = hashlib.sha256((dst/"models"/mf).read_bytes()).hexdigest()
fam = json.load(open(R/"formal-config-v12-ft/models.json"))["models"][M]
json.dump({"models": {M: fam}}, open(dst/"models.json", "w"), indent=1)
s = json.load(open(src/"run-scope.json"))
s.update(purpose="v0.17 R2 E0-plus K=3 x img_warehouse_line/text_current, 225 levels, 32768 tokens per turn; same code/gate as the InternVL v11 E0-plus. User approved 2026-11-11 (\"开跑，E0+先K3\").",
         authorized_at="2026-11-11", allowed_models=[M], allowed_gpus=[0,1,2,3,4,5,6,7],
         output_root=str(R/"code-v11e/runs/e0plus-v17"), configs={M: {"config": "models/"+mf, "sha256": sha}})
json.dump(s, open(dst/"run-scope.json", "w"), indent=1)
rows = [json.loads(l) for l in open(R/"code-v11e/data/v06/private/E0-index.jsonl")]
by = collections.defaultdict(list)
for r in rows: by[r["condition"]["name"]].append(r["base_case_id"])
lv = {}
for c, cn in (("img_warehouse_line", "img_warehouse_line"), ("text_current", "text")):
    ids = sorted(by[cn]); assert len(ids) == 225, (c, len(ids)); lv[c] = {"a": ids[0::2], "b": ids[1::2]}
json.dump({"rule": __doc__, "levels": lv}, open(R/"r2e0plus-v17/levels.json", "w"), indent=1)
print("ok", sha[:12], {c: {p: len(x) for p, x in v.items()} for c, v in lv.items()})
