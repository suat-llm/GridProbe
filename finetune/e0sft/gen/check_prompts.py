"""Prompt reproduction check: prompts.prompt_e0 as used by make_e0sft_data.py vs the benchmark E0 public prompts (img_warehouse_line + text)."""
import json, os, sys
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "shared"))
from prompts import prompt_e0; from skin_maker import legend_for; from soko_map import to_text
pub = {json.loads(l)["sample_id"]: json.loads(l) for l in open("data/public/E0.jsonl")}
ok = tot = 0
for l in open("data/private/E0-index.jsonl"):
    r = json.loads(l); c = r["condition"]["name"]
    if c not in ("img_warehouse_line", "text"): continue
    p = prompt_e0("image", legend=legend_for("warehouse")) if c != "text" else prompt_e0("text", text=to_text(r["rows"]))
    ok += p == pub[r["sample_id"]]["prompt"]; tot += 1
res = {"prompt_identical": f"{ok}/{tot}", "pass": ok == tot == 450}; print(res)
json.dump(res, open(sys.argv[1], "w"))
