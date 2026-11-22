import hashlib, json
from pathlib import Path
C = Path("code"); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
files = {}
for p in ["shared/prompts.py", "shared/skin_maker.py", "shared/soko_map.py", "runtime/common.py", "runtime/local_runner.py", "runtime/public_input.py",
          "runtime/schemas.py", "runtime/vllm_backend.py", "skins/皮肤说明.json"]: files[p] = sha(C / p)
for t in ("M0", "M12", "M3"):
    for p in (f"data/public/{t}.jsonl", f"data/private/{t}-index.jsonl", f"data/private/{t}-answers.jsonl"): files[p] = sha(C / p)
    for l in open(C / f"data/public/{t}.jsonl"):
        for im in json.loads(l)["images"]: files["data/public/" + im] = sha(C / "data/public" / im)
fz = dict(files=files, fingerprint=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(), protocol_id="sokostate-maze-v11-1",
          scope_id="gp1118-mazeds", created_by="gp1118 experiment 1 maze-dataset 9x9 (advisor answers 2026-11-18)",
          sources=dict(boards={t: sha(f"data/boards_{t}.jsonl") for t in ("M0", "M12", "M3")}, gen_report=sha("data/gen_report.json")))
(C / "manifests/input-freeze-gp1118-mazeds.json").write_text(json.dumps(fz, ensure_ascii=False, indent=1) + "\n"); print("freeze files", len(files))
