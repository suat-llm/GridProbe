"""gp1118 exp 4: config roots for the merged R2-E0 model, byte-for-byte the R2 (Read) eval config except model id / path / provenance:
formal-config-gp1118-r2e0 (Sokoban E tasks, scope from formal-config-v12-ft) and formal-config-gp1118-r2e0-maze (maze M tasks, scope from
formal-config-maze-v11-ft). Decoding, TP2, max_model_len 36864, budgets = R2's."""
import os
import hashlib, json
from pathlib import Path
R = Path(os.environ.get('GP_WORK', 'work') + ''); D = R / 'gp1118/r2e0'; MID = 'gp1118/Qwen3-VL-8B-Thinking-R2E0'; MF = 'gp1118--Qwen3-VL-8B-Thinking-R2E0.json'
r2 = json.loads((R / 'formal-config-v12-ft/models/ft11--Qwen3-VL-8B-Thinking-R2.json').read_text())
man = json.loads((D / 'merged/MERGE_MANIFEST.json').read_text())
cfg = dict(r2); cfg.pop('fingerprint', None)
cfg.update(model_id=MID, revision='92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b+Qwen3-VL-8B-Thinking-R2E0-checkpoint-625', model_path=str(D / 'merged'))
cfg['ft'] = dict(r2['ft'], adapter=str(D / 'ckpt/checkpoint-625'), selection='last step (advisor: 取最后一步)', merge_manifest=str(D / 'merged/MERGE_MANIFEST.json'),
                 merged_weights_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((D / 'merged').glob('*.safetensors'))},
                 plan='gp1118 exp 4 R2-E0 (advisor answers 2026-11-18)',
                 note='R2-E0: training identical to R2 (train_r2.sh) except data = 20000 E0 image items (solver solution targets, empty think excluded from loss)')
cfg['fingerprint'] = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
for root, src, tasks in (('formal-config-gp1118-r2e0', 'formal-config-v12-ft', ['E0', 'E12', 'E3', 'E4']),
                         ('formal-config-gp1118-r2e0-maze', 'formal-config-maze-v11-ft', ['M0', 'M12', 'M3', 'M4'])):
    d = R / root; (d / 'models').mkdir(parents=True, exist_ok=True)
    (d / 'models' / MF).write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + '\n')
    fam = json.loads((R / src / 'models.json').read_text())['models']['ft11/Qwen3-VL-8B-Thinking-R2']
    (d / 'models.json').write_text(json.dumps({'models': {MID: dict(fam, config='models/' + MF)}}, indent=1) + '\n')
    sc = json.loads((R / src / 'run-scope.json').read_text())
    sc.update(purpose='gp1118 exp 4 R2-E0 eval (advisor answers 2026-11-18)', allowed_models=[MID], allowed_tasks=tasks, allowed_gpus=list(range(8)),
              output_root=str(R / 'gp1118/runs'), stop_requested=False, user_stop=False)
    (d / 'run-scope.json').write_text(json.dumps(sc, ensure_ascii=False, indent=1) + '\n')
print('ok', cfg['fingerprint'][:12])
