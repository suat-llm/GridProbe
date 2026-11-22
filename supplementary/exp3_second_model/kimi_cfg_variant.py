"""gp1118 exp 3: make Kimi config roots for a model variant. usage: kimi_cfg_variant.py MODEL_ID MODEL_PATH SUFFIX [NOTE]
Creates formal-config-gp1118-kimi{SUFFIX} (E tasks), -e0plus (E0) and -maze (M tasks) from the base Kimi config (formal-config-gp1118-kimi)
with model_id / model_path / checkpoint metadata hashes replaced (decoding, TP2, budgets unchanged). Maze scope from formal-config-maze-v11."""
import os
import hashlib, json, sys
from pathlib import Path
R = Path(os.environ.get('GP_WORK', 'work') + ''); MID, MP, SUF = sys.argv[1], Path(sys.argv[2]), sys.argv[3]; NOTE = sys.argv[4] if len(sys.argv) > 4 else ''
BMF = 'moonshotai--Kimi-VL-A3B-Thinking-2506.json'; base = json.loads((R / 'formal-config-gp1118-kimi/models' / BMF).read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
cfg = {k: v for k, v in base.items() if k != 'fingerprint'}
cfg.update(model_id=MID, model_path=str(MP), checkpoint_metadata_hashes={f: sha(MP / f) for f in base['checkpoint_metadata_hashes']},
           weights_sha256={p.name: sha(p) for p in sorted(MP.glob('*.safetensors'))})
if NOTE: cfg['ft_note'] = NOTE
cfg['fingerprint'] = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
MF = MID.replace('/', '--') + '.json'; fam = dict(confirmed=True, role='vlm', backend='vllm', config='models/' + MF, family_id='kimi', pairing_id='kimi-vl-a3b-thinking')
for root, src, tasks in ((f'formal-config-gp1118-kimi{SUF}', 'formal-config-gp1118-kimi', ['E0', 'E12', 'E3', 'E4']),
                         (f'formal-config-gp1118-kimi{SUF}-e0plus', 'formal-config-gp1118-kimi-e0plus', ['E0']),
                         (f'formal-config-gp1118-kimi{SUF}-maze', 'formal-config-maze-v11', ['M0', 'M12', 'M3', 'M4'])):
    d = R / root; (d / 'models').mkdir(parents=True, exist_ok=True); (d / 'models' / MF).write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + '\n')
    (d / 'models.json').write_text(json.dumps({'models': {MID: fam}}, indent=1) + '\n')
    sc = json.loads((R / src / 'run-scope.json').read_text())
    sc.update(allowed_models=[MID], allowed_tasks=tasks, purpose=f'gp1118 exp 3 {MID} ({root})', stop_requested=False, user_stop=False,
              configs={MID: {'config': 'models/' + MF, 'sha256': sha(d / 'models' / MF)}})
    (d / 'run-scope.json').write_text(json.dumps(sc, ensure_ascii=False, indent=1) + '\n')
print('ok', MID, cfg['fingerprint'][:12])
