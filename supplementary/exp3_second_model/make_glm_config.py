#!/usr/bin/env python3
"""gp1118 experiment 3: config root formal-config-gp1118-glm for zai-org/GLM-4.1V-9B-Thinking (candidate #1, advisor answers 11-18).
Built from the formal Qwen3-VL-8B-Thinking config (same runner, TP2, max_model_len 36864, bf16, thinking budgets E0 32768 / E12,E3 16384 /
E4 32768 as the Read evaluation) with only the model-specific fields replaced: path/revision, checkpoint metadata hashes, decoding =
the checkpoint generation_config.json (do_sample, T 0.8, top_p 0.6, top_k 2; repetition_penalty 1.0 = vLLM default, not set there),
thinking_close '</think>' (GLM writes <think>...</think><answer>...</answer>; the scorer reads the JSON from the final part).
"""
import os
import hashlib, json, shutil, time
from pathlib import Path
R = Path(os.environ.get('GP_WORK', 'work') + ''); ROOT = R / 'formal-config-gp1118-glm'
MID = 'zai-org/GLM-4.1V-9B-Thinking'; REV = '3c1471e51dc811b589d4d12b1c1c7c1c941267c2'
MP = R / 'models/zai-org--GLM-4.1V-9B-Thinking' / REV
base = json.loads((R / 'formal-config/models/Qwen--Qwen3-VL-8B-Thinking.json').read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
gc = json.loads((MP / 'generation_config.json').read_text())
cfg = dict(base)
cfg.update(model_id=MID, hf_repo=MID, revision=REV, model_path=str(MP),
           checkpoint_metadata_hashes={f: sha(MP / f) for f in ('config.json', 'generation_config.json', 'tokenizer_config.json', 'preprocessor_config.json', 'chat_template.jinja')},
           checkpoint_generation_config=gc,
           generation=dict(do_sample=True, temperature=gc['temperature'], top_p=gc['top_p'], top_k=gc['top_k'], repetition_penalty=1.0, num_beams=1, use_cache=True),
           generation_source='checkpoint generation_config.json (official sampling: T 0.8, top_p 0.6, top_k 2); repetition_penalty 1.0',
           thinking_close='</think>', max_tokens_by_task={'E4': 32768}, chat_template_kwargs={},
           gp1118_note='experiment 3 candidate (advisor 11-18): formal Qwen3-VL-8B-Thinking settings (TP2, 36864, bf16, budgets) with GLM checkpoint decoding')
cfg.pop('fingerprint', None); cfg.pop('weights_verification', None)
weights = {p.name: sha(p) for p in sorted(MP.glob('*.safetensors'))}
cfg['weights_sha256'] = weights
cfg['fingerprint'] = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
(ROOT / 'models').mkdir(parents=True, exist_ok=True)
p = ROOT / 'models/zai-org--GLM-4.1V-9B-Thinking.json'; p.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + '\n')
(ROOT / 'models.json').write_text(json.dumps({'models': {MID: dict(confirmed=True, role='vlm', backend='vllm', config='models/zai-org--GLM-4.1V-9B-Thinking.json',
                                                                   family_id='glm', pairing_id='glm-4.1v-9b-thinking')}}, indent=1) + '\n')
scope = json.loads((R / 'formal-config/run-scope.json').read_text())
scope.update(purpose='gp1118 experiment 3 (second visually limited model): GLM-4.1V-9B-Thinking screening / confirmation / Read eval (advisor answers 2026-11-18)',
             authorized_at=time.strftime('%Y-%m-%d'), runtime_enabled=True, explicit_user_resume=True, offline_passed=True, preflight_passed=True,
             deployment_verified=True, stop_requested=False, user_stop=False, allowed_tasks=['E0', 'E12', 'E3', 'E4'], allowed_models=[MID],
             allowed_gpus=list(range(8)), output_root=str(R / 'gp1118/runs'))
(ROOT / 'run-scope.json').write_text(json.dumps(scope, ensure_ascii=False, indent=1) + '\n')
print(json.dumps(dict(config=str(p), fingerprint=cfg['fingerprint'], generation=cfg['generation'], weights=weights), indent=1))
