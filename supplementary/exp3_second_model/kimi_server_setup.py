"""gp1118 exp 3 Kimi-VL-A3B-Thinking-2506 (vLLM, 2 GPUs per model).
Code: kimi/code (copy of glm/code = code-v11) and kimi/code-e0p (copy of code-v11e) with the two Kimi-only patches in runtime/vllm_backend.py:
 1. trust_remote_code from the model config (Kimi ships its tokenizer/processor as remote code);
 2. HF-metadata fallback: Kimi's remote processor rejects transformers-5 nested image lists in apply_chat_template(tokenize=True);
    then processor(text=[rendered prompt], images=...) is used for the metadata only. vLLM input unchanged.
Config: formal Qwen3-VL-8B-Thinking settings (TP2, max_model_len 36864, bf16, budgets E0 32768 / E12,E3 16384 / E4 32768),
Kimi checkpoint decoding (generation_config.json: T 0.6), thinking_close '◁/think▷'."""
import os
import hashlib, json, shutil
from pathlib import Path
R = Path(os.environ.get('GP_WORK', 'work') + ''); G = R / 'gp1118'
MID = 'moonshotai/Kimi-VL-A3B-Thinking-2506'; REV = 'aa1730989e7558695b44ee493623e03bd325a994'; MF = 'moonshotai--Kimi-VL-A3B-Thinking-2506.json'
MP = R / 'models/moonshotai--Kimi-VL-A3B-Thinking-2506' / REV
P1 = [("local = dict(local_files_only=True, trust_remote_code=False)", "local = dict(local_files_only=True, trust_remote_code=bool(cfg.get('trust_remote_code', False)))  # gp1118 kimi patch"),
      ("dtype='bfloat16', trust_remote_code=False, seed=0,", "dtype='bfloat16', trust_remote_code=bool(cfg.get('trust_remote_code', False)), seed=0,")]
P2 = [("""                inputs = self.processor.apply_chat_template(hf_messages, tokenize=True, return_dict=True, return_tensors='pt',
                                                            add_generation_prompt=True, **kwargs)
                hf_length = int(inputs['input_ids'].shape[-1]); meta = generic_image_metadata(inputs, self.processor, self.hf_config)""",
       """                try:
                    inputs = self.processor.apply_chat_template(hf_messages, tokenize=True, return_dict=True, return_tensors='pt',
                                                                add_generation_prompt=True, **kwargs)
                except (ValueError, TypeError):   # gp1118 kimi patch 2: remote processor rejects nested image lists
                    inputs = self.processor(text=[text], images=images or None, return_tensors='pt')
                hf_length = int(inputs['input_ids'].shape[-1])
                try: meta = generic_image_metadata(inputs, self.processor, self.hf_config)
                except Exception as e: meta = dict(visual_tokens=None, processed_image_sizes=None, image_grid_thw=None, image_metadata_error=str(e)[:200])""")]
for src, dst in ((R / 'code-v11', G / 'kimi/code'), (R / 'code-v11e', G / 'kimi/code-e0p')):
    if not dst.exists(): shutil.copytree(src, dst, ignore=shutil.ignore_patterns('runs', '__pycache__'))
    (dst / 'runs').mkdir(exist_ok=True)
    vb = dst / 'runtime/vllm_backend.py'; s = vb.read_text()
    if 'gp1118 kimi patch' not in s:
        for a, b in P1 + P2:
            assert s.count(a) == 1, (dst, a[:50]); s = s.replace(a, b)
        vb.write_text(s)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
base = json.loads((R / 'formal-config-gp1118-glm/models/zai-org--GLM-4.1V-9B-Thinking.json').read_text())
gc = json.loads((MP / 'generation_config.json').read_text())
cfg = {k: v for k, v in base.items() if k not in ('weights_sha256', 'gp1118_note', 'fingerprint')}
cfg.update(model_id=MID, hf_repo=MID, revision=REV, model_path=str(MP), trust_remote_code=True,
           checkpoint_metadata_hashes={f: sha(MP / f) for f in ('config.json', 'generation_config.json', 'tokenizer_config.json', 'preprocessor_config.json', 'chat_template.jinja')},
           checkpoint_generation_config=gc, generation=dict(do_sample=True, temperature=gc['temperature'], top_p=1.0, top_k=-1, repetition_penalty=1.0, num_beams=1, use_cache=True),
           generation_source='checkpoint generation_config.json (do_sample, T 0.6; no top_p/top_k fields)', thinking_close='◁/think▷',
           weights_sha256={p.name: sha(p) for p in sorted(MP.glob('*.safetensors'))},
           gp1118_note='exp 3 candidate #2 (advisor 11-18): formal Thinking settings (TP2, 36864, budgets), Kimi checkpoint decoding, trust_remote_code for its processor')
cfg['fingerprint'] = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
fam = dict(confirmed=True, role='vlm', backend='vllm', config='models/' + MF, family_id='kimi', pairing_id='kimi-vl-a3b-thinking')
for root, src_scope, tasks in (('formal-config-gp1118-kimi', 'formal-config-gp1118-glm', ['E0', 'E12', 'E3', 'E4']),
                               ('formal-config-gp1118-kimi-e0plus', 'formal-config-gp1118-glm-e0plus', ['E0'])):
    d = R / root; (d / 'models').mkdir(parents=True, exist_ok=True)
    (d / 'models' / MF).write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + '\n')
    (d / 'models.json').write_text(json.dumps({'models': {MID: fam}}, indent=1) + '\n')
    sc = json.loads((R / src_scope / 'run-scope.json').read_text())
    sc.update(allowed_models=[MID], allowed_tasks=tasks, purpose=f'gp1118 exp 3 Kimi-VL-A3B-Thinking-2506 ({root})', configs={MID: {'config': 'models/' + MF, 'sha256': sha(d / 'models' / MF)}})
    if root.endswith('e0plus'): sc['output_root'] = str(G / 'kimi/e0plus/runs')
    (d / 'run-scope.json').write_text(json.dumps(sc, ensure_ascii=False, indent=1) + '\n')
print('ok', cfg['fingerprint'][:12], cfg['generation'])
