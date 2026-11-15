"""FT plan v2.1 Exp2 (Instruct-E2rule, 2026-11-02) COPY of rl/make_configs_rl.py: adds root formal-config-v15-exp2 -> code-v11/runs/v15-exp2;
base_merged = ORIGINAL Qwen3-VL-8B-Instruct; plan/purpose strings changed; everything else unchanged.
RL pilot (2026-11-01) COPY of make_configs_v12.py: adds root formal-config-v13-rl -> code-v11/runs/v13-rl; plan/note strings changed.
v12 (plan v2.1) config builder: add ONE fine-tuned merged model to a v12 config root with the SAME procedure as
make_configs_v11_ft.py / make_configs_v11_ft_V.py (formal builder code/scripts/build_model_config.py with the formal base model's
args, + ft provenance, fingerprint recomputed). Roots are created on first use (formal roots and formal-config-v11-ft untouched):
  formal-config-v12-ft   -> output root code-v11/runs/v12-ft   (final models R1, R1b, Instruct-A, Instruct-B)
  formal-config-v12-gate -> output root code-v11/runs/v12-gate (exp1-backup checkpoint gate: 200 E3 text items)
Thinking: vllm TP2, max_model_len 36864, T1.0/top_p0.95/top_k20 from the checkpoint generation_config, max_tokens_by_task E4=32768
(as the ft11 configs; E0 32768 and E12/E3 16384 are the code defaults). Instruct: formal Instruct entry (vllm TP1, max_model_len 8192,
greedy, 1024 tokens = code defaults), nothing added.
Usage: make_configs_v12.py ROOT_NAME MODEL_ID KIND(thinking|instruct) MERGED_DIR CKPT_DIR NOTE"""
import json, hashlib, subprocess, sys, time, fcntl
from pathlib import Path
R = Path('/path/to/gridprobe-workdir'); PY = str(R / 'envs/vllm/bin/python')
root_name, mid, kind, merged, ck, note = sys.argv[1:7]
ROOT = R / root_name; MERGED = Path(merged); CK = Path(ck)
OUTROOT = {'formal-config-v12-ft': R / 'code-v11/runs/v12-ft', 'formal-config-v12-gate': R / 'code-v11/runs/v12-gate', 'formal-config-v13-rl': R / 'code-v11/runs/v13-rl', 'formal-config-v15-exp2': R / 'code-v11/runs/v15-exp2'}[root_name]
BASE_P = R / ('formal-config/models/Qwen--Qwen3-VL-8B-Thinking.json' if kind == 'thinking' else 'formal-config/models/Qwen--Qwen3-VL-8B-Instruct.json')
BASE = json.loads(BASE_P.read_text()); V11 = json.loads((R / 'formal-config-v11/run-scope.json').read_text())
assert json.loads((MERGED / 'MERGE_MANIFEST.json').read_text())['all_checks_pass']
ROOT.mkdir(exist_ok=True); lockf = open(ROOT / '.lock', 'w'); fcntl.flock(lockf, fcntl.LOCK_EX)
slug = mid.replace('/', '--').replace(':', '@'); p = ROOT / f'models/{slug}.json'
if p.exists(): print('EXISTS', p); sys.exit(0)


def fp(cfg):
    c = {k: v for k, v in cfg.items() if k != 'fingerprint'}
    cfg['fingerprint'] = hashlib.sha256(json.dumps(c, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
    return cfg


cmd = [PY, '-B', str(R / 'code/scripts/build_model_config.py'), '--config-root', str(ROOT), '--model-id', mid,
       '--hf-repo', BASE['hf_repo'], '--revision', f"{BASE['revision']}+{mid.split('/')[-1]}-{CK.name}", '--path', str(MERGED),
       '--backend', 'vllm', '--role', 'vlm', '--decode-kind', kind, '--family-id', 'qwen3',
       '--gpus', str(BASE.get('visible_gpu_count', BASE['tensor_parallel_size'])),
       '--tensor-parallel', str(BASE['tensor_parallel_size']), '--max-model-len', str(BASE['max_model_len']),
       '--gpu-memory-utilization', str(BASE['gpu_memory_utilization']), '--batch-size', str(BASE['batch_size']), '--env-python', BASE['env_python']]
if kind == 'thinking': cmd += ['--thinking-close', BASE['thinking_close']]
print(subprocess.check_output(cmd, text=True).strip())
cfg = json.loads(p.read_text()); man = json.loads((MERGED / 'MERGE_MANIFEST.json').read_text())
if kind == 'thinking': cfg['max_tokens_by_task'] = {'E4': 32768}
cfg.update(ft=dict(base_model_id=BASE['model_id'], base_config=str(BASE_P), base_fingerprint=BASE['fingerprint'], adapter=str(CK),
                   selection=str(CK.parent / 'BEST.json'), merge=man.get('method'), merged_weights_sha256=man.get('weights_sha256'),
                   merge_manifest=str(MERGED / 'MERGE_MANIFEST.json'), plan='FT plan v2.1 Exp2 Instruct-E2rule (original Instruct + LM LoRA r16 on 20k pure-text E3 rule items, 2 epochs, vision frozen), 2026-11-02', base_merged='/data/shared/models/Qwen/Qwen3-VL-8B-Instruct', note=note),
           v12_note=('v0.12 FT eval (plan v2.1): decoding, TP, max_model_len = formal ' + BASE['model_id'] +
                     ('; budgets E0 32768, E12/E3 16384, E4 32768 (as ft11 configs).' if kind == 'thinking' else '; greedy, 1024 tokens (formal Instruct).')))
fp(cfg); p.write_text(json.dumps(cfg, ensure_ascii=False, indent=1))
keys = ('backend', 'model_role', 'decode_kind', 'dtype', 'tensor_parallel_size', 'max_model_len', 'gpu_memory_utilization', 'batch_size', 'generation',
        'thinking_close', 'chat_template_kwargs', 'checkpoint_metadata_hashes', 'checkpoint_generation_config', 'environment', 'env_python', 'visible_gpu_count')
same = {k: cfg.get(k) == BASE.get(k) for k in keys if k in BASE or k in cfg}
sc_p = ROOT / 'run-scope.json'
if sc_p.exists():
    ts = time.strftime('%Y%m%dT%H%M%S', time.gmtime()); (ROOT / f'run-scope.json.pre-{slug}-{ts}').write_bytes(sc_p.read_bytes())
    scope = json.loads(sc_p.read_text())
else:
    scope = dict(purpose=f'FT plan v2.1 Exp2 Instruct-E2rule eval (2026-11-02) [{root_name}]: merged fine-tuned Qwen3-VL-8B models on the formal tasks; prompts, items, '
                         'decoding and scoring unchanged (code-v11).', authorized_at='2026-11-02',
                 **{k: V11[k] for k in ('runtime_enabled', 'explicit_user_resume', 'offline_passed', 'preflight_passed', 'deployment_verified',
                                        'input_freeze', 'acceptance', 'validation')},
                 stop_requested=False, user_stop=False, allowed_tasks=['E0', 'E12', 'E3', 'E4'], allowed_models=[], allowed_gpus=[0, 1, 2, 3, 4, 5, 6, 7],
                 output_root=str(OUTROOT), code_build_scope=V11['code_build_scope'], configs={},
                 pause='Set stop_requested to true: every run re-checks this gate before each batch and stops before dispatching it.')
scope['allowed_models'] = sorted(set(scope['allowed_models']) | {mid})
scope['configs'][mid] = dict(config=f'models/{slug}.json', sha256=hashlib.sha256(p.read_bytes()).hexdigest())
sc_p.write_text(json.dumps(scope, ensure_ascii=False, indent=1))
print(json.dumps({mid: dict(config=str(p), fingerprint=cfg['fingerprint'], same_as_formal=same)}, indent=1))
sys.exit(0 if all(same.values()) else 1)
