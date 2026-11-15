"""make_config_maze_v2.py -- extra config roots for the M_maze runs queued 2026-11-02 (new roots; existing roots untouched).
Same procedure as make_config_maze.py: model JSONs copied BYTE-IDENTICAL from the config root that produced that model's Sokoban
results (so decoding, TP, max_model_len, batch, revision and fingerprint are exactly the Sokoban ones; only the task names differ).
  formal-config-maze-v11-ft   fine-tuned merged models, configs from formal-config-v12-ft (the v12 FT Sokoban evals):
                              ft11/Qwen3-VL-8B-Thinking-R2, ft11/Qwen3-VL-8B-Instruct-A, ft11/Qwen3-VL-8B-Instruct-B
                              (their max_tokens_by_task {'E4': 32768} is keyed by Sokoban task name, so it never applies to M0/M12/M3/M4:
                              maze budgets = code defaults M0 32768, M12/M3/M4 16384 thinking / 1024 instruct = the base maze runs)
  formal-config-maze-v11-p12  handbook P1/P2 models: OpenGVLab/InternVL3_5-8B-HF from formal-config-v11 (v0.11 A1 fixed thinking budget,
                              T0.6/top_p0.95/top_k50, TP2, 36864), openbmb/MiniCPM-V-4_6, Qwen/Qwen3-8B:nothink, Qwen/Qwen3-8B:thinking from
                              formal-config (the formal Sokoban configs)
allowed_gpus = 0,3,4,5,6,7 (GPUs 1,2 released by the user 2026-11-02).
Usage: make_config_maze_v2.py            create both roots
       make_config_maze_v2.py add ROOT MODEL_ID SRC_ROOT   add one model to an existing root (e.g. the Instruct exp2 model later;
                                                             run-scope.json backed up as run-scope.json.pre-<slug>-<ts>)"""
import hashlib, json, shutil, sys, time
from pathlib import Path
R = Path('/path/to/gridprobe-workdir'); MZ = R / 'maze-v11'
V11 = json.loads((R / 'formal-config-v11/run-scope.json').read_text())
FREEZE = MZ / 'code/manifests/input-freeze-maze-v11.json'
GPUS = [0, 3, 4, 5, 6, 7]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def copy_model(root, mid, src):
    srcroot = R / src; entry = json.loads((srcroot / 'models.json').read_text())['models'][mid]
    dst = root / entry['config']; shutil.copy2(srcroot / entry['config'], dst)
    assert sha(dst) == sha(srcroot / entry['config'])
    return entry, dict(config=entry['config'], sha256=sha(dst), copied_from=str(srcroot / entry['config']))


def make(root_name, models, purpose):
    root = R / root_name
    if root.exists(): print('EXISTS', root); return
    (root / 'models').mkdir(parents=True)
    reg = {}; configs = {}
    for mid, src in models:
        reg[mid], configs[mid] = copy_model(root, mid, src)
    (root / 'models.json').write_text(json.dumps({'models': reg}, indent=1, ensure_ascii=False) + '\n')
    scope = dict(purpose=purpose, authorized_at='2026-11-02', **{k: V11[k] for k in ('runtime_enabled', 'explicit_user_resume', 'offline_passed', 'preflight_passed', 'deployment_verified', 'acceptance', 'validation')},
                 input_freeze=dict(manifest=str(FREEZE), sha256=sha(FREEZE)), stop_requested=False, user_stop=False,
                 allowed_tasks=['M0', 'M12', 'M3', 'M4'], allowed_models=[m for m, _ in models], allowed_gpus=GPUS,
                 output_root=str(MZ / 'runs'), code_root=str(MZ / 'code'), configs=configs,
                 code_build_scope=dict(note='maze-v11/code = code-v11 copy + task registration of M0/M12/M3/M4 (runtime/*.orig-code-v11 are the unpatched files); items from maze-v11/build_items.py'),
                 pause='Set stop_requested to true: every run re-checks this gate before each batch and stops before dispatching it.')
    (root / 'run-scope.json').write_text(json.dumps(scope, indent=1, ensure_ascii=False) + '\n'); print('created', root, list(configs))


def add(root_name, mid, src):
    root = R / root_name; sc_p = root / 'run-scope.json'; reg_p = root / 'models.json'
    reg = json.loads(reg_p.read_text())
    if mid in reg['models']: print('EXISTS', mid); return
    slug = mid.replace('/', '--').replace(':', '@'); ts = time.strftime('%Y%m%dT%H%M%S', time.gmtime())
    (root / f'run-scope.json.pre-{slug}-{ts}').write_bytes(sc_p.read_bytes()); (root / f'models.json.pre-{slug}-{ts}').write_bytes(reg_p.read_bytes())
    entry, conf = copy_model(root, mid, src)
    reg['models'][mid] = entry; reg_p.write_text(json.dumps(reg, indent=1, ensure_ascii=False) + '\n')
    scope = json.loads(sc_p.read_text()); scope['allowed_models'] = sorted(set(scope['allowed_models']) | {mid}); scope['configs'][mid] = conf
    sc_p.write_text(json.dumps(scope, indent=1, ensure_ascii=False) + '\n'); print('added', mid, 'to', root)


if len(sys.argv) > 1 and sys.argv[1] == 'add':
    add(*sys.argv[2:5]); sys.exit(0)
make('formal-config-maze-v11-ft',
     [('ft11/Qwen3-VL-8B-Thinking-R2', 'formal-config-v12-ft'), ('ft11/Qwen3-VL-8B-Instruct-A', 'formal-config-v12-ft'), ('ft11/Qwen3-VL-8B-Instruct-B', 'formal-config-v12-ft')],
     'M_maze cross-game transfer of the fine-tuned models (微调实验手册 §5 "迷宫 M12/M3/M4 主皮肤 + 文字"; user 2026-11-02 complete the plan): '
     'merged FT weights, configs byte-identical to their Sokoban FT eval configs (formal-config-v12-ft).')
make('formal-config-maze-v11-p12',
     [('OpenGVLab/InternVL3_5-8B-HF', 'formal-config-v11'), ('openbmb/MiniCPM-V-4_6', 'formal-config'),
      ('Qwen/Qwen3-8B:nothink', 'formal-config'), ('Qwen/Qwen3-8B:thinking', 'formal-config')],
     'M_maze handbook P1/P2 models (迷宫对照实验手册 §3.3; user 2026-11-02 complete the plan): InternVL3.5-8B with the v0.11 fixed thinking '
     'budget config, MiniCPM-V-4.6 and Qwen3-8B (text-only LLM, nothink/thinking) with the formal Sokoban configs.')
# 2026-11-02 fix (coordinator): InternVL M12 must decode exactly as its formal Sokoban E12 run (formal-config InternVL: instruct, greedy,
# 1024 tokens, TP1, max_model_len 8192, fingerprint e6b436d5; A1 re-budgeted only E0/E3/E4/E0+). Separate root because one root holds one
# config per model id; used only for mz-IVL-M12-main (maze_job.sh key IVE).
make("formal-config-maze-v11-p12-e12", [("OpenGVLab/InternVL3_5-8B-HF", "formal-config")],
     "M_maze InternVL3.5-8B M12 only: formal Sokoban E12 config (direct, greedy 1,024), as its Sokoban E12 row.")
