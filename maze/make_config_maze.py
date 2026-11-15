"""make_config_maze.py -- config roots for the M_maze runs (new roots; formal roots untouched).
  formal-config-maze-v11      open models: model JSONs copied BYTE-IDENTICAL from formal-config/models (the formal Sokoban
                              configs: same revision, vLLM TP, max_model_len, batch, decoding), registry entries copied.
  formal-config-api-maze-v11  closed models (prepared only, stop_requested=true): GPT config from formal-config-api-v11-mf,
                              Gemini config from formal-config-api-v11 (official API).
run-scope: gates copied from formal-config-v11; allowed_tasks M0/M12/M3/M4; input freeze = maze-v11/code/manifests/input-freeze-maze-v11.json."""
import hashlib, json, shutil, sys
from pathlib import Path
R = Path('/path/to/gridprobe-workdir'); MZ = R / 'maze-v11'
V11 = json.loads((R / 'formal-config-v11/run-scope.json').read_text())
FREEZE = MZ / 'code/manifests/input-freeze-maze-v11.json'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def make(root_name, src_root, models, purpose, out_root, stop):
    root = R / root_name
    if root.exists(): print('EXISTS', root); return
    (root / 'models').mkdir(parents=True)
    reg_src = json.loads((R / src_root / 'models.json').read_text())['models'] if isinstance(src_root, str) else None
    reg = {}; configs = {}
    for mid, src in models:
        srcroot = R / src; entry = json.loads((srcroot / 'models.json').read_text())['models'][mid]
        dst = root / entry['config']; shutil.copy2(srcroot / entry['config'], dst)
        assert sha(dst) == sha(srcroot / entry['config'])
        reg[mid] = entry; configs[mid] = dict(config=entry['config'], sha256=sha(dst), copied_from=str(srcroot / entry['config']))
    (root / 'models.json').write_text(json.dumps({'models': reg}, indent=1, ensure_ascii=False) + '\n')
    scope = dict(purpose=purpose, authorized_at='2026-11-01', **{k: V11[k] for k in ('runtime_enabled', 'explicit_user_resume', 'offline_passed', 'preflight_passed', 'deployment_verified', 'acceptance', 'validation')},
                 input_freeze=dict(manifest=str(FREEZE), sha256=sha(FREEZE)), stop_requested=stop, user_stop=False,
                 allowed_tasks=['M0', 'M12', 'M3', 'M4'], allowed_models=[m for m, _ in models], allowed_gpus=[0, 1, 2, 3, 4, 5, 6, 7],
                 output_root=str(out_root), code_root=str(MZ / 'code'), configs=configs,
                 code_build_scope=dict(note='maze-v11/code = code-v11 copy + task registration of M0/M12/M3/M4 (runtime/*.orig-code-v11 are the unpatched files); items from maze-v11/build_items.py'),
                 pause='Set stop_requested to true: every run re-checks this gate before each batch and stops before dispatching it.')
    (root / 'run-scope.json').write_text(json.dumps(scope, indent=1, ensure_ascii=False) + '\n'); print('created', root, list(configs))


make('formal-config-maze-v11', None, [('Qwen/Qwen3-VL-8B-Instruct', 'formal-config'), ('Qwen/Qwen3-VL-8B-Thinking', 'formal-config'), ('Qwen/Qwen3-VL-32B-Instruct', 'formal-config')],
     'M_maze second-game runs (handbook 迷宫对照实验手册.md, user 2026-11-01 "先把迷宫那些都做出来，测试也都先跑着"): open models with the formal Sokoban configs.',
     MZ / 'runs', False)
if len(sys.argv) > 1 and sys.argv[1] == 'api':
    make('formal-config-api-maze-v11', None, [tuple(x.split('=')) for x in sys.argv[2:]],
         'M_maze closed models: PREPARED ONLY, not authorized to run yet (stop_requested=true).', MZ / 'runs-api', True)
