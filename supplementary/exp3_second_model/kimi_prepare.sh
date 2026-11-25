#!/bin/bash
# Experiment 3, step 1: download Kimi-VL-A3B-Thinking-2506 at the pinned revision, make the training copies of the checkpoint,
# the three benchmark code copies with the Kimi backend patch, the maze input freeze for the patched copy, and the base Kimi configs.
# Needs: $GP_WORK/code-v11 (formal items built), $GP_WORK/code-v11e (E0+ copy, see e0plus/), $GP_WORK/maze-v11/code (benchmark/ +
# maze/benchmark_overrides with the maze items, freeze manifests/input-freeze-maze-v11.json), and the GLM config roots written by
# make_glm_config.py and setup_glm_e0plus.py (kimi_setup.py starts from them).
# usage: kimi_prepare.sh          (HF_ENDPOINT may point to a mirror)
set -eu
R=${GP_WORK:?set GP_WORK}; G=$R/gp1118; K=$G/kimi; HERE=$(cd "$(dirname "$0")" && pwd)
REPO=moonshotai/Kimi-VL-A3B-Thinking-2506; REV=aa1730989e7558695b44ee493623e03bd325a994
MP=$R/models/moonshotai--Kimi-VL-A3B-Thinking-2506/$REV
mkdir -p "$K"
[ -e "$MP/model.safetensors.index.json" ] || python -c "from huggingface_hub import snapshot_download as d; d('$REPO', revision='$REV', local_dir='$MP', max_workers=8)"

# Training copy: kimi_train_patch*.py patch its modeling_kimi_vl.py in place (weights are linked, not copied).
# train-model-orig keeps the original code next to the same weights; it is the base for kimi_fix_fp32.py and kimi_merge_check.py.
TM=$K/train-model/$REV; BO=$K/train-model-orig
for d in "$TM" "$BO"; do
  [ -e "$d/config.json" ] && continue; mkdir -p "$d"
  for f in "$MP"/*; do case "$f" in *.safetensors) ln -s "$f" "$d/";; *) cp -r "$f" "$d/";; esac; done
done

# Benchmark copies. kimi_setup.py copies code-v11 -> kimi/code and code-v11e -> kimi/code-e0p and patches both;
# the maze copy is made and patched here.
python "$HERE/kimi_setup.py"
MZ=$K/mazecode
[ -e "$MZ" ] || cp -r "$R/maze-v11/code" "$MZ"
grep -q 'gp1118 kimi patch' "$MZ/runtime/vllm_backend.py" || patch -p1 -d "$MZ" < "$HERE/kimi_vllm_backend.patch"
# The maze freeze also hashes runtime/: write a copy with the patched vllm_backend.py hash (the runner checks every listed hash).
cd "$MZ" && python -B - <<'EOF'
import hashlib, json, sys; from pathlib import Path
sys.path.insert(0, '.'); from runtime.common import fingerprint
src = Path('manifests/input-freeze-maze-v11.json'); d = json.loads(src.read_text()); f = 'runtime/vllm_backend.py'
old = d['files'][f]; d['files'][f] = hashlib.sha256(Path(f).read_bytes()).hexdigest()
d.update(scope_id=d['scope_id'] + '+gp1118-kimi', fingerprint=fingerprint(d['files']),
         gp1118_note=f'copy of {src.name}; only {f} changed (Kimi patches: trust_remote_code from config + HF-metadata fallback), old sha {old}')
Path('manifests/input-freeze-maze-v11-kimi.json').write_text(json.dumps(d, ensure_ascii=False, indent=1) + '\n'); print('freeze ok', d['files'][f][:12])
EOF
# Base-model config roots for the pre-training checks: formal-config-gp1118-kimi-base{,-e0plus,-maze} (the maze one is used for M0).
python "$HERE/kimi_cfg_variant.py" "$REPO" "$MP" -base "base checkpoint (maze root)"
echo "done: $MP, $TM, $BO, $K/{code,code-e0p,mazecode}"
