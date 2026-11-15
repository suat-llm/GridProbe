"""v0.12 COPY of finalize_merge.py (unchanged logic) with two env switches: FT_BASE = base model dir (default Qwen3-VL-8B-Thinking; Instruct for
Instruct-A/B), FT_TEXT_ONLY=1 = adapter trained on text-only data, so merger_differs_from_base is recorded but not required (merger gets no gradient).
v0.11 FT eval: finalize + verify a CPU-merged Thinking checkpoint (swift export output). CPU only.
Usage: finalize_merge.py <merged_dir> <adapter_ckpt_dir>
1. Metadata: every non-weight file of the base model is made byte-identical to the base (swift's differing version is moved,
   not deleted, to _swift_export_meta/); other swift-written non-weight files (args.json, README, chat_template.jinja, ...) are
   moved there too so vLLM sees exactly the base metadata.
2. Weights: same tensor names/shapes/dtypes as the base; LoRA targets == bf16(W0 + alpha/r * B@A) (fp32 reference, tolerance);
   merger + deepstack mergers == adapter modules_to_save tensors exactly; every other tensor bitwise equal to the base.
3. MERGE_MANIFEST.json with checks, sizes, md5 + sha256 of every file."""
import hashlib, json, os, re, shutil, sys, time
from pathlib import Path
import torch
from safetensors import safe_open

BASE = Path(os.environ.get('FT_BASE') or '/path/to/sokostate-bench/models/Qwen--Qwen3-VL-8B-Thinking/92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b')
TEXT_ONLY = os.environ.get('FT_TEXT_ONLY') == '1'
M, CK = Path(sys.argv[1]), Path(sys.argv[2])
torch.set_num_threads(16)


def digests(p):
    h1, h2 = hashlib.md5(), hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h1.update(b); h2.update(b)
    return h1.hexdigest(), h2.hexdigest()


def tensors(d):
    idx = d / 'model.safetensors.index.json'
    files = sorted(set(json.loads(idx.read_text())['weight_map'].values())) if idx.exists() else [p.name for p in d.glob('*.safetensors')]
    out = {}
    for f in files:
        with safe_open(str(d / f), 'pt') as h:
            for k in h.keys(): out[k] = (d / f, k)
    return out


def load(ref):
    with safe_open(str(ref[0]), 'pt') as h: return h.get_tensor(ref[1])


man = dict(merged_dir=str(M), adapter=str(CK), base=str(BASE), method='ms-swift 4.6.0 `swift export --merge_lora true --device_map cpu` (peft 0.20 merge_and_unload, bf16)',
           started=time.strftime('%F %T UTC', time.gmtime()), metadata={}, moved_to_swift_export_meta=[], checks={})
# ---- 1. metadata
aside = M / '_swift_export_meta'; aside.mkdir(exist_ok=True)
base_meta = [p.name for p in BASE.iterdir() if p.is_file() and not p.name.endswith('.safetensors') and p.name != 'model.safetensors.index.json']
for n in sorted(base_meta):
    src, dst = BASE / n, M / n
    if dst.exists() and dst.read_bytes() == src.read_bytes():
        man['metadata'][n] = 'identical (as written by swift)'; continue
    if dst.exists():
        if n == 'config.json':
            a, b = json.loads(src.read_text()), json.loads(dst.read_text())
            def flat(x, pre=''):
                o = {}
                for k, v in x.items():
                    if isinstance(v, dict): o.update(flat(v, pre + k + '.'))
                    else: o[pre + k] = v
                return o
            fa, fb = flat(a), flat(b)
            man['config_json_diff_swift_vs_base'] = {k: [fa.get(k), fb.get(k)] for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)}
        shutil.move(str(dst), str(aside / n)); man['moved_to_swift_export_meta'].append(n)
        man['metadata'][n] = 'differed -> replaced by base copy'
    else:
        man['metadata'][n] = 'missing -> base copy'
    shutil.copy2(src, dst)
for p in sorted(M.iterdir()):
    if p.is_file() and p.name not in base_meta and not p.name.endswith('.safetensors') and p.name not in ('model.safetensors.index.json', 'MERGE_MANIFEST.json'):
        shutil.move(str(p), str(aside / p.name)); man['moved_to_swift_export_meta'].append(p.name)
man['checks']['metadata_identical_to_base'] = all((M / n).read_bytes() == (BASE / n).read_bytes() for n in base_meta)
# ---- 2. weights
tb, tm = tensors(BASE), tensors(M)
man['checks']['tensor_names_equal'] = set(tb) == set(tm)
man['tensor_name_diff'] = dict(only_base=sorted(set(tb) - set(tm))[:20], only_merged=sorted(set(tm) - set(tb))[:20])
ac = json.loads((CK / 'adapter_config.json').read_text()); scale = ac['lora_alpha'] / ac['r']
assert not ac.get('use_dora') and not ac.get('use_rslora')
ad = {}
with safe_open(str(CK / 'adapter_model.safetensors'), 'pt') as h:
    for k in h.keys(): ad[k[len('base_model.model.'):]] = h.get_tensor(k)
lora = {k[:-len('.lora_A.weight')] for k in ad if k.endswith('.lora_A.weight')}
saved = {k for k in ad if 'lora_' not in k}
man['adapter'] = dict(lora_modules=len(lora), modules_to_save_tensors=len(saved), scale=scale)
stats = dict(lora_checked=0, lora_max_abs_err=0.0, lora_max_rel_err=0.0, lora_changed=0, lora_bad=[], saved_exact=0, saved_bad=[],
             saved_changed_vs_base=0, other_exact=0, other_bad=[], shape_dtype_bad=[])
for k in sorted(tb):
    if k not in tm: continue
    b, m = load(tb[k]), load(tm[k])
    if b.shape != m.shape or b.dtype != m.dtype: stats['shape_dtype_bad'].append(k); continue
    mod = k[:-len('.weight')] if k.endswith('.weight') else None
    if mod in lora:
        ref = (b.float() + scale * (ad[mod + '.lora_B.weight'].float() @ ad[mod + '.lora_A.weight'].float()))
        err = (m.float() - ref).abs(); e = err.max().item(); rel = e / (ref.abs().max().item() + 1e-12)
        stats['lora_checked'] += 1; stats['lora_max_abs_err'] = max(stats['lora_max_abs_err'], e); stats['lora_max_rel_err'] = max(stats['lora_max_rel_err'], rel)
        stats['lora_changed'] += int(not torch.equal(m, b))
        # bf16 rounding of a value |x| has error <= 2^-8 |x|; allow two roundings
        if not bool((err <= (ref.abs() * 2 ** -7 + 1e-6)).all()): stats['lora_bad'].append(k)
    elif k in saved:
        if torch.equal(m, ad[k].to(m.dtype)) and ad[k].dtype == m.dtype: stats['saved_exact'] += 1
        else: stats['saved_bad'].append(k)
        stats['saved_changed_vs_base'] += int(not torch.equal(m, b))
    else:
        if torch.equal(m, b): stats['other_exact'] += 1
        else: stats['other_bad'].append(k)
man['weight_checks'] = stats
man['checks'].update(lora_all_targets_found=stats['lora_checked'] == len(lora), lora_within_bf16_tol=not stats['lora_bad'],
                     lora_all_changed=stats['lora_changed'] == len(lora), merger_equal_trained=stats['saved_exact'] == len(saved) and not stats['saved_bad'],
                     merger_differs_from_base=stats['saved_changed_vs_base'] == len(saved), other_tensors_bitwise_base=not stats['other_bad'],
                     shapes_dtypes_equal=not stats['shape_dtype_bad'])
# ---- 3. digests
files = {}
for p in sorted(M.rglob('*')):
    if p.is_file() and p.name != 'MERGE_MANIFEST.json':
        md5, sha = digests(p); files[str(p.relative_to(M))] = dict(size=p.stat().st_size, md5=md5, sha256=sha)
man['files'] = files
man['weights_sha256'] = {n: v['sha256'] for n, v in files.items() if n.endswith('.safetensors') and '/' not in n}
man['total_weight_bytes'] = sum(v['size'] for n, v in files.items() if n.endswith('.safetensors') and '/' not in n)
if TEXT_ONLY: man['info_text_only'] = dict(merger_differs_from_base=man['checks'].pop('merger_differs_from_base'))
man['all_checks_pass'] = all(man['checks'].values())
man['finished'] = time.strftime('%F %T UTC', time.gmtime())
(M / 'MERGE_MANIFEST.json').write_text(json.dumps(man, indent=1))
print(json.dumps(dict(checks=man['checks'], adapter=man['adapter'], lora_max_abs_err=stats['lora_max_abs_err'], lora_max_rel_err=stats['lora_max_rel_err'],
                      moved=man['moved_to_swift_export_meta'], config_diff=man.get('config_json_diff_swift_vs_base'), total_weight_bytes=man['total_weight_bytes'],
                      all_checks_pass=man['all_checks_pass']), indent=1))
sys.exit(0 if man['all_checks_pass'] else 1)
