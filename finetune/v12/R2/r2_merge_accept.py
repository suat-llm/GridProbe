"""v12 R2 relaxed merge acceptance (coordinator decision 2026-11-01): finalize_merge_v12.py may fail ONLY on merger_differs_from_base
(one merger/deepstack tensor bitwise unchanged vs base: with answer-only labels its update stayed below bf16 resolution). Accept iff:
every other check true, saved_changed_vs_base >= len(saved)-1 (23 of 24), merger_equal_trained true (saved_exact == all, no saved_bad),
LoRA within tolerance (lora_within_bf16_tol, lora_bad empty), other tensors bitwise base. Then: MERGE_ACCEPT_R2.json (unchanged tensor name(s),
max |merged-base| = |trained-base| since merged == trained bitwise, plus the changed tensors' max diffs for context); original manifest kept as
MERGE_MANIFEST.finalize-original.json; MERGE_MANIFEST.json rewritten with all_checks_pass true + relaxed_accept block (so merge_to / make_configs_v12 /
check_v_merge proceed). Usage: r2_merge_accept.py MERGED_DIR CKPT_DIR ; exit 0 accepted, 1 not."""
import json, sys, shutil, torch
from pathlib import Path
from safetensors import safe_open
BASE = Path('/path/to/sokostate-bench/models/Qwen--Qwen3-VL-8B-Thinking/92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b')
M, CK = Path(sys.argv[1]), Path(sys.argv[2]); mp = M / 'MERGE_MANIFEST.json'; man = json.loads(mp.read_text())
if man.get('all_checks_pass'): print('already passing'); sys.exit(0)
ch, w = man['checks'], man['weight_checks']; n_saved = w['saved_exact'] + len(w['saved_bad'])
failing = [k for k, v in ch.items() if not v]
cond = dict(only_failing_is_merger_differs=failing == ['merger_differs_from_base'], saved_changed_ge_23=w['saved_changed_vs_base'] >= 23 and w['saved_changed_vs_base'] >= n_saved - 1,
            merger_equal_trained=bool(ch.get('merger_equal_trained')) and not w['saved_bad'], lora_within_tol=bool(ch.get('lora_within_bf16_tol')) and not w['lora_bad'],
            other_bitwise_base=bool(ch.get('other_tensors_bitwise_base')) and not w['other_bad'], metadata_identical=bool(ch.get('metadata_identical_to_base')))
ok = all(cond.values())
def index(d): return {k: d / f for k, f in json.loads((d / 'model.safetensors.index.json').read_text())['weight_map'].items()}
ib, im = index(BASE), index(M); rows = []
for k in sorted(ib):
    if not ('visual.merger' in k or 'deepstack_merger_list' in k): continue
    with safe_open(str(ib[k]), 'pt') as h: b = h.get_tensor(k)
    with safe_open(str(im[k]), 'pt') as h: m = h.get_tensor(k)
    d = (m.float() - b.float()).abs()
    rows.append(dict(name=k, shape=list(b.shape), bitwise_equal_base=bool(torch.equal(m, b)), max_abs_diff_trained_vs_base=float(d.max()),
                     base_max_abs=float(b.float().abs().max())))
unch = [r for r in rows if r['bitwise_equal_base']]
out = dict(merged=str(M), checkpoint=str(CK), decision='coordinator 2026-11-01: accept relaxed merge check for R2', conditions=cond, accepted=ok and len(unch) <= 1,
           n_saved_tensors=n_saved, unchanged_tensors=unch, changed_tensors_max_abs_diff=sorted(((r['name'], r['max_abs_diff_trained_vs_base']) for r in rows if not r['bitwise_equal_base']), key=lambda x: x[1])[:5],
           note='merged saved tensors are bitwise equal to the trained checkpoint (merger_equal_trained), so merged-vs-base = trained-vs-base')
(M / 'MERGE_ACCEPT_R2.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
if not out['accepted']: sys.exit(1)
shutil.copy2(mp, M / 'MERGE_MANIFEST.finalize-original.json')
man['relaxed_accept'] = dict(file='MERGE_ACCEPT_R2.json', original_manifest='MERGE_MANIFEST.finalize-original.json', original_all_checks_pass=False,
                             waived_check='merger_differs_from_base', unchanged_tensors=[r['name'] for r in unch])
man['all_checks_pass'] = True; mp.write_text(json.dumps(man, indent=1)); sys.exit(0)
