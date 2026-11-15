"""thinking-V checkpoint eval200 = ft-v11/eval_locate.py UNCHANGED (same items, prompts, decoding, scoring), run with its vLLM engine on a
CPU-merged copy of the checkpoint (merge_export procedure + finalize_merge.py; metadata byte-identical to the base). Reason: with the LM
frozen the model keeps thinking (thousands of tokens), and eval_locate's HF+peft engine would need hours per checkpoint; the base anchor used
this same vLLM path. Usage: eval_locate_v.py --merged MERGED_DIR --checkpoint CKPT_DIR --out DIR (other eval_locate args passed through)."""
import json, os, sys
sys.path.insert(0, '/path/to/gridprobe-workdir/ft-v11')
import eval_locate as E
args = sys.argv[1:]
def pop(flag):
    i = args.index(flag); v = args[i + 1]; del args[i:i + 2]; return v
merged, ckpt = pop('--merged'), pop('--checkpoint'); out = args[args.index('--out') + 1]
os.makedirs(out, exist_ok=True)
cfg = json.load(open(E.CFG['thinking'])); src_cfg = E.CFG['thinking']; cfg['model_path'] = merged
p = os.path.join(out, 'eval_model_config.json'); json.dump(cfg, open(p, 'w'), indent=1)
json.dump(dict(checkpoint=ckpt, merged=merged, base_config=src_cfg, note='eval_locate.py vllm engine on CPU-merged checkpoint; only model_path differs from the formal config'),
          open(os.path.join(out, 'EVAL_SOURCE.json'), 'w'), indent=1)
E.CFG['thinking'] = p
sys.argv = [E.__file__, '--model', 'thinking', '--engine', 'vllm'] + args
E.main()
