"""RFT v0.14: swift-encoded length of every train record (the exact qwen3_vl template + tokenizer train_rft.sh uses), CPU only.
Writes SFT/enc_len.json {lengths: [...], max, n_over_maxlen, maxlen} and, per candidate max length L, SFT/probe_<L>.jsonl = the 8 longest
records whose encoded length <= L - 16 (so swift's truncation_strategy=delete never empties the probe).
Usage: enc_len_rft.py SFT_DIR MAXLEN [L ...]"""
import json, os, sys
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
from swift import get_processor, get_template
MP = '/path/to/sokostate-bench/models/Qwen--Qwen3-VL-8B-Thinking/92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b'
D, ML = sys.argv[1], int(sys.argv[2]); cands = [int(x) for x in sys.argv[3:]] or [ML]
proc = get_processor(MP, use_hf=True, download_model=False, model_type='qwen3_vl')
tpl = get_template(proc, template_type='qwen3_vl', max_length=10 ** 6, truncation_strategy='raise', loss_scale='default'); tpl.set_mode('train')
recs = [json.loads(l) for l in open(f'{D}/train_swift.jsonl')]
lens = [len(tpl.encode(r)['input_ids']) for r in recs]
out = dict(maxlen=ML, n=len(lens), max=max(lens), n_over_maxlen=sum(l > ML for l in lens), probes={})
for L in cands:
    idx = sorted([i for i, l in enumerate(lens) if l <= L - 16], key=lambda i: -lens[i])[:8]
    with open(f'{D}/probe_{L}.jsonl', 'w') as f:
        for i in idx: f.write(json.dumps(recs[i], ensure_ascii=False) + '\n')
    out['probes'][L] = [lens[i] for i in idx]
json.dump(dict(out, lengths=lens), open(f'{D}/enc_len.json', 'w'))
print(json.dumps(out))
