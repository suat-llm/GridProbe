#!/usr/bin/env python3
"""Write one verified local-model configuration into an explicit config root.

Offline with respect to models: reads checkpoint metadata files and (optionally)
hashes weight files; never imports torch/transformers or loads weights.
--verify-weights compares every weight file's sha256 with the HF (mirror) LFS
digest of --revision, which pins the revision of a pre-existing local copy.
"""
import argparse, hashlib, json, os, subprocess, sys, urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

METADATA = ('config.json', 'generation_config.json', 'tokenizer_config.json', 'preprocessor_config.json',
            'processor_config.json', 'chat_template.json', 'chat_template.jinja', 'special_tokens_map.json')
SAMPLING = ('do_sample', 'temperature', 'top_p', 'top_k', 'repetition_penalty')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


def lfs_digests(repo, revision, endpoint):
    request = urllib.request.Request(f'{endpoint}/api/models/{repo}/revision/{revision}?blobs=true', headers={'User-Agent': 'curl/7.81.0'})
    info = json.load(urllib.request.urlopen(request, timeout=60))
    if info.get('sha') != revision:
        raise ValueError('REVISION_NOT_RESOLVED')
    return {s['rfilename']: s['lfs']['sha256'] for s in info['siblings'] if s.get('lfs')}


def environment(python):
    code = ('import importlib.metadata as m, json, sys; out={"python": sys.version.split()[0]}\n'
            'for n in ("torch","transformers","accelerate","numpy","Pillow","tokenizers","safetensors","vllm"):\n'
            '    try: out[n]=m.version(n)\n    except Exception: out[n]=None\nprint(json.dumps(out))')
    return json.loads(subprocess.check_output([python, '-c', code], text=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config-root', required=True)
    p.add_argument('--model-id', required=True, help='Run identity / registry key, e.g. Qwen/Qwen3-8B:thinking')
    p.add_argument('--hf-repo')
    p.add_argument('--revision', required=True)
    p.add_argument('--path')
    p.add_argument('--backend', required=True, choices=['transformers_text', 'transformers_qwen_vl', 'transformers_vlm', 'vllm', 'openai_compatible'])
    p.add_argument('--role', required=True, choices=['vlm', 'pure_text'])
    p.add_argument('--decode-kind', choices=['instruct', 'thinking'], help='local backends; API models always use provider_default')
    p.add_argument('--family-id'); p.add_argument('--pairing-id')
    p.add_argument('--gpus', type=int, default=1, help='Number of visible GPUs the model is sharded over')
    p.add_argument('--max-memory', default='21GiB')
    p.add_argument('--chat-template-kwargs', default='{}')
    p.add_argument('--attn-implementation', default='sdpa',
                   help='HF backends: a name, or a JSON dict keyed by sub-config (e.g. an unused audio tower without SDPA)')
    p.add_argument('--thinking-close', default='</think>')
    p.add_argument('--tensor-parallel', type=int, default=1, help='vllm: tensor_parallel_size')
    p.add_argument('--max-model-len', type=int, help='vllm: prompt + longest output budget')
    p.add_argument('--gpu-memory-utilization', type=float, default=0.90, help='vllm')
    p.add_argument('--batch-size', type=int, default=256, help='vllm: questions dispatched together per chunk')
    p.add_argument('--stop-on-tokenizer-eos', action='store_true',
                   help='Also stop on the tokenizer eos (chat end-of-turn) when the checkpoint ships no generation_config.json')
    p.add_argument('--env-python')
    p.add_argument('--api-endpoint', help='openai_compatible: full https chat-completions URL')
    p.add_argument('--api-key-env', help='openai_compatible: name of the environment variable holding the key (never the key)')
    p.add_argument('--api-budget-field', choices=['max_tokens', 'max_completion_tokens'])
    p.add_argument('--api-budget-kind', choices=['instruct', 'thinking'], help='openai_compatible: which item budget caps output')
    p.add_argument('--provider', help='openai_compatible: who serves the endpoint (e.g. a relay)')
    p.add_argument('--concurrency', type=int, default=8, help='openai_compatible: requests in flight at once')
    p.add_argument('--timeout-seconds', type=float, default=1800)
    p.add_argument('--verify-weights', action='store_true')
    p.add_argument('--endpoint', default=os.environ.get('HF_ENDPOINT', 'https://hf-mirror.com'))
    a = p.parse_args()
    if a.backend == 'openai_compatible':
        return write_config(a, api_config(a))
    missing = [n for n in ('hf_repo', 'path', 'env_python', 'decode_kind') if not getattr(a, n)]
    if missing:
        p.error('required for local backends: ' + ', '.join('--' + n.replace('_', '-') for n in missing))
    path = Path(a.path)
    hashes = {n: sha256(path / n) for n in METADATA if (path / n).is_file()}
    generation_file = json.loads((path / 'generation_config.json').read_text()) if (path / 'generation_config.json').is_file() else {}
    checkpoint_generation = {k: v for k, v in generation_file.items() if k != 'transformers_version'}
    config = dict(model_id=a.model_id, hf_repo=a.hf_repo, revision=a.revision, model_path=str(path), backend=a.backend,
                  model_role=a.role, decode_kind=a.decode_kind, local_files_only=True, trust_remote_code=False,
                  dtype='bfloat16', attn_implementation=json.loads(a.attn_implementation) if a.attn_implementation.startswith('{') else a.attn_implementation, device_map='balanced', quantization=None,
                  max_memory={str(i): a.max_memory for i in range(a.gpus)}, visible_gpu_count=a.gpus,
                  chat_template_kwargs=json.loads(a.chat_template_kwargs), checkpoint_metadata_hashes=hashes,
                  checkpoint_generation_config=checkpoint_generation, environment=environment(a.env_python),
                  env_python=a.env_python)
    if a.backend == 'vllm':
        if not a.max_model_len:
            raise ValueError('VLLM_MAX_MODEL_LEN_REQUIRED')
        config.update(tensor_parallel_size=a.tensor_parallel, max_model_len=a.max_model_len,
                      gpu_memory_utilization=a.gpu_memory_utilization, batch_size=a.batch_size, visible_gpu_count=a.tensor_parallel)
        for k in ('device_map', 'max_memory', 'attn_implementation'):
            config.pop(k)
    if a.stop_on_tokenizer_eos:
        if generation_file:
            raise ValueError('CHECKPOINT_HAS_GENERATION_CONFIG: keep its eos set')
        config['stop_on_tokenizer_eos'] = True
    if a.decode_kind == 'thinking':
        missing = [k for k in SAMPLING[:4] if k not in generation_file]
        if missing:
            raise ValueError('CHECKPOINT_SAMPLING_UNSPECIFIED:' + ','.join(missing))
        config['generation'] = dict({k: generation_file[k] for k in SAMPLING if k in generation_file}, num_beams=1, use_cache=True)
        config['generation_source'] = 'checkpoint generation_config.json (official recommended sampling)'
        config['thinking_close'] = a.thinking_close
    if a.verify_weights:
        expected = lfs_digests(a.hf_repo, a.revision, a.endpoint)
        weights = sorted(n for n in expected if n.endswith(('.safetensors', '.bin')))
        with ProcessPoolExecutor(max_workers=min(8, len(weights) or 1)) as pool:
            actual = dict(zip(weights, pool.map(sha256, [str(path / n) for n in weights])))
        bad = [n for n in weights if actual[n] != expected[n]]
        if bad or not weights:
            raise ValueError('WEIGHTS_DO_NOT_MATCH_REVISION:' + ','.join(bad[:5]))
        config['weights_verification'] = dict(status='MATCH', files=len(weights), source=f'{a.endpoint} LFS sha256 at {a.revision}')
    return write_config(a, config, hashes=hashes)


def api_config(a):
    missing = [n for n in ('api_endpoint', 'api_key_env', 'api_budget_field', 'api_budget_kind', 'provider') if not getattr(a, n)]
    if missing:
        raise SystemExit('required for openai_compatible: ' + ', '.join('--' + n.replace('_', '-') for n in missing))
    if not a.api_endpoint.startswith('https://') or a.api_key_env.startswith('sk-'):
        raise SystemExit('API_ENDPOINT_MUST_BE_HTTPS_AND_KEY_ENV_A_NAME')
    return dict(model_id=a.model_id, revision=a.revision, backend='openai_compatible', model_role=a.role, decode_kind='provider_default',
                provider=a.provider, endpoint=a.api_endpoint, api_key_env=a.api_key_env, api_budget_field=a.api_budget_field,
                api_budget_kind=a.api_budget_kind, api_generation={}, concurrency=a.concurrency, batch_size=a.batch_size,
                timeout_seconds=a.timeout_seconds, transport_max_attempts=6, quantization=None,
                generation_source='provider default decoding (guide 2.4 closed-source reference: 解码 默认); no sampling fields are sent')


def write_config(a, config, hashes=()):
    root = Path(a.config_root); (root / 'models').mkdir(parents=True, exist_ok=True)
    slug = a.model_id.replace('/', '--').replace(':', '@')
    config_file = f'models/{slug}.json'
    canonical = json.dumps(config, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    config['fingerprint'] = hashlib.sha256(canonical.encode()).hexdigest()
    (root / config_file).write_text(json.dumps(config, ensure_ascii=False, indent=1))
    registry_path = root / 'models.json'
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else dict(models={})
    registry['models'][a.model_id] = dict(confirmed=True, role=a.role, backend=a.backend, config=config_file,
                                          family_id=a.family_id, pairing_id=a.pairing_id)
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=1))
    print(json.dumps(dict(model_id=a.model_id, config=config_file, metadata_files=len(hashes),
                          weights=config.get('weights_verification'), environment=config.get('environment')), ensure_ascii=False))


if __name__ == '__main__':
    sys.exit(main())
