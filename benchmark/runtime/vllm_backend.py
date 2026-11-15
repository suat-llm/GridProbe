"""vLLM offline-engine backend with batched dispatch. Importing this module never imports vllm or torch.

Inputs match the HF path: the same public messages, the checkpoint's own chat template (applied by
vLLM's chat path, as HF apply_chat_template does), and the original PNG bytes (lossless data URL).
Visual-token counts and processed image sizes come from the HF processor, so they mean exactly what
they mean in HF records; vLLM's own prompt length is recorded next to the HF one as a cross-check.
Each request is one independent question without history; requests are only batched for throughput.
"""
import base64, time
from pathlib import Path
from .common import ROOT, relative_file, sha


def sampling_args(config, q, seed):
    """SamplingParams fields: greedy for instruct, checkpoint sampling for thinking; budget from the question."""
    kind = config['decode_kind']
    budget = q['max_new_tokens']['thinking' if kind == 'thinking' else 'instruct']
    budget = int((config.get('max_tokens_by_task') or {}).get(q['task'], budget))  # v0.11 budget reruns (config override per task)
    args = dict(max_tokens=budget, seed=seed, skip_special_tokens=False, spaces_between_special_tokens=False)
    if kind == 'instruct':
        args.update(temperature=0.0)
    elif kind == 'thinking':
        g = config.get('generation') or {}
        if not all(k in g for k in ('temperature', 'top_p', 'top_k')):
            raise ValueError('THINKING_GENERATION_REQUIRED')
        args.update(temperature=g['temperature'], top_p=g['top_p'], top_k=g['top_k'] or -1,
                    repetition_penalty=g.get('repetition_penalty', 1.0))
    else:
        raise ValueError('DECODE_KIND_REQUIRED')
    # Tokens the checkpoint's own generation_config suppresses (e.g. Gemma media placeholders) stay suppressed.
    suppress = (config.get('checkpoint_generation_config') or {}).get('suppress_tokens')
    if suppress:
        args['logit_bias'] = {int(t): -100.0 for t in suppress}
    return args


def split_output(ids, finish_reason, eos_ids, decode, *, thinking=False, closing_ids=None):
    """Final/thinking split on token ids, with vLLM's finish reason deciding truncation."""
    body = ids[:-1] if ids and ids[-1] in eos_ids else list(ids)
    truncated = finish_reason == 'length'
    final, reasoning, boundary = decode(body), '', False
    if thinking:
        closing = list(closing_ids or [])
        at = next((j for j in range(len(body) - len(closing) + 1) if body[j:j + len(closing)] == closing), None) if closing else None
        reasoning = decode(body[:at] if at is not None else body)
        final = decode(body[at + len(closing):]) if at is not None else ''
        boundary = at is not None
    return dict(final=final, thinking=reasoning, truncated=truncated, has_native_final_boundary=boundary,
                finish_reason='length' if truncated else 'eos' if finish_reason == 'stop' else str(finish_reason))


def data_url(path):
    return 'data:image/png;base64,' + base64.b64encode(Path(path).read_bytes()).decode('ascii')


class VLLMBackend:
    def __init__(self, config, scope_path, metadata_root):
        self.config = config; self.scope_path = scope_path; self.metadata_root = Path(metadata_root); self.llm = None

    def load(self):
        from .model_backends import generic_guard
        generic_guard(self.config, self.scope_path)
        if self.llm is not None:
            return
        cfg = self.config
        if not cfg.get('checkpoint_metadata_hashes'):
            raise ValueError('VERIFIED_CHECKPOINT_METADATA_REQUIRED')
        for name, digest in cfg['checkpoint_metadata_hashes'].items():
            if sha(relative_file(Path(cfg['model_path']), name)) != digest:
                raise ValueError('MODEL_METADATA_CHANGED:' + name)
        import transformers, vllm
        local = dict(local_files_only=True, trust_remote_code=False)
        self.text_only = cfg['model_role'] == 'pure_text'
        self.processor = (transformers.AutoTokenizer if self.text_only else transformers.AutoProcessor).from_pretrained(cfg['model_path'], **local)
        self.hf_config = transformers.AutoConfig.from_pretrained(cfg['model_path'], **local)
        if getattr(self.hf_config, 'quantization_config', None):
            raise ValueError('QUANTIZATION_NOT_AUTHORIZED')
        engine = dict(model=cfg['model_path'], tokenizer=cfg['model_path'], dtype='bfloat16', trust_remote_code=False, seed=0,
                      tensor_parallel_size=int(cfg.get('tensor_parallel_size', 1)), max_model_len=int(cfg['max_model_len']),
                      gpu_memory_utilization=float(cfg.get('gpu_memory_utilization', 0.9)), generation_config='auto')
        if not self.text_only:
            engine['limit_mm_per_prompt'] = {'image': 1}
        if 'enable_prefix_caching' in cfg:
            engine['enable_prefix_caching'] = bool(cfg['enable_prefix_caching'])
        self.engine_args = engine
        self.llm = vllm.LLM(**engine)
        self.tokenizer = self.llm.get_tokenizer()
        self.vllm_version = vllm.__version__

    def generate(self, q, stage, repeat=0):
        return self.generate_many([q], stage, [repeat])[0]

    def generate_many(self, questions, stage, repeats):
        from .model_backends import generic_guard, validate_backend_question, generic_image_metadata
        from .public_input import messages, validate
        from .qwen_adapter import original_png, sample_seed
        from vllm import SamplingParams
        cfg = self.config; self.load()
        if len({q['task'] for q in questions}) != 1:
            raise ValueError('BATCH_TASK_MIXED')
        generic_guard(cfg, self.scope_path, questions[0]['task'])
        kwargs = dict(cfg.get('chat_template_kwargs', {}))
        if self.text_only:
            kwargs.setdefault('enable_thinking', cfg['decode_kind'] == 'thinking')
        conversations, params, prepared = [], [], []
        for q, repeat in zip(questions, repeats):
            validate(q); validate_backend_question(cfg, q)
            paths = [relative_file(ROOT / 'data/public', p) for p in q['images']]
            images = [original_png(p) for p in paths]
            if self.text_only:
                hf_messages = [dict(role='user', content=q['prompt'])]; conversation = hf_messages
            else:
                hf_messages = messages(q, images)
                conversation = [dict(role='user', content=[dict(type='image_url', image_url=dict(url=data_url(p))) for p in paths]
                                     + [dict(type='text', text=q['prompt'])])]
            text = self.processor.apply_chat_template(hf_messages, tokenize=False, add_generation_prompt=True, **kwargs)
            if self.text_only:
                hf_length = len(self.processor(text, add_special_tokens=False)['input_ids'])
                meta = dict(visual_tokens=0, processed_image_sizes=[], image_grid_thw=[])
            else:
                inputs = self.processor.apply_chat_template(hf_messages, tokenize=True, return_dict=True, return_tensors='pt',
                                                            add_generation_prompt=True, **kwargs)
                hf_length = int(inputs['input_ids'].shape[-1]); meta = generic_image_metadata(inputs, self.processor, self.hf_config)
            seed = sample_seed(stage, q['base_case_id'], repeat, task=q['task'])
            args = sampling_args(cfg, q, seed)
            conversations.append(conversation); params.append(SamplingParams(**args))
            prepared.append(dict(q=q, repeat=repeat, text=text, hf_length=hf_length, meta=meta, seed=seed, args=args,
                                 sizes=[list(i.size) for i in images]))
        start = time.monotonic()
        outputs = self.llm.chat(conversations, sampling_params=params, use_tqdm=False, add_generation_prompt=True,
                                chat_template_kwargs=kwargs or None)
        wall = time.monotonic() - start
        eos = set()
        for value in ((cfg.get('checkpoint_generation_config') or {}).get('eos_token_id'), getattr(self.hf_config, 'eos_token_id', None),
                      getattr(getattr(self.hf_config, 'text_config', None), 'eos_token_id', None), self.tokenizer.eos_token_id):
            eos |= set(value if isinstance(value, list) else [value] if isinstance(value, int) else [])
        decode = lambda s: self.tokenizer.decode(s, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        # v0.11: final_is_whole_output -> the whole output is the answer (independent_final, parsed with strip_thinking).
        thinking = cfg['decode_kind'] == 'thinking' and not cfg.get('final_is_whole_output')
        closing = self.tokenizer.encode(cfg.get('thinking_close', '</think>'), add_special_tokens=False) if thinking else None
        results = []
        for item, out in zip(prepared, outputs):
            o = out.outputs[0]; ids = list(o.token_ids)
            split = split_output(ids, o.finish_reason, eos, decode, thinking=thinking, closing_ids=closing)
            final = split.pop('final')
            results.append(dict(
                model_id=cfg['model_id'], revision=cfg['revision'], model_role=cfg['model_role'], backend='vllm',
                response_status='TRUNCATED' if split['truncated'] else 'COMPLETED', independent_final=not thinking,
                final=final, final_text=final, raw=decode(ids), rendered_prompt=item['text'], output_tokens=len(ids),
                input_tokens=len(out.prompt_token_ids or []), hf_processor_input_tokens=item['hf_length'],
                prompt_length_matches_hf=len(out.prompt_token_ids or []) == item['hf_length'], seed=item['seed'],
                actual_generation=dict(item['args'], engine=self.engine_args, vllm_version=self.vllm_version, eos_token_ids=sorted(eos)),
                elapsed_seconds=None, batch_wall_seconds=wall, batch_size=len(prepared), original_image_sizes=item['sizes'],
                unavailable_reason='Per-item latency is not observable in batched dispatch; batch wall time is recorded.',
                **split, **item['meta']))
        return results
