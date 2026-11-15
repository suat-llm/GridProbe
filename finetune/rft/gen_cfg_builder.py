from pathlib import Path
R = Path('/path/to/gridprobe-workdir'); s = (R / 'ft-v11/make_configs_v12.py').read_text()
reps = [
    ("OUTROOT = {'formal-config-v12-ft': R / 'code-v11/runs/v12-ft', 'formal-config-v12-gate': R / 'code-v11/runs/v12-gate'}[root_name]",
     "OUTROOT = {'formal-config-v16-rft': R / 'code-v11/runs/v16-rft', 'formal-config-v16-rft-gate': R / 'code-v11/runs/v16-rft-gate'}[root_name]"),
    ("plan='微调实验方案 v2.1 (2026-10-31)'", "plan='v0.14 RFT (rejection-sampling SFT, coordinator-approved 2026-11-02)'"),
    ("purpose=f'v0.12 FT eval (plan v2.1, 2026-10-31) [{root_name}]: merged fine-tuned Qwen3-VL-8B models on the formal tasks; prompts, items, '",
     "purpose=f'v0.14 RFT eval (2026-11-02) [{root_name}]: merged RFT Qwen3-VL-8B-Thinking models on the formal tasks; prompts, items, '"),
    ("authorized_at='2026-10-31'", "authorized_at='2026-11-02'"),
    ("v12_note=('v0.12 FT eval (plan v2.1): decoding", "v16_note=('v0.14 RFT eval: decoding"),
]
for a, b in reps:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
s = ('"""GENERATED COPY of ft-v11/make_configs_v12.py for v0.14 RFT (by rft/gen_cfg_builder.py): roots formal-config-v16-rft -> code-v11/runs/v16-rft,\n'
     'formal-config-v16-rft-gate -> code-v11/runs/v16-rft-gate; everything else (formal builder args, E4 32768) unchanged."""\n') + s
(R / 'ft-v11/rft/make_configs_v16_rft.py').write_text(s); print('ok')
