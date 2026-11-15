# Fine-tuning study

All runs fine-tune **Qwen3-VL-8B** (Thinking or Instruct) with [ms-swift](https://github.com/modelscope/ms-swift): LoRA r16 / α32, learning rate 1e-4 with cosine decay, effective batch 32, bf16, ZeRO-2.

| Variant | Script | Trained parts | Data | `loss_scale` |
|---|---|---|---|---|
| Thinking-R2 | `train_r2.sh` | ViT LoRA + merger (LM frozen) | perception items (`gen/`), empty think | `ignore_empty_think` |
| Thinking-R1 | `train_v12.sh R1` | ViT LoRA + merger (LM frozen) | same items, think = programmatic counting rationale (`gen/make_sft_data_v12.py --think rationale`) | `default` |
| Thinking-V | `train_v.sh` | ViT LoRA + merger (LM frozen) | same items, empty think | `default` |
| Thinking-A / B, Instruct-A / B | `train.sh` | LM LoRA + merger | perception items (A: image, B: text twin) | `default` |
| E0-SFT | `e0sft/train_e0sft.sh` | LM LoRA (vision frozen) | full E0 solutions (`e0sft/gen/`) | `ignore_empty_think` |
| Instruct-A-RL | `rl/train_rl.sh` | LM LoRA | E3 rule items, verifiable reward (`rl/e3_reward_plugin.py`) | — |
| Instruct-E2rule | `exp2/train_exp2.sh` | LM LoRA | rule-text items (`exp2/gen/`) | — |
| RFT | `rft/train_rft.sh` | LM LoRA | rejection-sampled correct traces | — |

- **Data generation.** All boards come from the benchmark generator. Any board whose wall layout appears in the benchmark is excluded (`--exclude_hashes`).
- **Checkpoint selection.** Rules are fixed before training (`best_ckpt.py`, `r2_select.py`, `e0sft/e0sft_gate.py`). Each checkpoint is scored on a held-out validation split, and gates check that thinking is preserved and that text-input accuracy is not lost.
- **Merging.** `merge_export.sh` and `finalize_merge.py` merge the LoRA weights. `check_v_merge.py` verifies that vision-only variants leave every language-model tensor bit-identical to the base.
- **Analysis.** `think_stats.py` measures thinking length. `../analysis/e0plus_ft/` holds the paired bootstrap comparisons.

Paths such as `/path/to/gridprobe-workdir` and `/path/to/sokostate-bench` are placeholders for your own data and model directories.

Checkpoints and adapters: to be released.
