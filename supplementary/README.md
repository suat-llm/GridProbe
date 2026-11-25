# Supplementary experiments

Code for the supplementary experiments (November 2026): new skins, an external maze source, VSP blocks, a second vision-limited model, an end-to-end training control, a text-format control for P1, and the two-cells-ahead ablation. Results are **to be released** with the paper, as for the rest of the repository.

Everything here runs on top of `benchmark/` (runner, scorer, renderer), `maze/` and `finetune/` from this repository. The scripts only add new items, new configs and new training data; the scoring rules and decoding settings are the benchmark's own.

| Folder | Experiment | What it adds |
|---|---|---|
| `exp0_skins/` | Sokoban with two unseen skins (`meadow`, `bluebrick`) | tiles, item builder (only the skin and the legend sentence change), eval script |
| `exp1_maze_dataset/` | Diagnosis and fine-tuning gain on mazes from [maze-dataset](https://github.com/understanding-search/maze-dataset) (9×9, `gen_dfs`) | board generator, M0/M12/M3 item builders (meadow skin, and the main skin for the diagnostic), summary and verdicts |
| `exp2_vsp_blocks/` | Per-stage diagnosis on VSP blocks (P1–P4 + main task, image and text) | item list, prompts (official VSP prompts), vLLM and API runners, scorer (official eval rules, replay for the main task) |
| `exp3_second_model/` | Screening (GLM-4.1V-9B-Thinking, Kimi-VL-A3B-Thinking-2506) and the Read recipe on Kimi-VL | configs, a small runner patch, Kimi training adaptation, merge fix and check, post-training evals, MMStar runner |
| `exp4_r2e0/` | Same budget as Read, but trained on full E0 solutions (R2-E0) | data generator, training and post-training scripts |
| `exp6_p1_format/` | P1/P2 text items with the marked cell written in the board as `[c]` | item builder |
| `ablation_two_cells_ahead/` | P3 with the two cells in front of the player stated in words (`text_local`, `text_hint`) | item builder and scorer |
| `common/` | shared | `run_eval.sh` (one formal run), `gp_score.py` (board-clustered bootstrap, paired differences, per-item CSV), `gp_e0p_score.py` (closed-loop runs, also merges runs split into parts) |

## Setup

From the repository root:

```bash
pip install -r benchmark/requirements.txt vllm   # as in the main README
pip install maze-dataset==1.4.2                    # exp1 only (we used muutils 0.8.12)
pip install ms-swift                               # exp3 / exp4 training (see finetune/install_swift_env.sh)
export GP_WORK=/path/to/work                       # work root: item copies, configs, runs and checkpoints go under $GP_WORK
```

Everything is built from this repository; nothing is downloaded except models and the external benchmarks named below. The scripts expect this layout under `$GP_WORK`:

- `code-v11/` is a copy of `benchmark/` with the formal items built (`python bench.py build` inside it); `code-v11e/` is the E0+ copy (see `e0plus/`).
- `maze-v11/code/` is a copy of `benchmark/` with `maze/benchmark_overrides/` copied over it and the paper-maze items built with `maze/gen_boards.py` and `maze/build_items.py`.
- Each experiment builds its items into its own copy of `benchmark/` under `$GP_WORK/gp1118/<exp>/code` (for example `gp1118/skin/code`), so the formal items are never changed.
- `formal-config*/` are the model and decoding config roots written by the main repository: `formal-config` (`benchmark/configs`), `formal-config-v12-ft` (`finetune/make_configs_v12.py`), `formal-config-maze-v11` and `-maze-v11-ft` (`maze/make_config_maze*.py`), `formal-config-v17-r2-e0plus` (`e0plus/r2/setup_r2e0plus.py`). The `exp*/make_*config*.py` scripts derive the new ones from them.
- `v11-genqa/data/` holds MMStar in the runner format (`external/genqa/convert_data.py`), for `exp3_second_model/run_genqa_kimi.py`.
- Runs go to `$GP_WORK/gp1118/runs/<run-id>/` (`raw/*.json` plus `run-manifest.json`).

Every builder checks itself against the formal items (same boards and answers; only the intended part of the prompt or image changes) and writes an input-freeze manifest with file hashes.

## Running

Run the commands from `supplementary/`. Each step below is: build the items, run the evaluations with `common/run_eval.sh` (or the experiment's own runner), then score.

```bash
# score any runs: accuracy with 95% CI (board-clustered bootstrap, 10,000 resamples, seed 20261015), paired B - A, per-item CSV
python common/gp_score.py $GP_WORK/code-v11 out.json RUN_A RUN_B --pair A:B --items per_item.csv
```

**0 · Skins.**

1. Copy `exp0_skins/tiles/*/` into the tile folders of the item copy (`skins/墙壁` and so on).
2. Add the two legends from `tiles/legends_new_skins.json` to `skins/皮肤说明.json`.
3. Build the items, then run the evaluations:

```bash
python exp0_skins/build_skin.py $GP_WORK/code-v11 $GP_WORK/gp1118/skin/code
bash exp0_skins/run_skin.sh base 0,1; bash exp0_skins/run_skin.sh r2 0,1
```

**1 · maze-dataset.**

```bash
python exp1_maze_dataset/gen_mazeds.py $GP_WORK/gp1118/mazeds/data
python exp1_maze_dataset/build_items_ds.py --code $GP_WORK/gp1118/mazeds/code      # meadow + grid lines
python exp1_maze_dataset/build_items_ds_wh.py --code $GP_WORK/gp1118/mazeds/code-wh # main skin (diagnostic)
python exp1_maze_dataset/make_freeze.py; python exp1_maze_dataset/make_freeze_wh.py
# then run M12 / M3 / M0 with common/run_eval.sh, and summarise:
python exp1_maze_dataset/maze_summary.py
```

The item copies here are `benchmark/` plus `maze/benchmark_overrides/`. Verdict rule: rule-limited if the lower CI bound of P3 text is ≤ 66.7%; visual-limited if the visual cost of P1 or P2 and that of the main task are both significantly above 0; otherwise planning-limited.

**2 · VSP blocks.** Point `VSPB_BLOCKS` to `VSP-main/blocks` from the official VSP repository.

```bash
python exp2_vsp_blocks/vspb_run.py --config MODEL_JSON --tag TH --out runs/TH --modes img,text          # open models (vLLM)
python exp2_vsp_blocks/vspb_api.py --config API_MODEL_JSON --env .env --key-var API_KEY --tag GPT --out runs/GPT
python exp2_vsp_blocks/vspb_score.py runs out
```

API keys are read from the environment file you pass; nothing is written to disk.

**3 · Second model (Kimi-VL-A3B-Thinking-2506).**

1. Write the GLM configs (the Kimi configs start from them), then prepare Kimi:

   ```bash
   python exp3_second_model/make_glm_config.py; python exp3_second_model/setup_glm_e0plus.py
   bash exp3_second_model/kimi_prepare.sh
   ```

   `kimi_prepare.sh` downloads Kimi-VL-A3B-Thinking-2506 at the pinned revision, makes the training copy of the checkpoint (`gp1118/kimi/train-model`) and an untouched base copy (`train-model-orig`), makes the three benchmark copies `gp1118/kimi/{code,code-e0p,mazecode}` with the runner patch applied, writes the maze input freeze for the patched copy (`input-freeze-maze-v11-kimi.json`), and writes the base config roots (`formal-config-gp1118-kimi`, `-kimi-base`, `-kimi-base-maze`). The setup uses the formal Thinking settings (TP2, same token budgets) and Kimi's own decoding (temperature 0.6). `kimi_cfg_variant.py` derives the configs for the trained model later.

   The patch makes two changes to `runtime/vllm_backend.py`: `trust_remote_code` is taken from the config, and the metadata check falls back to calling the processor directly when Kimi's processor has no chat template.
2. Run the pre-training checks with `common/run_eval.sh`, `benchmark/scripts/run_e0plus.py` and `exp3_second_model/run_genqa_kimi.py`.
3. Read training data: the R2 data from `finetune/gen` (20,000 train + 1,000 val), put at `gp1118/kimi/r2data`:

   ```bash
   cp ../finetune/gen/make_sft_data_v11.py $GP_WORK/code-v11/          # it imports from shared/ next to itself
   (cd $GP_WORK/code-v11 && python -B make_sft_data_v11.py --out $GP_WORK/gp1118/kimi/r2data/data --n_train 20000 --n_val 1000 \
       --seed 2027 --think_tag --exclude_hashes "$OLDPWD/common/benchmark_layout_hashes.txt")
   python ../finetune/gen/make_think_dir.py $GP_WORK/gp1118/kimi/r2data/data $GP_WORK/gp1118/kimi/r2data/data-think
   ```
4. Read training: same data and recipe as R2 (LM frozen; vision LoRA r16 on `wqkv`, `wo`, `mlp.fc0`, `mlp.fc1`; projector trained; empty think block masked from the loss; 1 epoch, 625 steps, last checkpoint):

   ```bash
   python exp3_second_model/kimi_train/kimi_train_patch.py; python exp3_second_model/kimi_train/kimi_train_patch2.py
   python exp3_second_model/kimi_train/kimi_read_prep.py; python exp3_second_model/kimi_train/check_tmpl_kimi.py tmpl.json
   bash exp3_second_model/kimi_train/train_kimi_read.sh 0,1,2
   bash exp3_second_model/kimi_train/kimi_post.sh 0,1      # merge, F32 router-bias fix, tensor check, all post-training evals
   ```

   - The two patches make Kimi's MoE layers trainable in train mode: the same routing and expert computation as inference, made differentiable, with no auxiliary loss. The training loss matches eval mode exactly.
   - `kimi_read_prep.py` rewrites the empty think block to Kimi's `◁think▷◁/think▷`.
   - `kimi_fix_fp32.py` restores the frozen LM's `e_score_correction_bias` tensors, which the merge writes as BF16, to their original F32 values.

GLM-4.1V configs: `make_glm_config.py`, `setup_glm_e0plus.py`.

**4 · R2-E0.**

```bash
bash exp4_r2e0/gen/gen_all.sh                       # 20,000 train + 1,000 val image items, targets = solver solutions
QWEN3VL_8B_THINKING_DIR=<checkpoint> bash exp4_r2e0/train_r2e0.sh 0,1,2,3
bash exp4_r2e0/r2e0_post.sh 0,1                       # merge, configs, eval copies of code-v11 and maze-v11/code, three evals
```

Both data generators drop every board whose wall layout appears in the benchmark (E0-E4 and the maze); the list is `common/benchmark_layout_hashes.txt` (walls-only layout hash, one per line).

**6 · P1 text format.**

```bash
python exp6_p1_format/build_p1fmt.py $GP_WORK/code-v11 $GP_WORK/gp1118/p1fmt/code
```

Then run E12 with the condition `text_inline`.

**Two-cells-ahead ablation.**

```bash
python ablation_two_cells_ahead/make_items.py <formal E3 run>/raw benchmark/shared items.jsonl
```

Then score with `score_p3_local.py`.

## Closed-loop runs split into parts

The closed-loop runner (`run_e0plus.py --levels ...`) resumes every level from `episodes/<level>.json`. A long run can therefore be split by level, or stopped and continued in new run directories. `common/gp_e0p_score.py` merges the parts; a finished level wins over a stale `ACTIVE` copy:

```bash
python common/gp_e0p_score.py $GP_WORK/code-v11 out.json --set base=RUN1,RUN2 --set read=RUN3,RUN4 --pair base:read --items per_level.csv
```
