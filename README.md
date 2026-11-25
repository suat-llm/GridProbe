<div align="center">

# GridProbe

### Do vision-language models *see* the board before they reason about it?

**SokoState-Bench** — a controlled, procedurally generated benchmark that separates *perception*, *rule following*, *state tracking* and *planning* in grid-world games (Sokoban and Maze), with every item available as both a rendered image and an equivalent text grid.

[![Paper](https://img.shields.io/badge/Paper-to%20be%20released-lightgrey)](#citation)
[![Data](https://img.shields.io/badge/Data-to%20be%20released-lightgrey)](#data-model-outputs-and-checkpoints)
[![Checkpoints](https://img.shields.io/badge/Checkpoints-to%20be%20released-lightgrey)](#data-model-outputs-and-checkpoints)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](#installation)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-blue)](LICENSE) [![Data: CC BY 4.0](https://img.shields.io/badge/Data-CC%20BY%204.0-lightgrey)](LICENSE-DATA)

<img src="assets/fig-teaser.svg" width="88%" alt="Teaser figure (to be released)">

</div>

---

## News

- **2026-11** — Code released (benchmark generator, evaluation runner, closed-loop play, maze, fine-tuning and analysis scripts). Paper, data, model outputs and checkpoints are **to be released**.

## Highlights

- **Image ≡ text by construction.** Every board is rendered as an image (5 visual skins, optional grid lines and row/column rulers) and also written as a text grid. The model sees the same board either way, so any gap between the two is a perception gap.
- **One board, many probes.** Tasks go from reading one cell (E1/E2) to applying one rule step (E3), tracking a multi-step trajectory (E4), solving a whole level (E0), and playing closed-loop with feedback after every few moves (E0+).
- **Generated, verified levels.** All levels come from our own generator and solver, with fixed seeds and a proof that each level can be solved. No level is taken from an existing Sokoban dataset; see [Level generation](#level-generation).
- **A second game.** *Maze* (Sokoban without boxes) mirrors every Sokoban task. It checks whether the findings carry over to another game.
- **Fine-tuning study.** We compare vision-only and language-model fine-tuning of Qwen3-VL-8B, and look at how training targets with an empty `<think>` block affect whether the model still reasons.

<p align="center"><img src="assets/skins.png" width="100%" alt="One generated board shown as text and in the five visual skins"></p>
<p align="center"><sub>One board from our generator (8×8, 2 boxes, minimum 7 pushes), shown as the text grid and in the five visual skins.</sub></p>

## Tasks

| ID | Task | What is probed | Inputs |
|---|---|---|---:|
| **E0** | Solve a whole level from the start state | planning | 1,125 |
| **E1** | Name the object in a marked cell | perception: identity | 2,400 (shared with E2) |
| **E2** | Give the row/column of a marked cell | perception: localisation | same inputs as E1 |
| **E3** | Apply one move: step type, start and end position | rule following | 600 |
| **E4** | Track the player through a 5/10/15/20-move action string | state tracking | 960 |
| **E0+** | Closed-loop play: at most *K* ∈ {3, 5, 7} moves per turn, then the new board is shown | planning with feedback | 225 levels × condition |
| **M0 / M12 / M3 / M4** | Maze versions of E0 / E1+E2 / E3 / E4 | transfer to a second game | to be released |

Input conditions: `img_{warehouse,flat}_{line,noline}[_ruler]` (image), `text`, `text_ruler`; held-out skins `blueprint`, `pixel`, `garden`.

<p align="center"><img src="assets/fig-tasks.svg" width="88%" alt="Task overview (to be released)"></p>

## Repository structure

```text
GridProbe/
├── benchmark/            SokoState-Bench core
│   ├── shared/           rules engine, solver, deadlock detection, level generator, prompts, scorer
│   ├── skins/            renderer (skin_maker.py) + 5 tile sets + fonts
│   ├── runtime/          dataset build/verify, model backends (vLLM, OpenAI-compatible API), runner, E0+, analysis
│   ├── scripts/          entry points (run_e0plus.py, plots, reports, server setup)
│   ├── configs/          pipeline / protocol / run-scope configuration
│   ├── docs/             protocol and scoring notes
│   ├── tests/            unit tests (data-dependent tests need the released item set)
│   ├── bench.py          build · verify · mock · analyze · status
│   └── run_model.py      export prompts or run a model on E0 / E12 / E3 / E4
├── maze/                 Maze game: engine, board generation, items, scorer, runtime overrides
├── finetune/             fine-tuning data generation, training (ms-swift), checkpoint gates, merging
│   ├── e0sft/            direct fine-tuning on E0 solutions
│   ├── rl/  rft/  exp2/  RL, rejection-sampling FT and rule-text variants
│   └── gen/              synthetic perception data (locate / lookup / transcribe)
├── e0plus/               launch scripts for E0+ evaluation of fine-tuned models
├── heldout_skin/         held-out-skin generalisation set
├── external/             adapters for external benchmarks (VSP, general VQA)
├── analysis/             paired, board-clustered bootstrap comparisons; per-level and token statistics
├── supplementary/        supplementary experiments: new skins, maze-dataset, VSP blocks, second model, R2-E0, P1 format
└── assets/               figures used in this README
```

## Installation

```bash
git clone <this-repo> GridProbe && cd GridProbe
conda create -n gridprobe python=3.10 -y && conda activate gridprobe
pip install -r benchmark/requirements.txt        # Pillow (generation, rendering, scoring)
# optional, for running open models locally:
pip install vllm                                 # see benchmark/scripts/server/lock-vllm.txt for the exact versions we used
# optional, for fine-tuning:
pip install ms-swift                             # see finetune/install_swift_env.sh
```

## Quick start

All commands run from `benchmark/`.

```bash
cd benchmark

# 1. Generate boards and items from fixed seeds, then check them
python bench.py build --tasks E0,E12,E3,E4
python bench.py verify

# 2. Dry run with synthetic (mock) responses to exercise scoring end to end
python bench.py mock
python bench.py analyze --source mock --task E0

# 3. Export prompts and images (for any external model or API)
python run_model.py --exp E0 --mode export --out exports/E0

# 4. Run a model (vLLM or an OpenAI-compatible endpoint, set in --config-root)
python run_model.py --exp E0 --mode real --model <model-id> \
    --run-id <run-id> --output-root runs/<run-id> --config-root <config-dir>
python bench.py analyze --source real --task E0 --run-directory runs/<run-id>

# 5. Closed-loop play (E0+), K = 3 moves per turn, image or text board
python scripts/run_e0plus.py --model <model-id> --condition img_warehouse_line \
    --actions-per-turn 3 --run-id <run-id> --output-root runs/e0plus --config-root <config-dir>
```

API keys are read from environment variables named in the model config (`api_key_env`). They are never written to disk.

> The official frozen item set, with file hashes, is **to be released**. Until then, `bench.py build` regenerates the boards from the same seeds. Tests that compare against the frozen release are skipped or fail without it.

## Level generation

Every level is produced by `benchmark/shared/soko_engine.py`:

1. **Room.** A random *n×n* room (n ∈ {6, 8, 10, 12}) with an interior wall ratio of 0.1 or 0.2.
2. **Reverse generation.** Goals are placed, and boxes are *pulled* backwards from the solved state by breadth-first search. Only start states whose minimum number of pushes falls in the target range are kept (`generate_by_pushes`).
3. **Forward verification.** A push-optimal BFS solver re-solves every level independently. It confirms the minimum push count and records a reference solution.
4. **Quotas and balance.** Size × box-count cells are filled to equal quotas, with balance constraints on player quadrant, cell types, and so on. Every board records its seed and generation parameters, so the whole set can be reproduced.

Deadlocks are labelled as *corner*, *wall*, *freeze* or *deep*, and only after the solver proves the state unsolvable. E0 reports five outcome classes: success, deadlock, unfinished, no push, and no valid output. E0+ also reports when the turn limit or the step cap is reached.

`benchmark/shared/soko_map.py` can also *read* public level files (Boxoban, XSB) so the renderer works on other levels. No benchmark level comes from them.

## Results

> **All numbers are to be released together with the paper.**

### Main results (accuracy %, image / text)

| Model | E0 | E1 | E2 | E3 | E4 | E0+ (K=3) |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Qwen3-VL-8B-Thinking | TBR | TBR | TBR | TBR | TBR | TBR |
| Qwen3-VL-8B-Instruct | TBR | TBR | TBR | TBR | TBR | TBR |
| Qwen3-VL-32B-Instruct | TBR | TBR | TBR | TBR | TBR | TBR |
| InternVL3.5-8B | TBR | TBR | TBR | TBR | TBR | TBR |
| MiniCPM-V-4.6 | TBR | TBR | TBR | TBR | TBR | TBR |
| GPT (API) | TBR | TBR | TBR | TBR | TBR | TBR |
| Gemini (API) | TBR | TBR | TBR | TBR | TBR | TBR |
| Qwen3-8B (text only) | — / TBR | — / TBR | — / TBR | — / TBR | — / TBR | — / TBR |

<p align="center"><img src="assets/fig-main-results.svg" width="88%" alt="Main results (to be released)"></p>

### Image vs. text: the perception gap

<p align="center"><img src="assets/fig-image-vs-text.svg" width="88%" alt="Image vs text gap (to be released)"></p>

### Closed-loop play (E0+)

| Model | K = 3 | K = 5 | K = 7 |
|---|:-:|:-:|:-:|
| Qwen3-VL-8B-Thinking (image / text) | TBR | TBR | TBR |
| Qwen3-VL-8B-Instruct (image / text) | TBR | TBR | TBR |
| Other models | TBR | TBR | TBR |

<p align="center"><img src="assets/fig-e0plus.svg" width="88%" alt="E0+ results (to be released)"></p>

### Second game: Maze

| Model | M0 | M12 | M3 | M4 |
|---|:-:|:-:|:-:|:-:|
| All models | TBR | TBR | TBR | TBR |

### Fine-tuning study (Qwen3-VL-8B)

| Variant | Trained parts | Training data | `<think>` target | E0+ image | E0+ text |
|---|---|---|---|:-:|:-:|
| Vision-only (R2) | ViT LoRA + merger | perception items | empty, masked from the loss | TBR | TBR |
| Vision-only (R1) | ViT LoRA + merger | perception items | short programmatic counting rationale | TBR | TBR |
| Vision-only (V) | ViT LoRA + merger | perception items | empty, trained | TBR | TBR |
| LM fine-tuning (A / B) | LM LoRA + merger | perception items (image / text) | empty, trained | TBR | TBR |
| E0-SFT | LM LoRA | full E0 solutions | empty, masked from the loss | TBR | TBR |
| Instruct variants (A / B / SFT / RL / rule) | LM LoRA (+ merger) | perception / rule items | — | TBR | TBR |

<p align="center"><img src="assets/fig-finetune.svg" width="88%" alt="Fine-tuning study (to be released)"></p>
<p align="center"><img src="assets/fig-thinking.svg" width="88%" alt="Thinking length (to be released)"></p>

### External and robustness checks

| Benchmark | Base | Best fine-tuned |
|---|:-:|:-:|
| Held-out skins (E1/E2) | TBR | TBR |
| VSP | TBR | TBR |
| General VQA (e.g. MMStar) | TBR | TBR |

All comparisons use paired tests on the same levels. Confidence intervals come from a board-clustered bootstrap with 10,000 resamples (`analysis/`).

## Data, model outputs and checkpoints

| Resource | Status |
|---|---|
| Frozen benchmark items (images, text, gold answers, proofs) | to be released |
| Raw model outputs for every run | to be released |
| Fine-tuning data | to be released (scripts in `finetune/gen`, `finetune/e0sft/gen`) |
| Fine-tuned checkpoints / LoRA adapters | to be released |

## Citation

```bibtex
@inproceedings{gridprobe2027,
  title     = {To be released},
  author    = {Anonymous},
  booktitle = {Under review},
  year      = {2027}
}
```

## License

- **Code**: [MIT](LICENSE).
- **Data and images** (benchmark items and answers, fine-tuning data, tile images, figures): [CC BY 4.0](LICENSE-DATA). Please cite the paper when you use them.
- **Third-party material**: the VSP prompt strings (MIT, UCSB ML&NLP Group) and the bundled DejaVu fonts (`benchmark/skins/字体/`, DejaVu/Bitstream Vera font license) keep their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Acknowledgements

This project builds on [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [vLLM](https://github.com/vllm-project/vllm) and [ms-swift](https://github.com/modelscope/ms-swift).
