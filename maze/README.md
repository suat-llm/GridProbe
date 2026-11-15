# Maze — second game

Maze is Sokoban without boxes: walls, floor, one exit and the player. It is drawn with the same renderer and tiles as Sokoban: the exit uses the goal tile, and the text grid uses `# _ . @`. Prompts are identical to the Sokoban prompts except for the game-specific sentences.

| Task | Mirrors | Boards | Items |
|---|---|---|---|
| M0 | E0 (reach the exit) | 225 = size {6, 8, 10} × shortest-path length {short, mid, long} × 25 | 1,125 |
| M12 | E1 + E2 (identify / locate a marked cell) | 120 (30 per size 6/8/10/12) × 2 marked cells | 2,400 |
| M3 | E3 (one step: walk / wall / exit) | to be released | 600 |
| M4 | E4 (track the player through 5–20 moves) | to be released | 960 |

## Files

| File | Purpose |
|---|---|
| `maze_engine.py` | rules (step types walk / wall / exit), BFS shortest path, M0 replay with a step budget |
| `gen_boards.py` | fixed-seed board generation, writes `data/boards_M{0,12,3,4}.jsonl` |
| `build_items.py` | prompts, images and gold answers in the benchmark runner format |
| `score.py` | scorer; `--selftest` checks that gold answers score 1.0 |
| `checks.py` | release checks: counts, balance, prompt identity with the Sokoban prompts |
| `final_tables.py` | aggregates scored runs into tables |
| `make_config_maze*.py`, `maze_job.sh`, `smoke_check.py` | model configs and GPU job body |
| `benchmark_overrides/` | small patches to `benchmark/runtime` and `benchmark/shared/prompts.py` that register tasks M0/M12/M3/M4. Copy them over a copy of `benchmark/` to run the maze tasks. |

Results: to be released.
