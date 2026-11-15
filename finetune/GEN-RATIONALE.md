# ft-v11/data-rationale — plan v2.1 rationale data (exp 1 and exp 1-backup)

Generator: `gen/make_sft_data_v12.py` = copy of `gen/make_sft_data_v11.py` + `--think rationale` (diff `gen/make_sft_data_v12.diff`; v11 unchanged).
Command (4090-95, 2026-10-31 18:2x UTC, log `ft-v11/logs/gen-rationale.log`):
`python -I -B make_sft_data_v12.py --out $R/ft-v11/data-rationale --n_train 20000 --n_val 1000 --seed 2027 --exclude_hashes benchmark_layout_hashes.txt --think rationale`

## What changed
- New files `{train,val}_{image,text}_rationale[_swift].jsonl`: assistant answer = `<think>\n{rationale}\n</think>\n\n{answer}`. Training uses `train_image_rationale_swift.jsonl` / `val_image_rationale_swift.jsonl`.
- Rationale = programmatic English cell-counting text built only from that item's ground truth: board size, ruler on/off, row/column counts (from the top / left, plus how many rows/columns remain), and the cell content. It never mentions actions, rules or solving. Never an empty think (checked: every record has > 20 chars of think).
  - locate (60%): size, ruler sentence, row/column count of the magenta dot, the cell content, the answer (5 sentences).
  - lookup (20%): size, ruler sentence, counting to [r, c], the cell content and answer (4 sentences).
  - transcribe (20%): size, "row by row" sentence, then one line per row (`Row i: ...`), closing count check.
- Everything else is identical to v11 (prompts = benchmark E12 template, renderer 768x768, size quotas, `*`/`+`, seed 2027, benchmark-hash exclusion): the rationale draws no random numbers.

## Checks
- `data-rationale/DATA_CHECK_V12.json` (`make_valloc_v12.py`): all plain records byte-identical to `ft-v11/data` (image path prefix aside), all 21,000 images md5-identical, items_meta identical; every rationale record == plain record except the think prefix -> **ok**.
- `data-rationale/TEMPLATE_CHECK_V12.json` (`check_tmpl_v12.py`, swift qwen3_vl template, CPU): the loss covers `<think>\nThe board has ...</think>\n\n{answer}` (think kept, not stripped); image = 576 visual tokens; longest train record ~1,080 tokens (< max_length 2048, so `truncation_strategy delete` drops nothing) -> **ok**.
- Distribution (`stats.json`): same as v11 — locate 12,648 / lookup 4,201 / transcribe 4,151; sizes 6-12 ~3,000 each; 20.3% boards with `*`/`+`; train/val wall-layout overlap 0.
- `data-rationale/valloc.jsonl`: ALL 588 validation locate items (eval200 format), used to pick checkpoints (image modality); the 120 eval200 locate items are a subset (accuracy on them is reported too).

## Samples (train, image modality; assistant target)
locate, 11x11, no ruler:
```
<think>
The board has 11 rows and 11 columns, counting the outer wall. There are no printed row or column numbers, so I count the cells myself, starting from the top-left wall cell [1, 1]. Counting rows from the top, the magenta dot is in row 4, with seven more rows below it; counting columns from the left, it is in column 4, with seven more columns to its right. The cell under the dot is a box. So the object is box and the position is [4, 4].
</think>

{"object": "box", "position": [4, 4]}
```
locate, 9x9, ruler:
```
<think>
The board has 9 rows and 9 columns, counting the outer wall. Row numbers are printed to the left of the board and column numbers above it, so I can check my counts against them. Counting rows from the top, the magenta dot is in row 7, with two more rows below it; counting columns from the left, it is in column 3, with six more columns to its right. The cell under the dot is an empty floor cell. So the object is floor and the position is [7, 3].
</think>

{"object": "floor", "position": [7, 3]}
```
lookup, 7x7, ruler:
```
<think>
The board has 7 rows and 7 columns, counting the outer wall. Row numbers are printed to the left of the board and column numbers above it, so I can check my counts against them. The question asks about [5, 3]. Counting 5 rows down from the top gives row 5, with two more rows below it, and counting 3 columns in from the left gives column 3, with four more columns to its right. That cell is an empty floor cell, so the answer is floor.
</think>

{"object": "floor"}
```
transcribe, 6x6:
```
<think>
The board has 6 rows and 6 columns, counting the outer wall. I go row by row from the top and read every cell from left to right.
Row 1: ######
Row 2: #*_#.#
Row 3: #@___#
Row 4: #_#$_#
Row 5: #___##
Row 6: ######
That is 6 rows of 6 cells each.
</think>

{"board": ["######", "#*_#.#", "#@___#", "#_#$_#", "#___##", "######"]}
```
