"""E5 (v0.7): whole-board transcription from an image, scored cell by cell against the true character map."""
SYMBOLS = {'#': 'wall', '_': 'floor', ' ': 'floor', '-': 'floor', '.': 'goal', '$': 'box', '*': 'box_on_goal', '@': 'player', '+': 'player_on_goal'}
CLASSES = ('wall', 'floor', 'goal', 'box', 'box_on_goal', 'player', 'player_on_goal')


def parse_rows(value):
    """Accept a list of row strings, or one newline-separated string. Returns a list of str rows or None."""
    if isinstance(value, str):
        value = [r for r in value.replace('\r', '').split('\n') if r.strip()]
    if not isinstance(value, list) or not value or not all(isinstance(r, str) for r in value):
        return None
    rows = [r.strip().replace(' ', '') if len(r.strip()) else r for r in value]
    return [r.replace('-', '_') for r in rows]


def _cell(rows, r, c):
    return SYMBOLS.get(rows[r][c], 'other') if 0 <= r < len(rows) and 0 <= c < len(rows[r]) else 'missing'


def score_board(truth_rows, predicted):
    truth = [r.replace(' ', '_') for r in truth_rows]
    pred = parse_rows(predicted)
    n, m = len(truth), len(truth[0])
    per_class = {k: [0, 0] for k in CLASSES}
    if pred is None:
        for r in range(n):
            for c in range(m):
                per_class[_cell(truth, r, c)][1] += 1
        return dict(parsed_board=0, dims_ok=0, board_exact=0, cell_acc=0.0, interior_acc=0.0, wrong_cells=n * m,
                    per_class=per_class, best_shift=None, shift_acc=0.0, pred_board=None)
    dims_ok = int(len(pred) == n and all(len(r) == m for r in pred))
    correct = interior = interior_ok = 0
    for r in range(n):
        for c in range(m):
            t, p = _cell(truth, r, c), _cell(pred, r, c)
            per_class[t][1] += 1
            if t == p:
                correct += 1; per_class[t][0] += 1
            if 0 < r < n - 1 and 0 < c < m - 1:
                interior += 1; interior_ok += t == p
    # Best single row/column shift: does the copy match better if displaced by one cell (off-by-one alignment)?
    best = (0, 0, correct)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            hits = sum(_cell(truth, r, c) == _cell(pred, r + dr, c + dc) for r in range(n) for c in range(m))
            if hits > best[2]:
                best = (dr, dc, hits)
    return dict(parsed_board=1, dims_ok=dims_ok, board_exact=int(dims_ok and correct == n * m), cell_acc=correct / (n * m),
                interior_acc=interior_ok / interior if interior else None, wrong_cells=n * m - correct, per_class=per_class,
                best_shift=[best[0], best[1]], shift_acc=best[2] / (n * m), pred_board=pred)
