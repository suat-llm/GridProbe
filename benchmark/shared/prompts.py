"""
prompts.py —— 所有实验给模型的 prompt（英文原文）                    SokoState-Bench v0.6 共享代码
================================================================================================
【输入】出题脚本传进来的题目信息：输入形式（image / text）、皮肤图例句、地图尺寸、文字地图、动作等。
【输出】一段完整的 prompt 字符串（图片题另外把图片放在 prompt 前面传给模型）。
手册里展示的模板和例子都由这里生成，改 prompt 只改这一个文件，然后运行 同步共享代码.py。
================================================================================================
"""
from __future__ import annotations

DOT_COLOR = '#FF00CC'          # 红点（标注点）颜色：品红。目标点是红圈，所以不用大红。
DOT_COLOR_NAME = 'magenta'     # 写进 prompt 的颜色名，必须和 DOT_COLOR 一致

RULES = ("This is a Sokoban puzzle. The player moves one cell per action: U = up, D = down, L = left, R = right. "
         "The player cannot walk into a wall. When the player walks into a box, the box is pushed one cell in the same "
         "direction, but only if the cell beyond the box is floor or a goal; a box cannot be pushed into a wall or into "
         "another box. If a move is blocked, nothing changes. Boxes cannot be pulled, and the player cannot push two boxes "
         "at once. The puzzle is solved when every box is on a goal.")
JSON = "Return ONLY a JSON object, with no explanation, in this format:"
WORD = {'U': 'up', 'D': 'down', 'L': 'left', 'R': 'right'}


def legend_img(skin_legend):
    return f"The image shows a Sokoban board. {skin_legend} Ignore the gray background outside the board."


DOT_IMG = f"A large {DOT_COLOR_NAME} dot with a white border is drawn in the centre of one cell."
RULER_IMG = "Row numbers are printed to the left of the board and column numbers above it."
LEGEND_TXT = ("The Sokoban board is given as text, one line per row: # wall, _ floor, . goal, $ box, * box on a goal, "
              "@ player, + player on a goal.")
DOT_TXT = "The mark layer below has the same shape as the board: X marks one cell, and - means no mark."
RULER_TXT = ("Row numbers are written to the left of each line and column numbers above the board; "
             "they are not part of the board.")


def coord_img(n, m):
    return ("Positions are written as [row, column]. Row 1 is the top row of the board and column 1 is the leftmost "
            "column. The outer wall is included, so the top-left wall cell is [1, 1]. Rows increase downward and columns "
            f"increase to the right. The board has {n} rows and {m} columns.")


def coord_txt(n, m):
    return ("Positions are written as [row, column]. Row 1 is the first line of the board and column 1 is the first "
            "character of each line. The outer wall is included, so the top-left # is [1, 1]. Rows increase downward "
            f"and columns increase to the right. The board has {n} rows and {m} columns.")


def board_txt(board, marks=None):
    s = f"Board:\n```\n{board}\n```"
    if marks is not None: s += f"\nMark layer:\n```\n{marks}\n```"
    return s


def _join(*parts):
    return '\n'.join(p for p in parts if p)


# ---------------------------------------------------------------- E0 整关求解
E0_ASK = ("Solve this puzzle. Give the complete sequence of actions for the player, from the position shown until "
          "every box is on a goal, using only the letters U, D, L and R.")
E0_FMT = '{"actions": "<a string of U, D, L, R>"}'


def prompt_e0(modality, *, legend=None, text=None):
    if modality == 'image':
        return _join(RULES, legend_img(legend), E0_ASK, f"{JSON} {E0_FMT}")
    return _join(RULES, LEGEND_TXT, board_txt(text), E0_ASK, f"{JSON} {E0_FMT}")


# ---------------------------------------------------------------- E1 + E2 标注点：是什么、在哪
E12_FMT = '{"object": "<wall|floor|goal|box|player>", "position": [row, column]}'


def prompt_e12(modality, *, n, m, ruler=False, legend=None, text=None, marks=None):
    if modality == 'image':
        ask = (f"Answer two questions about the cell with the {DOT_COLOR_NAME} dot.\n"
               "\"object\": what the cell contains, ignoring the dot itself. Choose one of: wall, floor, goal, box, player.\n"
               "\"position\": the position of that cell.")
        return _join(legend_img(legend), DOT_IMG, RULER_IMG if ruler else '', coord_img(n, m), ask, f"{JSON} {E12_FMT}")
    ask = ("Answer two questions about the cell marked X in the mark layer.\n"
           "\"object\": what the cell contains. Choose one of: wall, floor, goal, box, player.\n"
           "\"position\": the position of that cell.")
    return _join(LEGEND_TXT, DOT_TXT, RULER_TXT if ruler else '', coord_txt(n, m), board_txt(text, marks), ask, f"{JSON} {E12_FMT}")


# ---------------------------------------------------------------- E3 单步规则
E3_TYPES = ('"type": what this action does. Choose one:\n'
            '  "walk": the player moves into an empty floor or goal cell;\n'
            '  "wall": the player walks into a wall and does not move;\n'
            '  "push": the player pushes a box one cell and moves into the box\'s old cell;\n'
            '  "box_wall": the player walks into a box, but the cell beyond the box is a wall, so nothing moves;\n'
            '  "box_box": the player walks into a box, but the cell beyond the box holds another box, so nothing moves.')
E3_FMT = '{"start": [row, column], "type": "<walk|wall|push|box_wall|box_box>", "end": [row, column]}'


def prompt_e3(modality, *, action, n, m, legend=None, text=None):
    ask = _join(f"The player is about to press {action} (move {WORD[action]}). Answer three questions.",
                "\"start\": the player's position now.", E3_TYPES, "\"end\": the player's position after the action.")
    if modality == 'image':
        return _join(RULES, legend_img(legend), coord_img(n, m), ask, f"{JSON} {E3_FMT}")
    return _join(RULES, LEGEND_TXT, coord_txt(n, m), board_txt(text), ask, f"{JSON} {E3_FMT}")


# ---------------------------------------------------------------- E4 长程跟踪
E4_FMT = '{"trajectory": [[row, column], ...]}'


def prompt_e4(modality, *, actions, n, m, legend=None, text_ruler=None):
    h = len(actions)
    ask = _join(f"The player performs these {h} actions in order: {' '.join(actions)}",
                "First give the player's starting position, then its position after each action. "
                "If an action is blocked, the position stays the same.",
                f"The list must contain exactly {h + 1} positions: the start, then one after each action.")
    if modality == 'image':
        return _join(RULES, legend_img(legend), RULER_IMG, coord_img(n, m), ask, f"{JSON} {E4_FMT}")
    return _join(RULES, LEGEND_TXT, RULER_TXT, coord_txt(n, m), board_txt(text_ruler), ask, f"{JSON} {E4_FMT}")


# ---------------------------------------------------------------- token 上限
MAX_NEW_TOKENS = {'E0': {'instruct': 1024, 'thinking': 32768},
                  'E12': {'instruct': 1024, 'thinking': 16384},
                  'E3': {'instruct': 1024, 'thinking': 16384},
                  'E4': {'instruct': 1024, 'thinking': 16384}}


# ================================================================ v0.7 add-on variants (sokostate-v07-addon-1)
# Each variant changes exactly one thing relative to the v0.6 prompt it is built from.
JSON_REASON = "Give your final answer as a JSON object in this format:"


def with_reason(prompt):
    """v0.6 prompt with the 'Return ONLY ... no explanation' instruction relaxed, so thinking models may reason."""
    if prompt.count(JSON) != 1:
        raise ValueError('JSON_INSTRUCTION_NOT_FOUND')
    return prompt.replace(JSON, JSON_REASON)


def prompt_e0_ruler(*, legend):
    """E0 image with row/column numbers drawn on the board; only the ruler sentence is added."""
    return _join(RULES, legend_img(legend), RULER_IMG, E0_ASK, f"{JSON} {E0_FMT}")


def prompt_e3_ruler(modality, *, action, n, m, legend=None, text_ruler=None):
    ask = _join(f"The player is about to press {action} (move {WORD[action]}). Answer three questions.",
                "\"start\": the player's position now.", E3_TYPES, "\"end\": the player's position after the action.")
    if modality == 'image':
        return _join(RULES, legend_img(legend), RULER_IMG, coord_img(n, m), ask, f"{JSON} {E3_FMT}")
    return _join(RULES, LEGEND_TXT, RULER_TXT, coord_txt(n, m), board_txt(text_ruler), ask, f"{JSON} {E3_FMT}")


E5_FMT = '{"board": ["<row 1>", "<row 2>", "..."]}'


def prompt_e5(*, legend, n, m):
    ask = ("Write out the whole board as text, one string per row from top to bottom, using these symbols: # wall, "
           "_ floor, . goal, $ box, * box on a goal, @ player, + player on a goal. "
           f"The board has {n} rows and {m} columns, including the outer wall, so every string has {m} characters.")
    return _join(legend_img(legend), ask, f"{JSON} {E5_FMT}")


# ================================================================ E0-plus (v0.8): re-show the board every few moves (VAGEN-style)
E0P_INTRO = ("This puzzle is played in turns. In each turn you give the next 1 to 3 actions; they are carried out, and then "
             "you are shown the new board.")
E0P_ASK = "Give the next 1 to 3 actions for the player, using only the letters U, D, L and R."
E0P_FMT = '{"actions": "<1 to 3 letters>"}'


def e0p_history(done):
    if not done:
        return "No actions have been carried out yet."
    return f"Actions carried out so far ({len(done)} in total, oldest first): {done}"


def _e0p_k(k):
    """Intro, ask and answer format for at most k actions per turn (k = 3 gives the v0.8 text unchanged)."""
    r = lambda s: s if k == 3 else s.replace('1 to 3', f'1 to {k}')
    return r(E0P_INTRO), r(E0P_ASK), r(E0P_FMT)


def prompt_e0plus(modality, *, legend=None, text=None, done='', k=3):
    """The board shown is the CURRENT position. Same rules and answer format as E0; only the 1-k action limit and the
    history line are new."""
    intro, ask, fmt = _e0p_k(k)
    if modality == 'image':
        return _join(RULES, legend_img(legend), intro, e0p_history(done), ask, f"{JSON} {fmt}")
    return _join(RULES, LEGEND_TXT, board_txt(text), intro, e0p_history(done), ask, f"{JSON} {fmt}")


# ---------------------------------------------------------------- E0-plus control (v0.9): explicit "current board" label
E0P_CURRENT = "Current board (all the actions listed below have already been carried out; this is the position now):"


def prompt_e0plus_current(*, text, done='', k=3):
    """Same as the E0-plus text prompt except the board label, which states that the board shown is the current position."""
    intro, ask, fmt = _e0p_k(k)
    board = f"{E0P_CURRENT}\n```\n{text}\n```"
    return _join(RULES, LEGEND_TXT, board, intro, e0p_history(done), ask, f"{JSON} {fmt}")
