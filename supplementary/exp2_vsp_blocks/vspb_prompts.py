"""VSP blocks prompts for gp1118 experiment 2 (advisor answers 2026-11-18). Strings are read verbatim from the official
repo test.py files (github.com/UCSB-NLP-Chang/Visual-Spatial-Planning @ 6d74d7bb, VSP-main/blocks/<task>/test.py,
in_context_example_num = 0) with ast (nothing in the repo is executed), and assembled in the official input order:
  task1     [p1, example0.jpg, p2, p3, question, test image]
  task4     [p1, p2, example0.jpg, p3, p4, begin image, p5, action sequence]
  task-main [p1, p2, example0.jpg, p3, p4, begin image, p5, end image]
Text mode (our adaptation, as for the VSP maze; the repo ships text states but no text-mode script): the example photo ->
one bracketed sentence + that example's state in the repo's pure-text format; each test photo -> the item's pure-text state
(task1/task4 pure_text_rep_input, task-main input_text/output_text). Every other string is unchanged ("photo", "image" kept).
task1r (P2, advisor: "task1 反过来问"): task1 with the question and answer format reversed (colour -> position); the four edited
sentences are listed in REVERSE below; everything else is the task1 prompt.
"""
import ast, os
from pathlib import Path

BLOCKS = Path(os.environ.get('VSPB_BLOCKS', os.environ.get('GP_WORK', 'work') + '/vsp-v11/src/Visual-Spatial-Planning/VSP-main/blocks'))


def official_strings(task):
    tree = ast.parse((BLOCKS / task / 'test.py').read_text())
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id.startswith('prompt_input_') and isinstance(node.value, ast.Constant):
            out[node.targets[0].id] = node.value.value
    return out


TEXT_NOTE = ("\n[Text-only version: every block configuration is given as text instead of a photo. Each line is one stack, "
             "stacks are listed from left to right, and the blocks of a stack are listed from bottom to top.]\n")
EXAMPLE_STATE = ("- Stack with purple block\n- Stack with blue block\n- Stack with orange block, red block, from bottom to top\n")
REVERSE = [  # (task1 text, task1r text)
    ("answer a question regarding the color of blocks in a specific place.",
     "answer a question regarding the position of the block of a specific color."),
    ('As such, for the question "What is the color of the block at stack 3, level 1?", the correct answer is "<Output> orange".',
     'As such, for the question "Where is the orange block?", the correct answer is "<Output> stack 3, level 1".'),
    ('2. Then, answer the question with the format <Output> <Color>, where <Color> is one of (blue, yellow, purple, orange, red, green). For example, "<Output> red".',
     '2. Then, answer the question with the format <Output> stack <s>, level <l>, where <s> is the stack number and <l> is the level number. For example, "<Output> stack 2, level 1".'),
]


def rev(s):
    for a, b in REVERSE:
        if a in s: s = s.replace(a, b)
    return s


def check_reverse():
    P = official_strings('task1'); allp = P['prompt_input_1'] + P['prompt_input_2']
    for a, _ in REVERSE: assert allp.count(a) == 1, a


def state_text(p):
    return '\n' + Path(p).read_text().strip('\n') + '\n'


def sequence(task, mode, level, i, color=None):
    """Ordered list of ('text', str) / ('image', path). task in task1 | task1r | task4 | task-main."""
    t = 'task1' if task == 'task1r' else task
    P = official_strings(t); mp = BLOCKS / t / 'maps' / f'level{level}'
    ex = ('image', BLOCKS / t / 'prompt-visual-images/example0.jpg') if mode == 'img' else ('text', TEXT_NOTE + '\n' + EXAMPLE_STATE)
    if t == 'task1':
        q = (mp / 'text_input' / f'{i}.txt').read_text()
        if task == 'task1r': q = f'Where is the {color} block?\n'
        test = ('image', mp / 'image_input' / f'{i}.jpg') if mode == 'img' else ('text', state_text(mp / 'pure_text_rep_input' / f'{i}'))
        p1, p2, p3 = P['prompt_input_1'], P['prompt_input_2'], P['prompt_input_3']
        if task == 'task1r': p1, p2 = rev(p1), rev(p2)
        return [('text', p1), ex, ('text', p2), ('text', p3), ('text', q), test]
    if t == 'task4':
        q = (mp / 'text_input' / f'{i}.txt').read_text()
        test = ('image', mp / 'image_input' / f'{i}.jpg') if mode == 'img' else ('text', state_text(mp / 'pure_text_rep_input' / f'{i}.txt'))
        return [('text', P['prompt_input_1']), ('text', P['prompt_input_2']), ex, ('text', P['prompt_input_3']), ('text', P['prompt_input_4']),
                test, ('text', P['prompt_input_5']), ('text', q)]
    b = ('image', mp / 'input_img' / f'{i}.jpg') if mode == 'img' else ('text', state_text(mp / 'input_text' / f'{i}.txt'))
    e = ('image', mp / 'output_img' / f'{i}.jpg') if mode == 'img' else ('text', state_text(mp / 'output_text' / f'{i}.txt'))
    return [('text', P['prompt_input_1']), ('text', P['prompt_input_2']), ex, ('text', P['prompt_input_3']), ('text', P['prompt_input_4']),
            b, ('text', P['prompt_input_5']), e]
