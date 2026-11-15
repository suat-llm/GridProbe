"""VSP maze prompts (task1, task-main), copied verbatim from the official repo test.py files
(github.com/UCSB-NLP-Chang/Visual-Spatial-Planning @ 6d74d7bb, VSP-main/maze/<task>/test.py, in_context_example_num = 0).
Image mode = the official input sequence. Text mode = the same strings, with each image replaced by text (our adaptation,
the repo ships pure_text maps but no text-mode script): legend figure -> one bracketed sentence, example figure -> that
example map in the repo's pure_text format, test image -> the item's maps/levelN/pure_text/<id>.txt.
"""
from pathlib import Path

T1 = dict(
    p1='''
In this task, you will analyze a maze to determine if there is a hole in a specific position.
The following figure illustrates the appearances of the player, holes, lands, and the goal within the maze. You will need to focus on the appearance of the hole.
''',
    p2='''
Here is an example to illustrate how to analyze and answer the question:
''',
    p3='''
Example question: Is there a hole in row 3, column 3?

In this example:
- We check the position in row 3, column 3.
- According to the image, it is a land square. It does not contain a hole.
- Therefore, you will output "<Output> No".

Your output should be: "<Output> No" or "<Output> Yes", depending on whether there is a hole at the specified position.
''',
    p4="\n\nNow you will analyze the following maze and answer the question: ",
)

TM = dict(
    p1='''
As a professional maze solver, your task is to analyze a grid-based map and devise an action plan that enables a player to reach the goal from the starting point without falling into any holes, using the fewest possible moves. Since coding is not within your skill set, your approach relies on logical reasoning of the map.

- The game presents a fully observable grid-based map.
- The player starts at a specified grid square, with the goal located elsewhere on the map.
- Each grid square is either safe or contains a hole.
- Your goal is to guide the player to the goal while avoiding holes.
The following figure shows how the player, the holes (non-safe grid), the lands (safe grids), and the goals look like.
''',
    p2='''
- The action plan involves a series of moves: 'L' (left), 'R' (right), 'U' (up), or 'D' (down).
- Each move transfers the player to the adjacent square in that direction, provided it is a safe square. The player cannot move more than one square at a time.
- Moving off the edge of the map has no effect. The player will remain at the same square.
- DO NOT MOVE INTO A HOLE! Falling into a hole results in defeat.
- Locating at the grid containing the goal results in victory.
We provide an example to further illustrate the rules.
''',
    p3='''
In this provided example:
- The player is at Row 1, Column 1;
- The goal is at Row 4, Column 4;
- There are two holes: one at Row 1, Column 2, and another at Row 4, Column 1.
- The player can move DOWN. This is because moving down brings them to Row 2, Column 1, and this cell is safe (without holes).
- Moving UP has no effects. This is because the player is already in the topmost row.
- Similarly, moving LEFT has no effects because the player is already in the left-most column.
- Moving RIGHT places the player at Row 1, Column 2. Since there is a hole at this grid, this move results in a loss.

Now you will solve the given maze. To solve it, please generate text EXACTLY FOLLOW THE FOLLOWING STEPS:
1. First, interpret map. List where the player is at now, where is the goal, and where are the holes.
2. Then, generate an action plan to navigate to the goal step by step. At each step, you should check:
    (a) Where the current move leads the player to (the row and column);
    (b) What is in that grid. Is it a hole? Is it the goal? Is it an empty space?
    (c) Determine if that is a safe action. If not, correct it and re-generate the action plan.
3. Next, verify if the steps successfully navigate the player to the goal without falling into the hole. If not, restart from step 2 and re-generate this step.
4. If succeed, output an aggregated plan using "Action plan: <PLAN>", where <PLAN> is a string concatenated action in each step. For example, "Action plan: L,L,R,U,D" meaning an action plan of left, left, right, up, and down. Double check the final action plan is consistent with the previous analysis.
Do not output any extra content after the above aggregated output.
''',
    p4="\nPlease generate action plan for the following maze:",
)

# text-mode stand-ins for the two prompt figures (both tasks use the same two figures: identical files in the repo)
LEGEND_TEXT = ("\n[Text-only version: the maze is given as a text description instead of a figure. It lists the position of the player, "
               "the positions of the holes (not safe), and the position of the goal; every other square is land (safe).]\n")
EXAMPLE_TEXT = ("\nThis is a 4x4 map.\nThe player is at: row 1, column 1;\nThe hole(s) are at: Row 1, Column 2; Row 4, Column 1;\n"
                "The goal is at: Row 4, Column 4.\n")


def sequence(task, mode, maze_dir: Path, level: int, i: int):
    """Ordered list of ('text', str) / ('image', path) parts, as in the official test.py."""
    figs = maze_dir / task / 'prompt-visual-images'
    if task == 'task1':
        P = T1; mp = maze_dir / 'task1/maps' / f'level{level}'
        q = (mp / 'question' / f'{i}.txt').read_text()
        test = ('image', mp / 'img' / f'{i}.png') if mode == 'img' else ('text', '\n' + (mp / 'pure_text' / f'{i}.txt').read_text() + '\n')
        tail = [('text', P['p4']), test, ('text', q)]
    else:
        P = TM; mp = maze_dir / 'task-main/maps' / f'level{level}'
        test = ('image', mp / 'img' / f'{i}.png') if mode == 'img' else ('text', '\n' + (mp / 'pure_text' / f'{i}.txt').read_text() + '\n')
        tail = [('text', P['p4']), test]
    f1 = ('image', figs / 'system-figure-1.png') if mode == 'img' else ('text', LEGEND_TEXT)
    f2 = ('image', figs / 'system-figure-2.png') if mode == 'img' else ('text', EXAMPLE_TEXT)
    return [('text', P['p1']), f1, ('text', P['p2']), f2, ('text', P['p3'])] + tail
