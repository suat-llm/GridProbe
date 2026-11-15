"""
skin_maker.py —— 把符号化地图拼成皮肤地图（可加网格线、行列号、红点标注）   SokoState-Bench v0.6 共享代码
================================================================================================
【输入】
  1. 一关地图：rows（soko_map.parse_level 的结果），或命令行 --map 指向的关卡文件
     （单关、多关合集、Boxoban 格式都行；空格/下划线/减号都当空地，不用事先转换）。
  2. 贴图文件夹 tiles_root（默认是"skins"文件夹），里面 5 个子文件夹放单格贴图：
        墙壁/   空地/   目标点/   箱子/   人物/
     - 支持 png / jpg / webp，任意尺寸（会缩放到一格大小）。
     - 墙壁、空地：铺满整格的不透明图。目标点、箱子、人物：建议用透明背景的 png，
       画的时候按 空地 → 目标点 → 箱子/人物 的顺序叠上去（箱子在目标点上 = 目标点 + 箱子）。
     - 文件名约定：<皮肤名>_<任意>.png，例如 warehouse_wall.png、flat_box.png。
       指定 --skin warehouse 时，每个子文件夹只从 warehouse_ 开头的文件里挑；
       不指定时，每个子文件夹随机挑一张（同一张图里同一类用同一张贴图）。
  3. 选项：网格线 --line、行列号 --ruler、红点标注 --hotspot（见下）。

【输出】
  - PNG 图片：固定画布（默认 768×768，背景 #EEEEEE），每格默认 48 像素，棋盘左上角对齐到 32 像素网格。
  - 同名 JSON（groundtruth 与元数据）：
      {"rows": 地图, "skin": 用到的贴图, "cell_px", "board_x0", "board_y0", "line", "ruler",
       "hotspot": {"category": "box", "cell": [行, 列], "pixel_center": [x, y]} 或 null,
       "text": 文字地图, "text_ruler": 带行列号的文字地图,
       "mark_layer": 标记层（红点所在格写 X）, "mark_layer_ruler": 带行列号的标记层}

【红点标注 --hotspot】
  false（默认，不画）| wall | floor（也可写 ground）| goal | box | player | all（先随机选类别，再随机选该类一格）
  在选中格子的正中心画一个实心圆点（默认品红色 #FF00CC、白边、直径 0.3 格），并把位置和类别写进 JSON。
  - 只会选"单一类别"的格：不选"箱子在目标点上""人物在目标点上"的格，墙不选四个角。
  - 默认颜色不用大红，是因为目标点画的是红圈，红点容易被当成目标点；需要时可用 --hotspot-color 改。
  - 也可以用 hotspot_cell=(行, 列) 直接指定画在哪一格（出题脚本用这种方式控制类别均衡）。

【网格线 --line】
  true 时在每格边上画线：game 风格 = 深色 2 像素 + 白色 1 像素内框（与 10-09 实验的有格图一致），
  thin 风格 = 1 像素深色细线。网格线由程序画，不需要单独的贴图文件夹。

【命令行示例】
  python skin_maker.py --map examples/example_boxoban.txt --index 0 --out 示例输出 --skin warehouse --line true
  python skin_maker.py --map examples/example_underscore.txt --out 示例输出 --skin flat --line false --ruler true --hotspot box
  python skin_maker.py --map examples/example_irregular.xsb --out 示例输出 --hotspot all --seed 3
================================================================================================
"""
from __future__ import annotations
import argparse, json, math, os, random, sys
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from soko_map import parse_level, load_levels, to_text, to_text_ruler, mark_layer, CLASS  # noqa: E402

FOLDERS = {'wall': '墙壁', 'floor': '空地', 'goal': '目标点', 'box': '箱子', 'player': '人物'}
CATEGORIES = ['wall', 'floor', 'goal', 'box', 'player']
ALIASES = {'ground': 'floor', 'target': 'goal', 'person': 'player', 'crate': 'box'}
BG = (238, 238, 238)
IMG_EXT = ('.png', '.jpg', '.jpeg', '.webp')


def default_tiles_root():
    if os.path.isdir(os.path.join(HERE, FOLDERS['wall'])): return HERE
    return os.path.join(os.path.dirname(HERE), 'skins')


def legend_for(skin, tiles_root=None):
    """给模型看的图例句（每套皮肤一句），来自 tiles_root/皮肤说明.json。"""
    p = os.path.join(tiles_root or default_tiles_root(), '皮肤说明.json')
    return json.load(open(p, encoding='utf-8'))[skin]


def pick_tiles(tiles_root=None, skin=None, rng=None):
    """每类挑一张贴图：{'wall': 路径, 'floor': ..., 'goal': ..., 'box': ..., 'player': ...}"""
    tiles_root = tiles_root or default_tiles_root(); rng = rng or random.Random(0); out = {}
    for cat, folder in FOLDERS.items():
        d = os.path.join(tiles_root, folder)
        files = sorted(f for f in os.listdir(d) if f.lower().endswith(IMG_EXT)) if os.path.isdir(d) else []
        if skin: files = [f for f in files if f.startswith(skin + '_')]
        if not files:
            raise FileNotFoundError(f'{d} 里没有{"以 " + skin + "_ 开头的" if skin else ""}贴图文件')
        out[cat] = os.path.join(d, rng.choice(files))
    return out


_cache = {}
def _tile(path, size, mode):
    key = (path, size, mode)
    if key not in _cache:
        im = Image.open(path).convert('RGBA')
        resample = Image.BOX if im.width % size == 0 and im.height % size == 0 else Image.LANCZOS
        im = im.resize((size, size), resample)
        if mode == 'RGB':
            bg = Image.new('RGBA', im.size, (255, 255, 255, 255)); bg.alpha_composite(im); im = bg
        _cache[key] = im
    return _cache[key]


def _font(tiles_root, px):
    f = os.path.join(tiles_root, '字体', 'DejaVuSans-Bold.ttf')
    try: return ImageFont.truetype(f, max(8, int(px)))
    except OSError: return ImageFont.load_default()


def hotspot_candidates(rows, category):
    """某类别可以放红点的格（只选单一类别的格；墙不选四个角）。"""
    n, m = len(rows), len(rows[0]); corners = {(1, 1), (1, m), (n, 1), (n, m)}
    want = {'wall': '#', 'floor': '_', 'goal': '.', 'box': '$', 'player': '@'}[category]
    return [(r + 1, c + 1) for r, row in enumerate(rows) for c, ch in enumerate(row)
            if ch == want and not (category == 'wall' and (r + 1, c + 1) in corners)]


def choose_hotspot(rows, category, rng):
    category = ALIASES.get(category, category)
    if category == 'all':
        cats = [c for c in CATEGORIES if hotspot_candidates(rows, c)]
        category = rng.choice(cats)
    cands = hotspot_candidates(rows, category)
    if not cands: raise ValueError(f'这张地图里没有可以标注的"{category}"格')
    if category == 'wall':   # 内墙和外墙各一半机会（内墙更能考识别）
        n, m = len(rows), len(rows[0])
        inner = [p for p in cands if 1 < p[0] < n and 1 < p[1] < m]
        if inner and rng.random() < 0.5: cands = inner
    return category, rng.choice(cands)


def render_map(rows, out_png=None, *, tiles_root=None, skin=None, tiles=None, seed=0, cell=48, canvas=768,
               line=False, line_style='game', ruler=False, hotspot=None, hotspot_cell=None,
               hotspot_color='#FF00CC', hotspot_size=0.30, offset=(0, 0), align=32):
    """拼一张皮肤地图，返回元数据（含 groundtruth）。参数含义见文件开头。"""
    tiles_root = tiles_root or default_tiles_root(); rng = random.Random(seed)
    rows = [r.replace(' ', '_') for r in rows]
    tiles = tiles or pick_tiles(tiles_root, skin, rng)
    n, m = len(rows), len(rows[0]); W, H = m * cell, n * cell
    board = Image.new('RGBA', (W, H))
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            x, y = c * cell, r * cell
            base = 'wall' if ch == '#' else 'floor'
            board.paste(_tile(tiles[base], cell, 'RGB'), (x, y))
            layers = {'.': ['goal'], '*': ['goal', 'box'], '+': ['goal', 'player'], '$': ['box'], '@': ['player']}.get(ch, [])
            for lay in layers:
                board.alpha_composite(_tile(tiles[lay], cell, 'RGBA'), (x, y))
    d = ImageDraw.Draw(board)
    if line:
        k = cell / 48
        for r in range(n):
            for c in range(m):
                x, y = c * cell, r * cell
                if line_style == 'thin':
                    d.rectangle([x, y, x + cell - 1, y + cell - 1], outline=(40, 44, 52), width=1)
                else:
                    wd, wi = max(1, round(2 * k)), max(1, round(k))
                    d.rectangle([x, y, x + cell - 1, y + cell - 1], outline=(32, 36, 43), width=wd)
                    d.rectangle([x + wd, y + wd, x + cell - 1 - wd, y + cell - 1 - wd], outline=(255, 255, 255), width=wi)
    hs = None
    if hotspot_cell is not None or (hotspot and str(hotspot).lower() not in ('false', 'none', '0')):
        if hotspot_cell is not None:
            r, c = hotspot_cell; cat = CLASS[rows[r - 1][c - 1]]
            if hotspot and str(hotspot).lower() not in ('all', 'false', 'none') and ALIASES.get(hotspot, hotspot) != cat:
                raise ValueError(f'hotspot_cell {hotspot_cell} 是 {cat}，与要求的 {hotspot} 不符')
        else:
            cat, (r, c) = choose_hotspot(rows, str(hotspot).lower(), rng)
        if cat not in CATEGORIES: raise ValueError(f'红点不能放在"{cat}"格上（只能是单一类别的格）')
        cx, cy, rad = (c - .5) * cell, (r - .5) * cell, hotspot_size * cell / 2
        d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=hotspot_color, outline=(255, 255, 255), width=max(2, round(cell / 24)))
        hs = {'category': cat, 'cell': [r, c]}

    x0 = align * math.floor((canvas - W) / 2 / align) + offset[0]
    y0 = align * math.floor((canvas - H) / 2 / align) + offset[1]
    if x0 < 0 or y0 < 0 or x0 + W > canvas or y0 + H > canvas:
        raise ValueError(f'{n}×{m} 的地图在 {cell} 像素/格时放不进 {canvas} 画布，请调小 --cell 或调大 --canvas')
    img = Image.new('RGB', (canvas, canvas), BG); img.paste(board.convert('RGB'), (x0, y0))
    if ruler:
        if x0 < 0.8 * cell or y0 < 0.8 * cell: raise ValueError('画布边缘放不下行列号')
        dc = ImageDraw.Draw(img); f = _font(tiles_root, 0.40 * cell)
        for i in range(n): dc.text((x0 - 0.18 * cell, y0 + (i + .5) * cell), str(i + 1), font=f, fill=(40, 40, 40), anchor='rm')
        for j in range(m): dc.text((x0 + (j + .5) * cell, y0 - 0.18 * cell), str(j + 1), font=f, fill=(40, 40, 40), anchor='mb')
    if hs: hs['pixel_center'] = [round(x0 + (hs['cell'][1] - .5) * cell), round(y0 + (hs['cell'][0] - .5) * cell)]
    meta = {'rows': rows, 'skin': {k: os.path.basename(v) for k, v in tiles.items()}, 'cell_px': cell, 'canvas_px': canvas,
            'board_x0': x0, 'board_y0': y0, 'line': bool(line), 'line_style': line_style if line else None, 'ruler': bool(ruler),
            'hotspot': hs, 'text': to_text(rows), 'text_ruler': to_text_ruler(to_text(rows))}
    if hs:
        ml = mark_layer(rows, {tuple(hs['cell']): 'X'})
        meta.update(mark_layer=ml, mark_layer_ruler=to_text_ruler(ml))
    if out_png:
        os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
        img.save(out_png)
        meta['image'] = os.path.basename(out_png)
    return meta


def contact_sheet(entries, out_png, tiles_root=None, thumb=300, cols=4):
    """人工核对用的拼图：entries = [(图片路径 或 None, 说明文字, 文字地图 或 None), ...]。
    有图片就贴缩略图；没有图片但有文字地图（文字版题目）就把文字画成图。"""
    tiles_root = tiles_root or default_tiles_root()
    try:
        mono = ImageFont.truetype(os.path.join(tiles_root, '字体', 'DejaVuSansMono.ttf'), 13)
        small = ImageFont.truetype(os.path.join(tiles_root, '字体', 'DejaVuSans-Bold.ttf'), 12)
    except OSError:
        mono = small = ImageFont.load_default()
    cap_h = 46; rows = (len(entries) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * (thumb + 10), rows * (thumb + cap_h + 10)), 'white'); d = ImageDraw.Draw(sheet)
    for i, (path, cap, text) in enumerate(entries):
        x, y = (i % cols) * (thumb + 10), (i // cols) * (thumb + cap_h + 10)
        if path:
            im = Image.open(path).convert('RGB'); im.thumbnail((thumb, thumb)); sheet.paste(im, (x, y))
        elif text:
            tile = Image.new('RGB', (thumb, thumb), (246, 246, 246)); td = ImageDraw.Draw(tile)
            td.multiline_text((6, 6), text, font=mono, fill=(20, 20, 20), spacing=2); sheet.paste(tile, (x, y))
        d.multiline_text((x + 2, y + thumb + 3), cap, font=small, fill=(30, 30, 30), spacing=2)
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True); sheet.save(out_png)


def _bool(s):
    return str(s).lower() in ('1', 'true', 'yes', 'y', 't')


def main():
    ap = argparse.ArgumentParser(description='符号化地图 → 皮肤地图（PNG + groundtruth JSON）')
    ap.add_argument('--map', required=True, help='关卡文件（单关/多关/Boxoban 格式）')
    ap.add_argument('--index', type=int, default=None, help='多关文件里取第几关（从 0 开始）；不写则全部渲染')
    ap.add_argument('--out', required=True, help='输出文件夹')
    ap.add_argument('--tiles', default=None, help='贴图根目录（含 墙壁/空地/目标点/箱子/人物），默认"skins"')
    ap.add_argument('--skin', default=None, help='只用以 <皮肤名>_ 开头的贴图，如 warehouse、flat；不写则每类随机')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cell', type=int, default=48)
    ap.add_argument('--canvas', type=int, default=768)
    ap.add_argument('--line', default='false', help='true/false：是否画网格线')
    ap.add_argument('--line-style', default='game', choices=['game', 'thin'])
    ap.add_argument('--ruler', default='false', help='true/false：是否在左边和上面写行列号')
    ap.add_argument('--hotspot', '--hotpot', dest='hotspot', default='false',
                    help='false | wall | floor(ground) | goal | box | player | all')
    ap.add_argument('--hotspot-color', default='#FF00CC')
    ap.add_argument('--hotspot-size', type=float, default=0.30, help='圆点直径占一格的比例')
    a = ap.parse_args()
    levels = load_levels(a.map)
    if a.index is not None: levels = [dict(levels[a.index], name=levels[a.index]['name'])]
    base = os.path.splitext(os.path.basename(a.map))[0]
    for i, lv in enumerate(levels):
        name = f'{base}_{a.index if a.index is not None else i}'
        meta = render_map(lv['rows'], os.path.join(a.out, name + '.png'), tiles_root=a.tiles, skin=a.skin,
                          seed=a.seed + i, cell=a.cell, canvas=a.canvas, line=_bool(a.line), line_style=a.line_style,
                          ruler=_bool(a.ruler), hotspot=a.hotspot, hotspot_color=a.hotspot_color, hotspot_size=a.hotspot_size)
        meta['level_name'] = lv['name']
        json.dump(meta, open(os.path.join(a.out, name + '.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print('写出', os.path.join(a.out, name + '.png'), '红点' if meta['hotspot'] else '', meta['hotspot'] or '')


if __name__ == '__main__':
    main()
