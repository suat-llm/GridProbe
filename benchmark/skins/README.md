# skins

## 贴图放哪里
| 子文件夹 | 放什么 | 要求 |
|---|---|---|
| `墙壁/` | 墙格贴图 | 铺满整格、不透明 |
| `空地/` | 空地格贴图 | 铺满整格、不透明 |
| `目标点/` | 目标点贴图 | 建议透明背景 PNG（画在空地上面） |
| `箱子/` | 箱子贴图 | 建议透明背景 PNG（画在空地/目标点上面） |
| `人物/` | 玩家贴图 | 建议透明背景 PNG |

- 任意尺寸都行，会缩放成一格（默认 48 像素）。叠放顺序：空地 → 目标点 → 箱子/人物（"箱子在目标点上" = 目标点 + 箱子）。
- 文件名：`<皮肤名>_<任意>.png`。`--skin warehouse` 只从 `warehouse_` 开头的文件里挑；不写 `--skin` 则每类随机挑一张。
- 现在已放入 5 套：flat（纯色，即 10-09 实验的"简洁网格"）、warehouse（纹理，主皮肤）、blueprint、pixel、garden。
- 新加一套皮肤时，在 `皮肤说明.json` 里加一句给模型看的图例（描述墙、空地、目标点、箱子、人物分别长什么样）。
- 网格线不需要贴图：`--line true` 时由程序画。

## 命令行
```
python skin_maker.py --map examples/example_boxoban.txt --index 0 --out 示例输出 --skin warehouse --line true
python skin_maker.py --map examples/example_underscore.txt --out 示例输出 --skin flat --ruler true --hotspot box
python skin_maker.py --map examples/example_irregular.xsb --out 示例输出 --hotspot all --seed 3
```
| 参数 | 含义 |
|---|---|
| `--map` | 关卡文件（单关、多关合集、Boxoban 格式都行，不用先改空格） |
| `--index` | 多关文件里只画第几关（从 0 开始）；不写就全部画 |
| `--skin` | 皮肤名；不写则每类随机 |
| `--line true/false` | 网格线（默认 false）；`--line-style game/thin` |
| `--ruler true/false` | 左边和上面写行列号（默认 false） |
| `--hotspot` | 标注点：`false`（默认）/ `wall` / `floor`（也可写 `ground`）/ `goal` / `box` / `player` / `all`（先随机选类别再随机选格）；也可写成 `--hotpot` |
| `--hotspot-color` | 标注点颜色，默认品红 `#FF00CC`（目标点是红圈，所以不用大红）；改颜色时同时改 `prompts.py` 的 `DOT_COLOR_NAME` |
| `--hotspot-size` | 标注点直径占一格的比例，默认 0.3 |
| `--cell` / `--canvas` / `--seed` | 每格像素（48）/ 画布边长（768）/ 随机种子 |

每张图同时输出同名 `.json`（groundtruth）：标注点的类别和 `[行, 列]`、像素中心、用到的贴图、棋盘在画布上的位置，以及文字地图、带行列号的文字地图、标记层（标注格写 X）。
标注点只会放在单一类别的格子上（不选"箱子在目标点上""人物在目标点上"，墙不选四个角）。
