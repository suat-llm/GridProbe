import glob, sys
from PIL import Image
H = sys.argv[1]
a = sorted(glob.glob(H + '/code/data/public/images/*__img_garden_line.png'))
b = sorted(glob.glob(H + '/code/data/public/images/*__img_garden_line_ruler.png'))
picks = [Image.open(a[0]), Image.open(b[len(b) * 3 // 4])]
w = Image.new('RGB', (sum(p.width for p in picks) + 20, max(p.height for p in picks)), 'white'); x = 0
for p in picks: w.paste(p, (x, 0)); x += p.width + 20
w.save(H + '/heldout_examples.png'); print(a[0], b[len(b) * 3 // 4])
