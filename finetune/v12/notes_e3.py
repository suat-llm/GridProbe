import json, sys
p = sys.argv[1]; d = json.load(open(p))
d.setdefault('notes', {})['E3'] = (
 "Base: type accuracy depends strongly on getting the start right (67.3% when start correct vs 41.2% when wrong), and falls with longer thinking "
 "(within-model quartiles 72 -> 56 -> 44 -> 28%; long thinking marks items the model is confused about). "
 "R1: start accuracy jumps 33.7 -> 80.7% (eyes fixed), but type accuracy GIVEN a correct start is only 39.3% vs base 67.3%, i.e. the perception gain does "
 "not reach the answer: R1 thinks ~400-840 chars on every image item (all in the 0-1000 bin; cell-counting template style) and no longer reasons about the "
 "move. It mostly answers walk/push: box_box 5% (base 40), box_wall 18% (base 35), push 33% (base 42), wall 42% (base 57), walk 83% (base 77). "
 "Paired: 81 items base-correct -> R1-wrong vs 40 base-wrong -> R1-correct. So the E3 image drop is a reasoning-mode effect (short template thinking), not a perception effect.")
json.dump(d, open(p, 'w'), indent=1)
