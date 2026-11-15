import json, sys
p = sys.argv[1]; d = json.load(open(p))
d.setdefault('notes', {})['E4'] = (
 "Image items (480, repeat 0). R1 gets the first step right every time (first-step error 0% vs base 9.0%; step-0 acc 97.7 vs 81.9), but strict final "
 "accuracy collapses 43.1 -> 6.7% and strict trajectory 35.0 -> 4.6%. 412/480 R1 outputs are invalid, 368 of them 'WALL' (the trajectory walks "
 "through a wall; base: 154 invalid, 133 WALL), i.e. R1 no longer simulates the moves against the board. R1 thinks only ~430-1340 chars (median 1,055) "
 "vs base 15,064, and its accuracy is low in every length bin (0-1000: 7.5%, 1000-2000: 7.0%). Base accuracy falls with thinking length "
 "(quartiles 61.7 -> 51.7 -> 39.2 -> 20.0%; first-step error 7.5 -> 13.3%), again long thinking marks hard items. Paired strict final: 189 base-correct -> "
 "R1-wrong vs 14 base-wrong -> R1-correct. Same story as E3: perception (start/first step) fixed, multi-step reasoning on images lost with the short "
 "template-like thinking. First-error-step histograms count only valid trajectories (invalid ones are listed separately).")
json.dump(d, open(p, 'w'), indent=1)
