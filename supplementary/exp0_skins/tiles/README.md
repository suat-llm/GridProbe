# meadow / bluebrick tiles (gp1118, 2026-11-18)
Cut from example boards rendered by skin_maker at 48 px/cell with game-style
grid lines). Each 48x48 cell -> 192x192 by nearest-neighbour (render downsamples by BOX, so a 48-px render reproduces the example
exactly; verified: re-rendering both example boards gives 0 differing pixels). Overlays (goal/box/player) = pixels that differ from
the plain floor cell, alpha 0 elsewhere; the 3-px cell border (covered by grid lines) is transparent.
meadow_box.png is NOT in the example boards (the maze has no boxes): drawn here as a gray stone block (bluebrick wall texture x0.62,
dark outline) at the same size/position as bluebrick's crate, matching the legend "gray stone blocks are boxes". Used only for the
Sokoban meadow P1+P2 control.
