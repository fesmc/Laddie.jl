# Water column measured normal to the draft

- **Type:** dead end
- **Status:** not implemented (2026-12-14)
- **Commits:** none
- **Code:** `RelativeMaxLayerThickness`, `TopographicMaxLayerThickness` in `src/physics/max_layer_thickness.jl` (the caps that would use it)

## Idea

Measure the water column from the draft along its normal down to the bed, H_n, instead of vertically, H_w, to give the layer more room where the draft is steep, near the grounding line.

## Why it is a dead end

- The vertical cap is already exact for a layer parallel to the draft.
  Laddie's H is the vertical thickness, so the layer's lower interface lies at `z_draft − H`. It stays above the bed if and only if H ≤ H_w in every column, at any slope.
- H_n is longer than H_w only when the bed is not parallel to the draft.
  With θ the draft slope and β the bed slope along the draft gradient, H_n = H_w cos β / cos(θ − β): H_w / cos θ over a flat bed, H_w cos θ over a parallel one.
  Comparing the normal thickness H cos θ with H_n allows H ≤ r H_w, r = cos β / (cos θ cos(θ − β)), so the interface dips below the bed by (r − 1) H_w.
  The normal ray meets the bed H_n sin θ downstream (≈ 15 m for H_w = 50 m, θ = 17°): it gives the cell the column of a neighbouring point, not its own.
- Draft slopes are steep near the grounding line, but there the bed runs nearly parallel to the draft, so r stays close to 1.
  BedMachine v4, floating cells, centred slopes of the ice base (grounded neighbours included), block means for 1 and 2 km:

  | dx | cells | θ p50 / p90 / p99 (°) | r − 1 p50 / p90 / p99 (%) | r − 1 > 5 % |
  |---|---|---|---|---|
  | 500 m, all floating | 6 014 795 | 0.4 / 2.6 / 10.6 | 0.0 / 0.13 / 2.4 | 0.36 % |
  | 500 m, next to grounded | 96 799 | 3.9 / 16.8 / 44.2 | 0.0 / 0.7 / 6.0 | 1.4 % |
  | 500 m, H_w < 50 m, next to grounded | 86 907 | 3.7 / 17.4 / 45.0 | 0.0 / 0.3 / 3.8 | 0.64 % |
  | 1 km, next to grounded | 28 576 | 2.5 / 9.6 / 24.8 | 0.0 / 0.28 / 1.7 | 0.08 % |
  | 2 km, next to grounded | 16 753 | 1.6 / 6.0 / 13.7 | 0.0 / 0.09 / 0.48 | 0 % |

  Over a flat bed the same slopes would give 1/cos²θ − 1 = 9 % at the p90 of 500 m grounding-line cells. The bed slope removes most of it.
- The cells the cap is meant for are thicker than their column by factors of 2 to 10 or more (`open-questions/layer-thicker-than-water-column.md`), far beyond r.
- The real problem was the *mean* water column of a 1 km cell, which hides channels.
  The subgrid water column fixes that (`improvements/flux-form-tracers.md`): at the Larsen C problem cells it is 13–29 m instead of 1.4–2.4 m.

The numbers come from `draft-normal-water-column/slopes.jl`.

## What would reopen it

A relative cap back in reference runs at 500 m or finer, binding mostly in the few grounding-line cells where r − 1 > 5 %.
Even then, the gain would be a layer that crosses the bed. Today, with no relative cap in reference runs (`relative-thickness-cap.md`), the water column does not enter the cap at all.
