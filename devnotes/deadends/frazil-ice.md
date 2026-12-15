# Relaxed frazil ice

- **Type:** dead end
- **Status:** code in main, default off (`NoFrazilIce()`); not used in reference runs since 2026-11-04
- **Commits:** fed5db0 (feature), 9f6b8d7 (merge)
- **Code:** `RelaxedFrazilIce` and `frazil!` in `src/physics/frazil.jl`; output `:frazil`

## Idea

Laddie under-refreezes beneath Ronne compared with ocean models.
Real ISW plumes release most of their supercooling as frazil (Jenkins & Bombosch 1995), and Laddie only has basal freezing.
Closure: `ḟ = c_p H max(T_f − T, 0) / (L τ)`, which relaxes T to T_f over τ.
Salt stays in the layer, and the ice leaves at the layer's T and velocity.
There is no published τ for a depth-integrated plume. The default of 1 h comes from Rees Jones & Wells (2018).

## Why it is a dead end

Pan-Antarctic, BedMachine v4, v2 physics, ISMIP6 J20 front-cell ocean, day 300, Gt/yr ([laddie-perbasin](https://github.com/JanJereczek/laddie-perbasin)).
LADDIE v2 has no frazil and refreezes 38.9 Gt/yr.

| setup | basal refreezing | frazil | net melt, 42 shelves |
|---|---|---|---|
| 1 km, 0.8 cap, first-guess parameters, τ 1 h | ~1 | 23 | +8 |
| 2 km, 0.8 cap, τ 1 h | 4.0 → 0.1 | 90 | 1683 → 1706 |
| 2 km, absolute cap (reference spin-up), τ 24 h | 38.2 → 3.5 | 241 | 1620 → 1704 |

- Frazil **replaces** basal refreezing instead of adding to it. It is 2.3–6× v2's total refreezing.
- Net melt in the table is melt minus basal freezing: it leaves the frazil out.
  The 2 km τ 24 h run reproduces its +84 Gt/yr on all shelves (+83) only without the frazil.
- The pattern looked wrong: Paolo et al. (2023) freezing areas (central/eastern Ronne, Amery, Ross, Filchner, Brunt) turn to weak melt.
  That holds for basal melt alone; with frazil counted as accretion, those areas freeze (see below). Not yet mapped against Paolo.
- The actual cause of missing refreezing was the relative layer-thickness cap.
  Without it, Laddie.jl's refreezing matches LADDIE v2's shelf by shelf (Ronne 22.0 vs 22.0).

### Where the frazil forms (checked 2026-12-03)

2 km, absolute cap, τ 24 h, against the same run without frazil, day 300, all shelves.
Speed is √(U² + V² + u_tide²), standing in for u★; water column is the deepest 500 m subcell's.
Script: `frazil-ice/frazil-where.jl` (run from laddie-perbasin, the two run directories as arguments).

| | frazil (frazil run) | basal freezing (control) |
|---|---|---|
| total, Gt/yr | 262.9 | 41.7 |
| weighted median H, m | 281 | 154 |
| weighted median speed, m/s | 0.13 | 0.089 |
| share from cells with H ≥ water column | 57 % | 26 % |
| Filchner-Ronne / Ross / Amery, Gt/yr | 167 / 36 / 29 | 27 / 5.7 / 5.5 |

- **Not spread through the cavity.** 99.7 % of the frazil falls where the control freezes at the base, which is also where it is supercooled (9.9 % of the shelf).
- **Not slow water.** 65 % of the frazil forms at speeds above 0.1 m/s, against 44 % of the control's freezing.
- **Too much, uniformly.** Frazil is 5–6× the control's freezing on every large shelf.
- **Partly an H artefact.** Formation scales with H, and 111 cells near the 10 000 m cap (water column ~400 m) give 44 Gt/yr.
  Limiting H to the water column in the closure leaves 158 Gt/yr, still ~4× the control.
- What remains points to the missing sink: deposited at once, crystals can never melt again in entrained water warmer than freezing.

## What would reopen it

- A prognostic frazil concentration (Smedsrud & Jenkins 2004), instead of instant deposition.
  Formation and deposition then have separate time scales: growth is fast once crystals exist, while rising out of the layer takes H/w_i, hours to a day, so crystals travel several cells.
  The concentration needs growth and remelting proportional to it, deposition `w_i C (1 − |u|²/u_c²)₊`, loss by detrainment, and crystal buoyancy in `drho`.
- A formation rate that does not scale with H where H exceeds the water column (`open-questions/layer-thicker-than-water-column.md`).
- A map of melt − basal freezing − frazil against Paolo et al. (2023), to settle whether the pattern was ever wrong.
