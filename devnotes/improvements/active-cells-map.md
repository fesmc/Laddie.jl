# Active cells map

- **Type:** improvement
- **Status:** default (`AutoCells`) on branch `active-cells-map`, not yet in main, 2026-12-15
- **Commits:** 4762047 (cells as the last kernel argument, dense only), 31532db (the map, `Model(grid; cells)`, `AutoCells` default), 93fcb57 (diagnostics dense), bf39304, 46e871f, 39ae510 (fewer arrays and launches), 5cfe95d (AD tests), 12e7e5a (`with_cells`)
- **Code:** `AbstractCells`, `DenseCells`, `ActiveCells`, `AutoCells`, `_cell`, `_active_cells`, `_resolve_cells` in `src/utils/cells.jl`; `launch!`, `launch_interior!`, `with_cells`, `_cells_on` in `src/utils/backend.jl`; `Geometry.cells` in `src/simulation/grid.jl`; `_cells_on` for Reactant in `ext/LaddieReactantExt.jl`
- **Docs:** `docs/src/active_cells.md`

## Summary

Every kernel takes the cells it visits as its last argument and reads its index as `i, j = _cell(cells, I)`.
Under `ActiveCells` the launch is 1D over a list of `(i, j)` (`Int32`): the cells of `tmask` and one ring of neighbours.
A mapped run is bit-identical to a dense one, and 6.6–7.4× faster per step on pan-Antarctic GPU grids (7 % of the cropped rectangle active), 3.5× on 19 CPU threads.
`AutoCells` maps when the map holds at most 30 % of the rectangle; Reactant always runs dense.

## Evidence

Bit-identity, dense vs 1-ring map, CPU Float64 (`test/active_cells.jl` and scratch checks):

| setup | compared | result |
|---|---|---|
| synthetic continent, four shelves, open ocean, 169 gap cells (62 × 48), 30 steps; leapfrog with sink and connected gaps, FB-RK3, `ParamsAISv2` | state at two levels, melt; every cache matrix on the map | identical |
| ISOMIP 60 × 30, both integrators, 1 day | every array | identical |
| every `Params*v1/v2` alias, v1 walls, free slip, `NoInflowOpenOceanBC`, `LeakyGapsBC` | every array on the map | identical; outside it only `drho` of the v2 aliases (clamped everywhere dense, read nowhere) |
| ISOMIP 20 × 10, 2 days, ForwardDiff gradient of the mean melt in (C_d, γ_T, E_0) | gradient | identical |
| pan-Antarctic 4 km restart, Float32, CUDA, 13 steps | state and melt everywhere | identical |

Time per step, dense vs 1-ring map, from the same state (pan-Antarctic: the 500-day warm 2 km run of [laddie-perbasin](https://github.com/JanJereczek/laddie-perbasin), leapfrog, flux forms, nonlinear viscosity):

| domain | cells | in the map | backend | dense | mapped | speed-up |
|---|---|---|---|---|---|---|
| pan-Antarctic 2 km (spike: prototype kernels, 2 rings) | 2590 × 2193 | 7.3 % | H100, Float32 | 3.99 ms | 0.54 ms | 7.4× |
| pan-Antarctic 2 km | 2590 × 2193 | 6.8 % | 19 CPU threads, Float32 | 65.1 ms | 18.7 ms | 3.5× |
| ASE v2 | 241 × 501 | 24.8 % | 19 CPU threads, Float64 | 6.84 ms | 6.09 ms | 1.1× |
| PIG v1 | 262 × 222 | 43.6 % | 19 CPU threads, Float64 | 5.58 ms | 4.64 ms | 1.2× |
| pan-Antarctic 4 km | 1299 × 1100 | 7.3 % | A40, Float32 | 3.43 ms | 0.52 ms | 6.6× |
| FRIS v1 | 1017 × 932 | 45.9 % | A40, Float32 | 1.98 ms | 1.25 ms | 1.6× |
| Crosson–Dotson v1 | 262 × 337 | 43.1 % | A40, Float32 | 0.28 ms | 0.28 ms | 1.0× |
| ASE v2 | 241 × 501 | 24.8 % | A40, Float32 | 0.34 ms | 0.34 ms | 1.0× |
| ISOMIP+ v2 | 167 × 43 | 60.5 % | A40, Float32 | 0.32 ms | 0.34 ms | 0.96× |

- A mapped cell costs more than a dense one (index loads, scattered neighbours): ~2.7× on 19 CPU threads and ~1.85× on an H100 at 2 km (per-kernel spike), so the map breaks even near 37 % (CPU) and 54 % (GPU) of the rectangle. `AutoCells` uses 30 %.
- Small grids are launch-bound on both backends, mapped or not: ~40 launches at ~6 µs on the A40 (0.27–0.34 ms per step for every grid of ≤ 0.13 M cells above), ~5 ms per step on 19 CPU threads. Regional domains such as ASE gain little (1.0× on the A40, 1.1× on the CPU).
- Mapped at 2 km on the H100, 26 of 45 launches sat at that floor. Six launches per leapfrog step were removed with it (`Hdrho`, `dHdt` inline; the clamp inside the thickness step; one Robert–Asselin kernel), bit-identically.

## Parts that were needed

- One ring: every kernel writes only `out[i, j]`, and what a mapped cell reads is written on the active cells and the faces and front cells next to them. Zero rings breaks (u/v faces, front cells).
- The map is set after the initialisation, which runs dense, so cells outside it hold what a dense model holds; they are never written afterwards.
- Reductions over a whole scratch array must not follow a mapped launch: the T-point diagnostics (`ExactCFL`, the largest speed) run dense, and the NaN check is a `mapreduce` over the field and `tmask`.
- `to_backend` on a `ReactantBackend` switches to `DenseCells`: a gathered index `x[map[n]]` cannot be raised.

## Caveats

- Memory is unchanged: the arrays keep the size of the rectangle (packing was rejected because the geometry may change in time).
- A geometry change must rebuild the map (`with_cells`); what it writes into newly active cells is up to the geometry change.
- Fusions left out, with the reason: `_v_half` + `_other_x` stays two passes (a read wrapped along both axes raises to a gather, `reactant-kernel-forms.md`); `ent2`, `Hfb` and `diag` stay (rounding in the `ent2` output; FB-RK3 needs `Hfb`; `lap`, the candidate for `diag`, is read on the border ring).
