# Errors and undocumented choices in the LADDIE v1 and v2 reference code

- **Type:** improvement
- **Status:** findings reflected in main, 2026-11-24 (reproduction aliases, wall convention, scheme options)
- **Commits:** 97fed87 (`NonlinearLateralViscosity`, front-pressure truncation), 4107e10 (`PastLaplacianWeights`), f3f5fd8 (reproduction aliases, ASE v1 `dx`), d33fe0d (NEMO wall convention)
- **Code:** `Params<case>v1|v2`, `Simulation<case>v1|v2` in `src/simulation/presets.jl`; `NonlinearLateralViscosity`, `PastLaplacianWeights` in `src/numerics/viscosity.jl`; wall schemes in `src/bcs/walls.jl`; `V1FrontPressure`, `ZeroExteriorFrontPressure` in `src/bcs/open_ocean.jl`; convection schemes in `src/physics/convection.jl`
- **Docs:** `docs/src/API_published.md`, `docs/src/bcs/walls.md`, `docs/src/bcs/front_pressure.md`

## Summary

Reading the reference codes and rerunning the published setups found errors, code–paper mismatches and undocumented choices in LADDIE v1 (Python, Lambert et al. 2023) and v2 (Fortran, Lambert et al. 2026, Jesse et al. 2026).
Where code and paper disagree, the reproduction aliases follow the code, and `docs/src/API_published.md` lists the differences.
Each finding that changes results is a selectable option in Laddie.jl, so a published run can be rebuilt as it was run, not as it was described.
Modelling choices that merely differ between v1, v2 and Laddie.jl are not listed here.

## Evidence

| # | code | problem | confidence | affects published results |
|---|---|---|---|---|
| V1-1 | v1 | `dx` set before coarsening, never rescaled | confirmed | yes: Lambert 2026 ASE v1 run; maybe Lambert 2023 FRIS |
| V1-2 | v1 (2022) | sign error in `ent2` | confirmed, fixed upstream (`ecdd01c`) | no |
| V1-3 | v1 | wall `slip` one step stronger in the viscosity than labelled and than in the advection | confirmed | yes: published `slip = 1` is a no-slip viscous wall |
| P-1 | v1 + v2 | config parameters differ from the papers' tables (f for ASE; A_h, K_h for most v2 runs) | confirmed where configs are shipped | yes |
| B-1 | v1 + v2 | convection undocumented in all three papers; three schemes in v1, only a buoyancy floor in v2 | confirmed | yes, most under warm, fresh forcing |
| B-2 | v1 + v2 | maximum layer thickness arbitrary (v2: 1500 m) or absent (v1 since 2022-10), undocumented | confirmed | only where it binds |
| V2-1 | v2 | lateral viscosity is shear-dependent (Smagorinsky-type); the papers state a constant A_h | confirmed | yes: every v2 run |
| V2-2 | v2 | Robert–Asselin filter in `integrate_lfra` drops `+ now` | likely bug | no (`lfra` unused in published runs) |
| V2-3 | v2 | latitude-dependent Coriolis computed and written, never used | confirmed | runs with `'realistic'` Coriolis |
| V2-4 | v2 | ice-front PGF comment overstates what is dropped | confirmed (comment only) | no |
| V2-6 | v2 | subglacial discharge on in the MISMIP+ test config, not in the paper | open | unknown |

### V1-1: grid spacing set before coarsening

v1 `geometry.py` reads `dx` from the input file, then coarsens without updating it.
The Lambert 2026 ASE v1 run reads a 0.5 km file with `coarsen = 2`: it runs on 1 km cells with dx = 500 m.
The fingerprint is the log line "resolution 0.5 km", which v1 computes after `add_border` from the solver's own `dx`.

| ASE v1, Laddie.jl against the stored v1 output | Δ mean melt | correlation |
|---|---|---|
| dx = 500 m on 1 km cells (`SimulationASEv1`) | −0.06 % | 0.999 |
| true 1 km (`SimulationASEv1Theoretical`) | +9 % | 0.85 |

So the "1 km" v1 run of the v1-vs-v2 comparison is not the setup the paper describes.
Lambert 2023 FRIS (coarsened 2×2 to 1 km) is affected if the coarsening was done in code; its output cannot tell.

### V1-2: sign error in `ent2` (2022 Crosson–Dotson code)

The 2022 code writes `(minD − D0)/2dt − convD + melt + (entr − detr)` instead of `(minD − D0)/2dt − (convD + melt + entr − detr)`.
Run literally in Laddie.jl, the published Crosson–Dotson setup blows up at day 1.17; the corrected `ent2` alone keeps it stable.
The published output therefore came from a working copy that already had the fix, which the 0.4 % match of unchanged Laddie.jl supports.

### V1-3: wall slip off by one in the viscosity

Lambert 2023 describes NEMO's partial slip, 0 (free) to 2 (no slip), and uses 1.
v1's viscous stencil already sees the zero velocity stored behind the wall and then adds `slip` as extra drag, so the wall flux is −(1 + slip)·D·U/Δ².
The momentum advection uses the ghost (1 − slip)·u as labelled, so the two terms disagree.
Laddie.jl uses NEMO's convention throughout and reproduces v1 with `NoSlipAtGL`, `NoSlipAtLand` and `V1WallAdvection`; see `wall-slip-convention.md`.

### P-1: parameters in papers and shipped configs

Lambert 2026 (Table 1 is presented as the default set; the experiment sections never mention A_h or K_h):

| parameter | paper | config | status |
|---|---|---|---|
| f, ASE (v1 and v2) | −1.34e−4 | −1.37e−4 | differs (2 %) |
| A_h | 1.0 | ASE 1.0; ISOMIP+, MISOMIP+, PIG, 12 resolution runs 0.1 | differs (10×) except ASE |
| K_h | 4.0 | ASE 4.0; ISOMIP+, MISOMIP+, resolution runs 1.0; PIG 0.1 | differs (4×, 40×) except ASE |
| μ, H_min | 2.5, 1.0 | 2.5, 1.0 | same |
| v1 ASE: A_h, K_h, dt, μ, minD, u_tide | not stated | 20, 4, 30 s, 2.5, 1.0, 0.01 | paper silent |

Jesse 2026 (only the MISMIP+ test config ships): f and A_h match Table A1; K_h is 100 against 10.
Lambert 2023: no config of a published run ships; the four shipped v1 configs all use μ = 2.5, not Table 1's 0.5.
In v2 the "A_h" of a config is the dimensionless coefficient of the shear-dependent closure (V2-1), not a viscosity.
`ParamsASEv1` follows the config, with a docstring warning.

### B-1: convection, undocumented

None of the three papers describes what happens when the layer is denser than the ambient below it.

| v1 `convop` | behaviour | Laddie.jl |
|---|---|---|
| 0 | buoyancy floor on δρ, T and S untouched | `ClampDensityConvection` |
| 1 (all shipped configs) | instant reset to ambient T and S | `ResetToAmbientConvection` |
| 2 (marked experimental) | relaxation of T, S to ambient over `convtime` in unstable cells | `RelaxToAmbientConvection` (default, τ = 1 h) |

v2 has only the floor (`laddie_buoyancy_minimum = 5e-3`, with a `TODO expand with convection scheme`).
So v1 → v2 went from reset back to the floor, undocumented.
Under a warm, freshened ambient (pan-Antarctic, Mathiot NEMO warming on J20) the floor acts on 50–95 % of shelf cells and lowers melt where it should rise; reset and relaxation restore the expected response (George VI ΔM −7 with the floor against a target of +3).
v2's warm-scenario melt response may therefore be too low wherever the ambient turns lighter than the plume (our inference, not tested on v2).

### B-2: maximum layer thickness, undocumented

v1 had `maxD = 3000` m until 2022-10, then nothing; v2 uses 1500 m in every shipped config, enforced by reducing entrainment.
Neither is tied to the water column, and no paper mentions an upper bound.
Laddie.jl's options and current default are in `deadends/relative-thickness-cap.md` and `preventive-thickness-cap.md`.

### V2-1: shear-dependent lateral viscosity

The papers give ∇·(A_h H ∇u) with A_h in m² s⁻¹; v2's `laddie_velocity.f90` uses, at every interior edge, A_h = (C/100)·w·‖u_j − u_i‖ (w the edge width).
That is Smagorinsky with C_s = √(C/100) (C = 10 → C_s ≈ 0.32), and C is dimensionless.
Warm ISOMIP+, 2 days, C = 10 in Laddie.jl: effective A_h median 0.02, p95 0.17, max 9.1 m² s⁻¹, against "10 m² s⁻¹" in Jesse 2026.
The same loop treats walls three ways: the mesh border with C as a constant viscosity (C then has a second unit), grounded neighbours as zero-velocity cells (a stress quadratic in u, slip factor 1 in NEMO's convention), the ocean as zero gradient.
Part of the v1-vs-v2 differences in Lambert 2026 (v2 speeds +10–20 %, sharper plumes) reflects this unmentioned change of closure.
Laddie.jl has both closures, `PrescribedLateralViscosity` and `NonlinearLateralViscosity` (now the default).
The wall treatment does not explain the residual against v2 (20-day runs against the stored v2 output, mean melt and correlation): across the three wall variants tried, ASE v2 stays at +4.8 to +5.4 % (correlation 0.906–0.918) and ISOMIP+ v2 at +18.1 to +18.2 % (0.932–0.933).

### V2-2 to V2-6

- V2-2: `integrate_lfra` sets `now = ν/2·(nm1 + np1 − 2 now)` instead of adding it to `now`. Not used for any published run (production is FB-RK3).
- V2-3: with `choice_laddie_coriolis = 'realistic'`, `f_coriolis` is computed and written, but the momentum kernel reads the uniform parameter; such runs are on an f-plane.
- V2-4: at calving-front triangles the comment says dH/dx and dδρ/dx are dropped; only the H term is. Grounding-line triangles never reach that branch despite the condition. The truncation itself is a genuine v1/v2 choice: `V1FrontPressure` / `ZeroExteriorFrontPressure`.
- V2-6: the MISMIP+ test config sets idealised subglacial discharge (72 m³ s⁻¹); Jesse 2026 never mentions it. Laddie.jl has no subglacial discharge, so a comparison would carry that residual if the published runs had it.

## Parts that were needed

Found in Laddie.jl by the same comparisons:

- Mask preprocessing treated ice-free bedrock as ocean: nunataks (up to +2411 m on Crosson–Dotson) acted as open-ocean sinks mid-cavity. Ice-free bedrock is now land.
- The Laplacian lagged the field but weighted it with the present thickness; v1 lags both. Negligible on Crosson–Dotson (max |ΔD| 1.4 m, max |Δmelt| 0.2 m/yr); selectable as `PastLaplacianWeights()`.

## Caveats

- The shipped v1 code is the 2025-08 HEAD, not necessarily the revision of each run; V1-1 rests on a log fingerprint that matches it.
- Paper statements were checked against the full manuscripts; v2 was read, not run (no Fortran run in this comparison).
- V2-2 and V2-6 are not confirmed.
