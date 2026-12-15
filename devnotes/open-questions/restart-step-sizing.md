# Volume corrections sized for a 2Δt step

- **Type:** open question
- **Status:** unchanged since v1
- **Code:** `step_entrainment!` and `_net_entrainment_kernel!` in `src/physics/entrainment.jl` (`FT(2) * dt`)

## Question

`ent2` (the H_min top-up) and `detr_cap` (the cap detrainment) are sized to reach their target over a leapfrog step of 2Δt.
In a restart step (the first step and every dt change under `AdaptiveDt`) the step spans only Δt.
They then remove or add only half the excess, and the corrective clamp does the rest.
Should they take the actual step length?

## What we know

- Under the flux tracer form, the clamp is coherent (the clipped volume leaves with its own tracer), so the remainder no longer corrupts T and S.
- This was first suspected for a NaN at iteration 10 (pan-Antarctic 1 km, flux form, 0.8 cap). The NaN went away with the coherent clamp, so the sizing was not shown to matter.
- It is a v1 convention (`_dHdt` in `src/numerics/leapfrog.jl`).
  dH/dt is taken over 2Δt in a restart step too, so that step sees half the thickness tendency.
  Dividing by the true step length is not a free fix: the ISOMIP+ spin-up is sensitive to that one step, and the 1-day LADDIE v1 verification then fails (max |ΔH| 3 → 35 m, mean melt −3 %).
- Since 2026-11-19 a restart from a file at the same dt continues the leapfrog exactly, with no restart step (`init_from_restart!`). Restart steps remain at the first step, at dt changes under `AdaptiveTimeStepper`, after a refined restart, and after a restart at another dt under `FixedTimeStepper`.
- `AdaptiveDt` restarts the leapfrog at every dt change. Splitting a run into many short `run!` calls also adds restarts: +41 % mean melt in one 1 km test.

## Candidate explanations

The volume clamp still fires in every restart step, which is extra work at best. With the advective form it is a real tracer error.

## Next test

Pass the actual step length and check the Python-v1 verification. If that moves, apply the change only under `FluxTracerForm`.
Count clamp activations per restart step on a pan-Antarctic run, before and after.
