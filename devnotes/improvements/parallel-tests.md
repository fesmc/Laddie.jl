# Test suite: parallel files and fewer duplicates

**Type:** improvement
**Status:** default, 2026-12-15 (branch `test-suite`).
**Commits:** branch `test-suite`, off main ff81cf4.
**Code:** `test/runtests.jl` (ParallelTestRunner.jl), `test/setup.jl` (included before each file, holds the AD helpers),
`test/autodiff_schemes.jl` (split from `test/autodiff.jl`).

## Summary

`Pkg.test()` runs each file of `test/` in a worker process of its own (ParallelTestRunner.jl), longest first.
With 4 workers the suite takes 6.4 min instead of 18 min, with no coverage lost.
Its time is set by compilation, not by run time or by the number of `@test`s: every new scheme combination is a new `Model` type, and so a new compile.
Seven smoke testsets duplicated what other tests already compile and assert; they are gone.

## Evidence

Where the time goes, on the ISOMIP 20×10 test grid (4 threads, after the first build):

| | time |
|---|---|
| one simulated day | 0.1 s |
| a new scheme combination (new `Model` type) | ~3.5 s |
| a ForwardDiff case (`Dual` type, plus central differences) | 10–19 s |
| the first build of a process | 27 s |

Full suite on the login node (`--check-bounds=yes`, as `Pkg.test` sets it, GPU tests included):

| | tests | time |
|---|---|---|
| serial, one process with 4 threads | 3214 | 18m15 |
| 4 workers, first run (no duration history, poor packing) | 3194 | 7m48 |
| 4 workers, with history (each worker 357–365 s) | 3194 | 6m23 (7m03 with `Pkg.test` setup) |

Per file with 4 workers: `autodiff_schemes` 250 s, `boundary_conditions` 238 s, `parameterizations` 234 s, `autodiff` 142 s, `gpu` 129 s, `numerics` 123 s; all others under 80 s.
Each worker pays its own first compile (~30 s), so the sum over files grows from 18 to ~24 min.

Removed as duplicates (each scheme stays covered by the fused-kernel check in `test/numerics.jl`, an AD case or the EOS/convection comparison):
the ISOMIP warm and cold build tests (merged into the warm-versus-cold one), the TurbulentGamT, Holland, ClampDensity and RelaxToAmbient "build and short run" tests, the cold H ≥ H_min run, and three GPU testsets merged into one.

## Caveats

- The longest file bounds the suite: with many workers the floor is ~4 min.
  Split a file that grows well beyond the others (as `autodiff.jl` was, 4m30 in a worker).
- Each file runs in a sandbox module; `Laddie` is loaded into each worker's `Main` so that `show` prints its types unqualified, as `test/display.jl` expects.
- The gap science test ("meltwater crosses a gap", 77 s of run time) keeps the pre-2026-11-23 schemes and 20 days.
  Under the current defaults its contrast vanishes (downstream melt: sink 166, connected 157, no gap 157; full mélange cover 2.6 % off the connected gap).
  At 10 days the downstream collapse has not formed (connected/sink 1.29, the test asserts > 1.4).
