include(joinpath(pwd(), "scripts", "intro.jl"))
using Printf, Statistics

# =============================================================================
# Where RelaxedFrazilIce forms frazil, against the basal freezing of the same run without it
# =============================================================================
# Last output slice of two pan-Antarctic 2 km runs of laddie-perbasin (`ensemble-run.jl`,
# BedMachine v4, -sgmax, -clean) that differ only by FRAZIL. Speed √(U² + V² + u_tide²)
# stands in for u★ (not in the output). The water column is the grid's: draft minus the
# deepest 500 m subcell bed, as the layer caps read it.
#
#   cd laddie-perbasin
#   BEDMACHINE=4 julia --project=. <Laddie>/devnotes/deadends/frazil-ice/frazil-where.jl FRAZIL_RUNDIR CONTROL_RUNDIR

const FRZ, CTL = ARGS[1], ARGS[2]
const DX = 2000.0
const U_TIDE = 0.01
gt(v) = sum(v) * DX^2 * 1e3 / 1e12          # m/yr freshwater summed over cells → Gt/yr

grid = panais_grid(DX; backend = CPU(), FT = Float32, subgrid = true, clean = true)
g = panais_bedmachine(DX)
REGIONS = sort(collect(keys(domains)))
basin_full = basin_map(ring_coords(g.x), ring_coords(g.y), grid_mask(g), REGIONS)
r, c = grid.crop
inner(A) = A[2:(end-1), 2:(end-1)]
basin = inner(basin_full[r, c])
wc = Float64.(inner(Array(grid.z_draft) .- Array(grid.z_bed)))

function load(rundir)
    NCDataset(joinpath(rundir, "output.nc"), "r") do ds
        k = length(ds["time"])
        f(n) = Float64.(nomissing(ds[n][:, :, k], NaN))
        (; melt = f("melt"), H = f("H"), U = f("Ut"), V = f("Vt"), sc = f("supercooling"),
           frazil = haskey(ds, "frazil") ? f("frazil") : nothing, day = ds["time"][k], mask = Int.(ds["mask"][:, :]))
    end
end
F, C = load(FRZ), load(CTL)
size(F.H) == size(wc) == size(basin) || error("output $(size(F.H)) ≠ grid interior $(size(wc))")
shelf = (F.mask .== 3) .& isfinite.(F.H) .& isfinite.(C.H)
speed(X) = sqrt.(X.U .^ 2 .+ X.V .^ 2 .+ U_TIDE^2)
sF, sC = speed(F), speed(C)
frz = ifelse.(shelf, F.frazil, 0.0)
refF = ifelse.(shelf .& (F.melt .< 0), -F.melt, 0.0)   # basal freezing (m/yr)
refC = ifelse.(shelf .& (C.melt .< 0), -C.melt, 0.0)
meltpos(X) = ifelse.(shelf .& (X.melt .> 0), X.melt, 0.0)
println(@sprintf("day %.0f / %.0f, %d shelf cells", F.day, C.day, count(shelf)))

println("\n== Totals (Gt/yr)")
println(@sprintf("frazil run: frazil %.1f, basal freezing %.1f, melt %.1f | control: basal freezing %.1f, melt %.1f",
                 gt(frz), gt(refF), gt(meltpos(F)), gt(refC), gt(meltpos(C))))
println(@sprintf("melt − basal freezing: control %.1f, frazil run %.1f; minus frazil too: %.1f",
                 gt(meltpos(C)) - gt(refC), gt(meltpos(F)) - gt(refF), gt(meltpos(F)) - gt(refF) - gt(frz)))

wq(x, w, p) = (i = sortperm(x); cw = cumsum(w[i]) ./ sum(w); x[i][searchsortedfirst(cw, p)])
function profile(name, w, H, s, sc)
    sel = shelf .& (w .> 0)
    q(v) = join((@sprintf("%7.3g", wq(v[sel], w[sel], p)) for p in (0.1, 0.5, 0.9)), " ")
    println(@sprintf("%-30s H %s | speed %s | T−Tf %s | H/wc %s", name, q(H), q(s), q(sc), q(H ./ wc)))
end
println("\n== Weighted 10/50/90 % quantiles of H (m), speed (m/s), T − Tf (K), H / water column")
profile("frazil-run frazil", frz, F.H, sF, F.sc)
profile("frazil-run basal freezing", refF, F.H, sF, F.sc)
profile("control basal freezing", refC, C.H, sC, C.sc)
profile("control supercooled area", Float64.(shelf .& (C.sc .< 0)), C.H, sC, C.sc)
profile("frazil-run supercooled area", Float64.(shelf .& (F.sc .< 0)), F.H, sF, F.sc)
profile("all shelf area (control)", Float64.(shelf), C.H, sC, C.sc)

println("\n== By H bin: share of frazil, of the frazil run's supercooled area, of the control's basal freezing")
edges = [0, 10, 25, 50, 100, 200, 400, 800, Inf]
for k in 1:(length(edges)-1)
    b = shelf .& (edges[k] .<= F.H .< edges[k+1])
    bc = shelf .& (edges[k] .<= C.H .< edges[k+1])
    println(@sprintf("H %4.0f–%-4.0f  frazil %5.1f %%  supercooled area %5.1f %%  control freezing %5.1f %%",
                     edges[k], edges[k+1], 100 * sum(frz[b]) / sum(frz),
                     100 * count(b .& (F.sc .< 0)) / count(shelf .& (F.sc .< 0)), 100 * sum(refC[bc]) / sum(refC)))
end

println("\n== By speed bin: share of frazil, of the control's basal freezing, of shelf area")
sedges = [0, 0.02, 0.05, 0.1, 0.2, Inf]
for k in 1:(length(sedges)-1)
    b = shelf .& (sedges[k] .<= sF .< sedges[k+1])
    bc = shelf .& (sedges[k] .<= sC .< sedges[k+1])
    println(@sprintf("speed %4.2f–%-4.2f  frazil %5.1f %%  control freezing %5.1f %%  shelf area %5.1f %%",
                     sedges[k], sedges[k+1], 100 * sum(frz[b]) / sum(frz), 100 * sum(refC[bc]) / sum(refC),
                     100 * count(b) / count(shelf)))
end

println("\n== Layer against water column")
for f in (0.5, 0.8, 1.0)
    b = shelf .& (F.H .>= f .* wc)
    println(@sprintf("H ≥ %.1f wc: %.1f %% of frazil on %.1f %% of shelf area; control: %.1f %% of its basal freezing",
                     f, 100 * sum(frz[b]) / sum(frz), 100 * count(b) / count(shelf),
                     100 * sum(refC[shelf .& (C.H .>= f .* wc)]) / sum(refC)))
end
for f in (1.0, 0.8)
    scaled = ifelse.(shelf .& (frz .> 0), frz .* min.(F.H, f .* wc) ./ F.H, 0.0)   # frazil ∝ H
    println(@sprintf("frazil with H limited to %.1f wc: %.1f Gt/yr", f, gt(scaled)))
end
capped = shelf .& (F.H .>= 9000)
println(@sprintf("cells with H ≥ 9000 m: %d (control %d), frazil %.1f Gt/yr, median water column %.0f m",
                 count(capped), count(shelf .& (C.H .>= 9000)), gt(frz[capped]), median(wc[capped])))

println("\n== Overlap with the control")
println(@sprintf("%.1f %% of frazil where the control freezes at the base (%.1f %% of shelf area)",
                 100 * sum(frz[shelf .& (C.melt .< 0)]) / sum(frz), 100 * count(shelf .& (C.melt .< 0)) / count(shelf)))
println(@sprintf("%.1f %% of frazil where the control is supercooled (%.1f %% of shelf area)",
                 100 * sum(frz[shelf .& (C.sc .< 0)]) / sum(frz), 100 * count(shelf .& (C.sc .< 0)) / count(shelf)))

println("\n== Per basin (Gt/yr): frazil | frazil-run basal freezing | control basal freezing | frazil-weighted median H, speed")
for (k, reg) in enumerate(REGIONS)
    b = shelf .& (basin .== k)
    (gt(frz[b]) < 0.5 && gt(refC[b]) < 0.5) && continue
    has = sum(frz[b]) > 0
    println(@sprintf("%-18s %7.1f %7.1f %7.1f   %6.0f m %6.3f m/s", reg, gt(frz[b]), gt(refF[b]), gt(refC[b]),
                     has ? wq(F.H[b], frz[b], 0.5) : NaN, has ? wq(sF[b], frz[b], 0.5) : NaN))
end
