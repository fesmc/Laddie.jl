# How much a water column measured along the draft normal would relax the layer cap.
#
# For each floating cell of BedMachine Antarctica (native 500 m, optionally block-averaged by
# `k`), with θ the draft slope and β the bed slope along the draft gradient:
#   ray from the draft along its normal to the bed:  H_n = H_w cos β / cos(θ − β)
#   cap on the vertical thickness H that H cos θ ≤ H_n allows:  H ≤ r H_w,  r = cos β / (cos θ cos(θ − β))
# Prints percentiles of θ and of r − 1, by distance to grounded ice and by water column.
#
# Run (any environment with NCDatasets):
#   julia --project=<env> slopes.jl <BedMachineAntarctica-v4.nc> [k = 1 2 4]

using NCDatasets: NCDataset
using Statistics: quantile

const FLOATING = 3
const GROUNDED = 2

function block_mean(a, ok, k)
    k == 1 && return ifelse.(ok, a, NaN32)
    n1, n2 = size(a) .÷ k
    b = fill(NaN32, n1, n2)
    for j in 1:n2, i in 1:n1
        s = 0.0f0
        c = 0
        for jj in (j - 1) * k .+ (1:k), ii in (i - 1) * k .+ (1:k)
            if ok[ii, jj]
                s += a[ii, jj]
                c += 1
            end
        end
        b[i, j] = ifelse(2c > k^2, s / c, NaN32)
    end
    return b
end

function grounded_distance(grounded, nmax)
    d = fill(typemax(Int16), size(grounded))
    d[grounded] .= 0
    for step in 1:nmax
        prev = copy(d)
        n1, n2 = size(d)
        for j in 2:n2-1, i in 2:n1-1
            if prev[i, j] > step && min(prev[i-1, j], prev[i+1, j], prev[i, j-1], prev[i, j+1]) == step - 1
                d[i, j] = step
            end
        end
    end
    return d
end

function diagnose(ice_base, bed, floating, dx)
    n1, n2 = size(ice_base)
    θ = fill(NaN, n1, n2)
    r = fill(NaN, n1, n2)
    Hw = fill(NaN, n1, n2)
    for j in 2:n2-1, i in 2:n1-1
        floating[i, j] || continue
        z = ice_base
        gx = (z[i+1, j] - z[i-1, j]) / 2dx
        gy = (z[i, j+1] - z[i, j-1]) / 2dx
        bx = (bed[i+1, j] - bed[i-1, j]) / 2dx
        by = (bed[i, j+1] - bed[i, j-1]) / 2dx
        all(isfinite, (gx, gy, bx, by)) || continue
        h = ice_base[i, j] - bed[i, j]
        h > 0 || continue
        s = hypot(gx, gy)
        tanβ = s > 0 ? (bx * gx + by * gy) / s : 0.0
        t = atan(s)
        β = atan(tanβ)
        θ[i, j] = rad2deg(t)
        r[i, j] = cos(β) / (cos(t) * cos(t - β))
        Hw[i, j] = h
    end
    return θ, r, Hw
end

pct(v, p) = isempty(v) ? NaN : quantile(v, p)

function report(θ, r, Hw, dist, dx)
    ok = isfinite.(r)
    subsets = [
        ("all floating", ok),
        ("next to grounded", ok .& (dist .<= 1)),
        ("≤ 2 km from grounded", ok .& (dist .<= max(1, round(Int, 2000 / dx)))),
        ("H_w < 50 m", ok .& (Hw .< 50)),
        ("H_w < 50 m, next to grounded", ok .& (Hw .< 50) .& (dist .<= 1)),
    ]
    println("dx = $(Int(dx)) m")
    println(rpad("subset", 30), lpad("cells", 9), "  θ p50/p90/p99 (°)", "      r−1 p50/p90/p99 (%)", "   r−1>5 %")
    for (name, m) in subsets
        t = θ[m]
        q = r[m] .- 1
        println(rpad(name, 30), lpad(count(m), 9), "  ",
            join((lpad(round(pct(t, p); digits = 1), 5) for p in (0.5, 0.9, 0.99)), " "), "     ",
            join((lpad(round(100pct(q, p); digits = 2), 6) for p in (0.5, 0.9, 0.99)), " "), "   ",
            lpad(round(100count(>(0.05), q) / max(1, length(q)); digits = 2), 6), " %")
    end
    println()
    return nothing
end

function main(path, ks)
    ds = NCDataset(path)
    mask = Array(ds["mask"].var[:, :])
    surface = Array{Float32}(ds["surface"][:, :])
    thickness = Array{Float32}(ds["thickness"][:, :])
    bed = Array{Float32}(ds["bed"][:, :])
    dx0 = abs(Float64(ds["x"][2] - ds["x"][1]))
    close(ds)
    ice = (mask .== FLOATING) .| (mask .== GROUNDED)
    ice_base = surface .- thickness
    for k in ks
        dx = k * dx0
        zb = block_mean(ice_base, ice, k)
        b = block_mean(bed, trues(size(bed)), k)
        floating = block_mean(Float32.(mask .== FLOATING), trues(size(mask)), k) .> 0.5
        grounded = block_mean(Float32.(mask .== GROUNDED), trues(size(mask)), k) .> 0.5
        dist = grounded_distance(grounded, max(1, round(Int, 2000 / dx)))
        θ, r, Hw = diagnose(zb, b, floating, dx)
        report(θ, r, Hw, dist, dx)
    end
    return nothing
end

main(ARGS[1], isempty(ARGS) || length(ARGS) == 1 ? (1, 2, 4) : parse.(Int, ARGS[2:end]))
