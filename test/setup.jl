using Laddie
using Test
using KernelAbstractions
using Aqua
using ExplicitImports
using JLD2
using TOML
using ForwardDiff
import CUDA

# Shared setup for every test file: precision, GPU detection, fake forcing types and
# test helpers.  runtests.jl includes it before each test file, in that file's own
# module.  To run single areas, pass their names to runtests.jl (see there); to work
# in a REPL, include this file followed by that area's file, from the package root:
#
#     julia --project=test -e 'include("test/setup.jl"); include("test/forcing.jl")'

FT = Float64

# The schemes that were defaults before 2026-11-23, for the tests whose numbers were
# measured under them.
const OLD_DEFAULT_SCHEMES = (; melting = FixedGamTMelting(1.8e-4), equation_of_state = LinearEOS(),
                             max_layer_thickness = NoMaxLayerThickness(),
                             lateral_viscosity = PrescribedLateralViscosity(),
                             momentum_advection = CentredMomentumAdvection())

# Detect GPU: use CUDABackend if a functional CUDA device is present.
const gpu_backend = CUDA.functional() ? CUDA.CUDABackend() : nothing

# Fake forcing types for the property-forwarding collision guard tests
# (type definitions must live at top level, not inside a @testset).
struct CollidingForcing <: Laddie.AbstractOceanForcing
    Tz::Vector{Float64}
    Sz::Vector{Float64}
    z::Vector{Float64}
    dz::Float64
    z0::Float64
    melt::Float64   # collides with Cache.melt
end

struct ReservedNameForcing <: Laddie.AbstractOceanForcing
    Tz::Vector{Float64}
    Sz::Vector{Float64}
    z::Vector{Float64}
    dz::Float64
    z0::Float64
    nx::Int         # collides with the reserved Model property `nx`
end

struct CollidingIceForcing <: Laddie.AbstractIceForcing
    T_ice_farfield::Matrix{Float64}
    Tz::Vector{Float64}   # collides with the ocean forcing's profile
    CollidingIceForcing(T) = new(T, Float64[])
end

# Wall-face indicators of the whole wall mask (land ∪ grounded ice), built with
# the same stencil as the model's grounding-line (gl??) and land (lnd??) ones,
# which partition it.  The model itself only keeps the partition.
function wall_faces(g)
    grd = g.grd
    o = one(eltype(grd))
    xm1, xp1, ym1, yp1 = Laddie.xm1, Laddie.xp1, Laddie.ym1, Laddie.yp1
    (grdNu = o .- ym1((o .- grd) .* (o .- xm1(grd))),
     grdSu = o .- yp1((o .- grd) .* (o .- xm1(grd))),
     grdEv = o .- xm1((o .- grd) .* (o .- ym1(grd))),
     grdWv = o .- xp1((o .- grd) .* (o .- ym1(grd))))
end

# Forward-mode AD (autodiff.jl, autodiff_schemes.jl).
# Mean melt rate after a short ISOMIP+ run, as a function of three parameters that act
# through different kernels: bottom drag (momentum), γ_T (melt) and the entrainment
# coefficient.  The model is built at the element type of `x`, so `Dual` inputs
# propagate through the grid, the state and the parameters alike.
function ad_melt(x; time_stepper = FixedTimeStepper(), output = OutputConfig(), kinks = ExactKinks(),
                 schemes = (;), isomipcond = :warm, supercooling = 0.0, cells = AutoCells())
    T = eltype(x)
    params = Params(; FT = T, C_d = x[1], melting = FixedGamTMelting(x[2]),
                    entrainment = GasparEntrainment(x[3]), kinks, schemes...)
    sim = build_isomip(CPU(); FT = T, nx = 20, ny = 10, isomipcond, params,
                       time_stepper, output, cells)
    iszero(supercooling) || supercool!(sim.model, T(supercooling))
    run!(sim; days = 2.0, verbose = false)
    return sim.model.melt
end
ad_melt_loss(x; kw...) = (melt = ad_melt(x; kw...); sum(melt) / length(melt))

# Every AD test differentiates with this one tag, so all its runs share a single
# `Dual` type and the kernels compile once.
const AD_X0 = [2.5e-3, 1.8e-4, 2.5]
const AD_CFG = ForwardDiff.GradientConfig(nothing, AD_X0, ForwardDiff.Chunk{3}(),
                                          ForwardDiff.Tag(ad_melt_loss, Float64))
ad_gradient(f) = ForwardDiff.gradient(f, AD_X0, AD_CFG, Val(false))

# The readable reference equation terms the fused kernels are checked against.
include("equation_terms.jl")
