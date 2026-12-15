"""
Abstract supertype for the treatment of convective instability: cells where the
layer is denser than the ambient water beneath it, i.e. where the reduced density
contrast `δρ` falls below zero.  Pass a concrete instance as
`Params(; convection = ...)`: [`RelaxToAmbientConvection`](@ref) (the default),
[`ResetToAmbientConvection`](@ref) or [`ClampDensityConvection`](@ref).

No LADDIE paper describes a convection closure: `ResetToAmbientConvection` and
`RelaxToAmbientConvection` follow the LADDIE v1 code ([Lambert et al. 2023](@cite lambert_modelling_2023)),
`ClampDensityConvection` the buoyancy floor of the LADDIE v2 code
([Lambert et al. 2026](@cite lambert_one-layer_2026)).
"""
abstract type AbstractConvection end

"""
$(TYPEDEF)

Handle convective instability (`δρ < 0`) by clamping the density contrast to a
minimum positive value, `d_rho_min / Params.rho0_seawater`, so the plume remains lighter
than ambient.  T and S are left unchanged.  This is the buoyancy floor of LADDIE v2,
`max(drho_amb, buoyancy_min/rho_sw)` with `buoyancy_min = 5e-3`.

Select via `Params(; convection = ClampDensityConvection(0.005))`.

# Fields
$(TYPEDFIELDS)
"""
@kwdef struct ClampDensityConvection{FT} <: AbstractConvection
    "minimum density contrast `ρ_a − ρ` (kg m⁻³, default `0.005`); divided by `Params.rho0_seawater` to compare with `δρ`"
    d_rho_min::FT = 0.005
end

"""
$(TYPEDEF)

Handle convective instability by instantly resetting T and S to their ambient values
wherever the contrast falls below `d_rho_min / Params.rho0_seawater`, with S lowered by
`d_rho_min / (rho0_seawater β)`, with `β` the haline coefficient of the equation of state, so
that the reset cell has exactly that contrast.

Select via `Params(; convection = ResetToAmbientConvection(0.005))`.

# Fields
$(TYPEDFIELDS)
"""
@kwdef struct ResetToAmbientConvection{FT} <: AbstractConvection
    "threshold density contrast `ρ_a − ρ` that triggers the reset (kg m⁻³, default `0.005`); divided by `Params.rho0_seawater` to compare with `δρ`"
    d_rho_min::FT = 0.005
end

"""
$(TYPEDEF)

Handle convective instability by relaxing T and S of unstable cells toward
ambient values over a prescribed timescale (applied implicitly in the tracer
time step as the sink `−(q − q_a) conv2`, `conv2 = [δρ < 0] H/convection_time`. The default;
a continuous alternative to [`ResetToAmbientConvection`](@ref).

Select via `Params(; convection = RelaxToAmbientConvection(3600.0))` (the default).

# Fields
$(TYPEDFIELDS)
"""
@kwdef struct RelaxToAmbientConvection{FT} <: AbstractConvection
    "relaxation timescale (s, default `3600`)"
    convection_time::FT = 3600.0
end

# ============================================================================
# `convection!` and its kernels
# ============================================================================

"""
$(TYPEDSIGNATURES)

Flag convectively unstable cells and clamp `δρ` to a minimum positive value
so the plume remains lighter than ambient.

Applies in gap cells too, as LADDIE v2's floor does over its whole active domain.
"""
function convection!(m, cs::ClampDensityConvection)
    thr = cs.d_rho_min / m.rho0_seawater
    launch!(_clamp_density_kernel!, m.cells, m.convective_instability, m.drho, thr, m.params.kinks)
    return nothing
end

# The convection schemes are pointwise, and run as kernels rather than broadcasts so
# that they are threaded on the CPU: they run twice per step (see
# `apply_robert_asselin_filter!`).  Each reads the `drho` of the current T/S.
@kernel function _clamp_density_kernel!(convective_instability, drho, thr, kinks, cells)
    thr = _val(thr)
    I = @index(Global, NTuple)
    i, j = _cell(cells, I)
    FT = typeof(thr)
    @inbounds begin
        d = drho[i, j]
        convective_instability[i, j] = ifelse(d < 0, one(FT), zero(FT))
        drho[i, j] = smooth_max(kinks, d, thr, kink_width(kinks, :drho))
    end
end

"""
$(TYPEDSIGNATURES)

Flag convectively unstable cells, then instantly reset their T/S to ambient
values so the density remains stable.

Restricted to ice-covered cells (`imask`): in a gap, ambient is surface water and the reset would
rebuild the sink [`ConnectedGapsBC`](@ref) removes (see [Convection](@ref)).
"""
function convection!(m, cs::ResetToAmbientConvection)
    thr = cs.d_rho_min / m.rho0_seawater
    eos = eos_coefficients(m)
    S_adj = cs.d_rho_min / (m.rho0_seawater * eos.beta)
    launch!(
        _reset_to_ambient_kernel!,
        m.cells,
        m.convective_instability,
        m.T.present,
        m.S.present,
        m.drho,
        m.Ta,
        m.Sa,
        m.tmask,
        m.imask,
        m.z_draft,
        m.H.present,
        thr,
        S_adj,
        eos,
    )
    return nothing
end

# Reset T/S of unstable ice-covered cells to ambient, and refresh `drho` there with
# the expression of `_density_kernel!` (elsewhere T/S are unchanged, so is `drho`).
@kernel function _reset_to_ambient_kernel!(
    convective_instability,
    T,
    S,
    drho,
    @Const(Ta),
    @Const(Sa),
    @Const(tmask),
    @Const(imask),
    @Const(z_draft),
    @Const(H),
    thr,
    S_adj,
    eos,
    cells,
)
    thr, S_adj, eos = _val(thr), _val(S_adj), _val(eos)
    I = @index(Global, NTuple)
    i, j = _cell(cells, I)
    FT = typeof(thr)
    @inbounds begin
        d = drho[i, j]
        ice = imask[i, j] > 0
        convective_instability[i, j] = ifelse((d < 0) & ice, one(FT), zero(FT))
        reset = (d < thr) & ice
        T_new = ifelse(reset, Ta[i, j], T[i, j])
        S_new = ifelse(reset, Sa[i, j] - S_adj, S[i, j])
        drho_reset =
            _drho(Sa[i, j], S_new, Ta[i, j], T_new, _layer_depth(z_draft[i, j], H[i, j]), eos) * tmask[i, j]
        T[i, j] = T_new
        S[i, j] = S_new
        drho[i, j] = ifelse(reset, drho_reset, d)
    end
end

"""
$(TYPEDSIGNATURES)

Flag convectively unstable cells; relaxation is applied implicitly during the
tracer time step via `conv2`.

Restricted to ice-covered cells (`imask`), as [`ResetToAmbientConvection`](@ref).
"""
function convection!(m, ::RelaxToAmbientConvection)
    launch!(_flag_unstable_ice_kernel!, m.cells, m.convective_instability, m.drho, m.imask)
end

@kernel function _flag_unstable_ice_kernel!(convective_instability, @Const(drho), @Const(imask), cells)
    I = @index(Global, NTuple)
    i, j = _cell(cells, I)
    FT = eltype(convective_instability)
    @inbounds convective_instability[i, j] =
        ifelse((drho[i, j] < 0) & (imask[i, j] > 0), one(FT), zero(FT))
end

convection!(m) = convection!(m, m.convection)
