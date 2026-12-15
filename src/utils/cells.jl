# ============================================================================
# The cells the kernels visit
# ============================================================================

# The cells a kernel visits are its last argument.  A kernel takes its index as
# `I = @index(Global, NTuple); i, j = _cell(cells, I)`, two statements because
# KernelAbstractions' CPU backend rewrites `@index` only as a statement of its own.

"""
Abstract type of the choice of cells the kernels visit: [`DenseCells`](@ref),
[`ActiveCells`](@ref), or [`AutoCells`](@ref) (the default), selected via
`Model(grid; cells = …)`.
"""
abstract type AbstractCells end

"""
    DenseCells()

Launch every kernel over the whole cropped rectangle; inactive cells are masked. The choice
for mostly active domains, and what every model runs on Reactant.
Select via `Model(grid; cells = DenseCells())`.
"""
struct DenseCells <: AbstractCells end
@inline _cell(::DenseCells, I) = I

# The built map holds the active cells as lists of `(i, j)` (`Int32`, column-major
# order, so runs along x stay contiguous): the cells of `tmask` and `rings` rings of
# their neighbours.  A kernel writes only its own cell, and the dense kernels write
# something a cell of the map reads only on the active cells and the faces and front
# cells next to them, so one ring keeps every array bit-identical on the map.  Cells
# outside the map are never written: they keep what they held when the map was set
# (`ClampDensityConvection` clamps `drho` there in a dense run; nothing reads it).  A
# kernel is launched 1D over a list and reads its cell from it.  `interior` holds the
# cells of `full` off the border ring, offset by −1 as `launch_interior!` expects.
# Native backends only: a gathered index cannot be raised by Reactant (`to_backend` on
# a `ReactantBackend` goes back to `DenseCells`).  `full` and `interior` are `nothing`
# until `Model` builds the map from its masks.
"""
    ActiveCells(; rings = 1)

Launch kernels only over the active cells and `rings` rings of their neighbours, read from a
list of cell indices, on the CPU and on GPUs (Reactant runs dense). Bit-identical to
[`DenseCells`](@ref) on these cells, and for the state and the melt everywhere. The choice for
crops that are mostly inactive, such as pan-Antarctic ones.
Select via `Model(grid; cells = ActiveCells())`.
"""
struct ActiveCells{V<:Union{Nothing,AbstractVector{NTuple{2,Int32}}}} <: AbstractCells
    "rings of neighbours around the active cells"
    rings::Int
    "the cells of `launch!`, `(i, j)`"
    full::V
    "the cells of `launch_interior!`, `(i − 1, j − 1)`"
    interior::V
end
function ActiveCells(; rings::Integer = 1)
    rings >= 0 || throw(ArgumentError("ActiveCells needs rings ≥ 0, got $rings"))
    return ActiveCells(Int(rings), nothing, nothing)
end
@inline _cell(cells::AbstractVector, I) = @inbounds cells[I[1]]

# The `ActiveCells` of `tmask` with `rings` rings, built.
function _active_cells(tmask::AbstractMatrix, rings::Int)
    near = Array(tmask) .!= 0
    for _ in 1:rings
        near = near .| xm1(near) .| xp1(near)
        near = near .| ym1(near) .| yp1(near)
    end
    Nx, Ny = size(near)
    full = [(Int32(I[1]), Int32(I[2])) for I in findall(near)]
    interior = [(i - Int32(1), j - Int32(1)) for (i, j) in full if 1 < i < Nx && 1 < j < Ny]
    return ActiveCells(rings, full, interior)
end

# The 1-ring map against the dense rectangle, at 2 km pan-Antarctic (7.3 % of the
# cells, spike of 2026-12-14): a mapped step costs per cell ~2.7× a dense one on 19 CPU
# threads (5.1× faster) and ~1.85× on an H100 (7.4× faster), so the map breaks even near
# 37 % (CPU) and 54 % (GPU) of the cells.  0.3 keeps it where it gains on both.
"""
    AutoCells(; max_fraction = 0.3)

The default: [`ActiveCells`](@ref)`()` when its cells are at most `max_fraction` of the cropped
rectangle, [`DenseCells`](@ref)`()` otherwise. Decided once, when `Model` builds the masks;
pass `cells` to `Model` to choose yourself.
"""
struct AutoCells <: AbstractCells
    "largest share of the rectangle for which the map is used"
    max_fraction::Float64
end
AutoCells(; max_fraction = 0.3) = AutoCells(Float64(max_fraction))

# The cells a model with masks `tmask` visits, built.
_resolve_cells(cells::DenseCells, tmask) = cells
_resolve_cells(cells::ActiveCells, tmask) = _active_cells(tmask, cells.rings)
function _resolve_cells(cells::AutoCells, tmask)
    active = _active_cells(tmask, 1)
    return length(active.full) <= cells.max_fraction * length(tmask) ? active : DenseCells()
end

Base.show(io::IO, c::ActiveCells{Nothing}) = print(io, "ActiveCells(rings = ", c.rings, ")")
Base.show(io::IO, c::ActiveCells) = print(io, "ActiveCells(", length(c.full), " cells, rings = ", c.rings, ")")
