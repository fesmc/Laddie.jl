# Active cells

The kernels of a step run over the cropped rectangle of the domain (see
[Domain cropping](@ref)). On pan-Antarctic grids most of that rectangle is land or open
ocean, which the masks switch off but the kernels still visit. With an
[`ActiveCells`](@ref) map, they visit only the active cells and the cells next to them,
from a list of indices built once from the masks.

## Choosing the cells

`Model(grid; cells)` takes one of three [`AbstractCells`](@ref):

| `cells` | the kernels visit |
|---|---|
| [`AutoCells`](@ref)`(; max_fraction = 0.3)` (default) | the map if it holds at most `max_fraction` of the rectangle, else the whole rectangle |
| [`ActiveCells`](@ref)`(; rings = 1)` | the active cells (`tmask`) and `rings` rings of their neighbours |
| [`DenseCells`](@ref)`()` | the whole rectangle |

```jldoctest
julia> using Laddie

julia> build_isomip(; nx = 20, ny = 10).model.cells   # 144 of 264 cells: dense
DenseCells()

julia> build_isomip(; nx = 20, ny = 10, cells = ActiveCells()).model.cells
ActiveCells(144 cells, rings = 1)
```

[`with_cells`](@ref) sets the cells of an existing model or simulation from its current
masks, e.g. after its geometry changed: `sim = with_cells(sim)`.

## What a map changes

- **Nothing in the results.** Every kernel writes only its own cell, and what a cell of the
  map reads is written on the map. A mapped run is bit-identical to a dense one: the state
  and the melt everywhere, every other field on the map. ForwardDiff gives the same
  gradient.
- **Cells outside the map are never written.** They keep the values they held when the map
  was set, as the masks make a dense run keep them. The one exception is `drho` under
  [`ClampDensityConvection`](@ref), which a dense run clamps everywhere; nothing reads it
  there.
- **Reactant runs dense.** A list of indices cannot be raised to XLA operations, so
  [`to_backend`](@ref) on a [`ReactantBackend`](@ref) switches a model to
  [`DenseCells`](@ref) (see [Reactant backend](@ref)).
- **Memory is unchanged.** The arrays keep the size of the rectangle; the map adds two
  lists of `Int32` pairs.

## When it pays

A mapped kernel costs more per cell than a dense one: it loads its indices, and its
neighbours are not contiguous. So the map pays when it holds a small share of the
rectangle, and on large grids. On small grids, a GPU step is set by the cost of
launching its kernels (about 6 µs each), whatever the number of cells.

Time per step with `cells = DenseCells()` against `ActiveCells()`, from the same state:

| domain | cells | in the map | dense | mapped | speed-up |
|---|---|---|---|---|---|
| pan-Antarctic, 2 km, 19 CPU threads | 2590 × 2193 | 6.8 % | 65 ms | 19 ms | 3.5× |
| ASE v2, 19 CPU threads | 241 × 501 | 24.8 % | 6.8 ms | 6.1 ms | 1.1× |
| pan-Antarctic, 4 km, A40 (Float32) | 1299 × 1100 | 7.3 % | 3.43 ms | 0.52 ms | 6.6× |
| FRIS v1, A40 (Float32) | 1017 × 932 | 45.9 % | 1.98 ms | 1.25 ms | 1.6× |
| ASE v2, A40 (Float32) | 241 × 501 | 24.8 % | 0.34 ms | 0.34 ms | 1.0× |
| ISOMIP+ v2, A40 (Float32) | 167 × 43 | 60.5 % | 0.32 ms | 0.34 ms | 0.96× |
