# The active cells map against the dense launches: a crop that is mostly inactive (a
# continent, four shelves, open ocean, gap cells), stepped dense and mapped.  Every
# array is bit-identical on the map; the state and the melt are bit-identical
# everywhere.

function _multishelf_model(; params = Params(), boundary = BoundaryConditions(), cells = AutoCells())
    Nx, Ny = 62, 48
    mask = zeros(Int, Nx, Ny)
    z_draft = zeros(Nx, Ny)
    cx, cy = 31.0, 24.0
    for j = 2:(Ny-1), i = 2:(Nx-1)
        r = hypot((i - cx) / 1.3, j - cy)
        θ = atan(j - cy, i - cx)
        width = cos(4θ) > 0.3 ? 5.0 + 2cos(4θ) : 0.0
        if r < 11
            mask[i, j] = 2
        elseif r < 11 + width
            mask[i, j] = 3
            z_draft[i, j] = -700 + 500 * (r - 11) / width
        elseif width > 0 && r < 13 + width && abs(θ) < 0.3
            mask[i, j] = 4
        end
    end
    mask[[1, end], :] .= 1
    mask[:, [1, end]] .= 1
    forcing = CavityForcing(ISOMIPForcing(:warm), PrescribedIceForcing())
    grid = Grid(mask, z_draft, 2000.0, 2000.0; domain_cropping = NoDomainCropping())
    return Model(grid; forcing, params, boundary, cells)
end

@testset "ActiveCells" begin
    tmask = zeros(6, 5)
    tmask[3, 3] = 1
    cells = Laddie._active_cells(tmask, 1)
    @test length(cells.full) == 9
    @test (Int32(2), Int32(2)) in cells.full && (Int32(4), Int32(4)) in cells.full
    @test cells.interior == [(i - Int32(1), j - Int32(1)) for (i, j) in cells.full]
    @test length(Laddie._active_cells(tmask, 0).full) == 1
    @test sprint(show, cells) == "ActiveCells(9 cells, rings = 1)"
    @test sprint(show, ActiveCells()) == "ActiveCells(rings = 1)"
    @test_throws ArgumentError ActiveCells(; rings = -1)
end

@testset "Cells chosen by Model" begin
    # The 1-ring map covers 17 % of the multi-shelf crop and 55 % of this ISOMIP grid.
    @test _multishelf_model().cells isa ActiveCells{<:AbstractVector}
    @test _multishelf_model(; cells = AutoCells(; max_fraction = 0.1)).cells isa DenseCells
    @test _multishelf_model(; cells = DenseCells()).cells isa DenseCells
    @test _multishelf_model(; cells = ActiveCells(; rings = 2)).cells.rings == 2
    @test build_isomip(; nx = 20, ny = 10).model.cells isa DenseCells
    @test build_isomip(; nx = 20, ny = 10, cells = ActiveCells()).model.cells isa ActiveCells
end

@testset "Mapped launches are bit-identical: $name" for (name, params, boundary) in (
    ("leapfrog, sink gaps", Params(), BoundaryConditions()),
    ("leapfrog, connected gaps", Params(), BoundaryConditions(; gaps = ConnectedGapsBC())),
    ("FB-RK3", Params(; integrator = FBRK3Integrator()), BoundaryConditions()),
    ("AIS v2 (clamped density)", ParamsAISv2(), BoundaryConditions()),
)
    dense = Simulation(_multishelf_model(; params, boundary, cells = DenseCells()); dt = 60.0)
    mapped = Simulation(_multishelf_model(; params, boundary, cells = ActiveCells()); dt = 60.0)
    @test length(mapped.model.cells.full) < length(mapped.model.tmask) / 2
    for _ = 1:30
        time_step!(dense)
        time_step!(mapped)
    end
    md, mm = dense.model, mapped.model
    onmap = falses(size(mm.tmask))
    foreach(((i, j),) -> onmap[i, j] = true, mm.cells.full)
    for v in (:H, :U, :V, :T, :S)
        @test getfield(md.state, v).present == getfield(mm.state, v).present
        @test getfield(md.state, v).past == getfield(mm.state, v).past
    end
    @test md.melt == mm.melt
    @test all(f -> !(getfield(md.cache, f) isa AbstractMatrix) ||
        getfield(md.cache, f)[onmap] == getfield(mm.cache, f)[onmap], fieldnames(typeof(md.cache)))
end

@testset "Diagnostics of a mapped model read no stale scratch" begin
    dense = Simulation(_multishelf_model(; cells = DenseCells()); dt = 60.0, cfl = ExactCFL())
    mapped = Simulation(_multishelf_model(; cells = ActiveCells()); dt = 60.0, cfl = ExactCFL())
    for _ = 1:5
        time_step!(dense)
        time_step!(mapped)
    end
    # What another diagnostic may leave in `diag` outside the map.
    mapped.model.diag .= Inf
    @test Laddie._cfl_number(mapped) == Laddie._cfl_number(dense)
    mapped.model.diag .= Inf
    @test meltstats(mapped) == meltstats(dense)
    mapped.model.diag .= NaN
    @test Laddie._check_nans_shelf!(mapped.model, "H", mapped.model.H.present, mapped.clock) === nothing
end

@testset "with_cells rebuilds the map from the current masks" begin
    m = _multishelf_model(; cells = DenseCells())
    mapped = with_cells(m, ActiveCells())
    @test mapped.cells.full == _multishelf_model(; cells = ActiveCells()).cells.full
    @test mapped.H.present === m.H.present          # every array shared
    @test with_cells(m).cells isa ActiveCells       # AutoCells: 17 % of this crop
    @test with_cells(mapped, DenseCells()).cells isa DenseCells
    # A run switched to a map midway stays bit-identical to a dense one.
    dense = Simulation(_multishelf_model(; cells = DenseCells()); dt = 60.0)
    switched = Simulation(_multishelf_model(; cells = DenseCells()); dt = 60.0)
    for _ = 1:10
        time_step!(dense)
        time_step!(switched)
    end
    switched = with_cells(switched, ActiveCells())
    @test switched.model.cells isa ActiveCells{<:AbstractVector}
    for _ = 1:10
        time_step!(dense)
        time_step!(switched)
    end
    for v in (:H, :U, :V, :T, :S)
        @test getfield(dense.model.state, v).present == getfield(switched.model.state, v).present
    end
    # The map follows a mask changed in place.
    m.tmask .= 0
    m.tmask[30, 20] = 1
    @test length(with_cells(m, ActiveCells()).cells.full) == 9
end
