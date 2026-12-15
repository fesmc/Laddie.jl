# Boundary conditions: wall slip, ice-shelf gaps, ice-front pressure gradient.

@testset "Wall slip: factors, v2 default, free slip is stress-free" begin
    # NEMO convention: ghost (1 − s)·u, 0 = free slip, 1 = LADDIE v2, 2 = no slip.
    @test Laddie.slip_factor(FreeSlipAtGL(), FT) === zero(FT)
    @test Laddie.slip_factor(NoSlipAtGL(), FT) === FT(2)
    @test Laddie.slip_factor(PartialSlipAtGL(0.7), FT) === FT(0.7)
    @test Laddie.slip_factor(FreeSlipAtLand(), FT) === zero(FT)
    @test Laddie.slip_factor(NoSlipAtLand(), FT) === FT(2)
    @test Laddie.slip_factor(PartialSlipAtLand(1), FT) === FT(1)
    @test PartialSlipAtGL(1).factor isa AbstractFloat
    @test_throws ArgumentError PartialSlipAtGL(2.5)
    @test_throws ArgumentError PartialSlipAtLand(-0.1)
    @test !hasfield(Params, :slip)                 # no global factor any more

    b = BoundaryConditions()
    @test b.grounding_line_slip == PartialSlipAtGL(1.0) && b.land_slip == PartialSlipAtLand(1.0)
    @test b.wall_advection isa NoWallAdvection

    run1(boundary) = (s = build_isomip(CPU(); FT, nx = 20, ny = 10,
                                       isomipcond = :warm, boundary);
                      run!(s; days = 1.0, verbose = false); s.model)
    bc(gl, ln) = BoundaryConditions(; grounding_line_slip = gl, land_slip = ln)
    m_def  = run1(BoundaryConditions())
    m_ns   = run1(bc(NoSlipAtGL(), NoSlipAtLand()))
    m_free = run1(bc(FreeSlipAtGL(), FreeSlipAtLand()))
    m_p0   = run1(bc(PartialSlipAtGL(0.0), PartialSlipAtLand(0.0)))
    m_p2   = run1(bc(PartialSlipAtGL(2.0), PartialSlipAtLand(2.0)))
    m_p1   = run1(bc(PartialSlipAtGL(1.0), PartialSlipAtLand(1.0)))

    # The default and the named conditions are exactly their partial-slip factors.
    @test m_p1.U.present == m_def.U.present && m_p1.melt == m_def.melt
    @test m_p2.U.present == m_ns.U.present && m_p2.V.present == m_ns.V.present
    @test m_p0.U.present == m_free.U.present && m_p0.V.present == m_free.V.present
    # ...and the factor matters, while every choice stays physical.
    @test m_free.V.present != m_ns.V.present
    @test m_def.V.present != m_ns.V.present && m_def.V.present != m_free.V.present
    for m in (m_def, m_free, m_ns)
        @test all(isfinite, m.H.present) && all(isfinite, m.melt)
        @test all(m.melt[m.tmask .> 0] .>= 0)
    end

    # GL wall indicators are a pointwise subset of the grounded ones; the
    # ISOMIP+ geometry has a meridional grounding line, so GL faces exist
    # at least for the V-walls (glEv/glWv).  Its channel is narrow enough
    # that the side walls (the border ring, mask == 1) are land walls too.
    g = getfield(m_def, :geometry)
    @test all(g.glNu .<= wall_faces(g).grdNu) && all(g.glSu .<= wall_faces(g).grdSu)
    @test all(g.glEv .<= wall_faces(g).grdEv) && all(g.glWv .<= wall_faces(g).grdWv)
    @test sum(g.glEv) + sum(g.glWv) > 0
    @test all(g.lndNu .<= wall_faces(g).grdNu) && all(g.lndSu .<= wall_faces(g).grdSu)
    @test sum(g.lndNu) + sum(g.lndSu) > 0

    # grounding_line_slip and land are independent switches: engaging one alone must
    # not reproduce engaging the other, and engaging both must differ from
    # either alone (no accidental aliasing between gl?? and lnd??).
    m_gl = run1(bc(NoSlipAtGL(), FreeSlipAtLand()))
    m_ln = run1(bc(FreeSlipAtGL(), NoSlipAtLand()))
    @test m_gl.V.present != m_ln.V.present
    @test m_gl.V.present != m_ns.V.present && m_ln.V.present != m_ns.V.present
    @test m_gl.V.present != m_free.V.present && m_ln.V.present != m_free.V.present
end

@testset "Wall slip: free slip exerts no stress, s scales the wall flux" begin
    # A velocity uniform over the active u-points: every interior face carries zero
    # viscous flux, so at a u-point whose only non-zero differences are across N/S
    # walls the Laplacian is the wall flux alone, −s·(coefficient)·H·u/Δ².
    for lv in (PrescribedLateralViscosity(), NonlinearLateralViscosity(10.0))
        lap(gl, ln) = begin
            m = build_isomip(CPU(); FT, nx = 20, ny = 10, isomipcond = :warm,
                             params = Params(; FT, lateral_viscosity = lv),
                             boundary = BoundaryConditions(; grounding_line_slip = gl, land_slip = ln)).model
            m.U.past .= FT(0.1) .* m.umask
            m.V.past .= 0
            um = m.umask .> 0
            wall = (m.glNu .+ m.lndNu .+ m.glSu .+ m.lndSu) .> 0
            sel = wall .& um .& circshift(um, (-1, 0)) .& circshift(um, (1, 0))
            copy(Laddie.laplace_U(m))[sel]
        end
        l0 = lap(FreeSlipAtGL(), FreeSlipAtLand())
        l1 = lap(PartialSlipAtGL(1.0), PartialSlipAtLand(1.0))
        l2 = lap(NoSlipAtGL(), NoSlipAtLand())
        @test !isempty(l0) && all(l1 .< 0)
        @test all(abs.(l0) .<= 10eps(FT) .* abs.(l1))
        if lv isa PrescribedLateralViscosity     # linear in s
            @test l2 ≈ 2 .* l1
        else                                     # coefficient ∝ |Δu| too: ∝ s²
            @test l2 ≈ 4 .* l1
        end
    end
end

@testset "Wall slip: gl/land indicators partition mixed coastline corners" begin
    # The momentum kernels compose the two wall conditions additively,
    # slip_gl*gl?? + slip_land*lnd??.  A face whose stencil touches BOTH
    # grounded ice and exposed rock would therefore collect both factors and
    # land at slip 4 instead of 2 under NoSlipAtGL + NoSlipAtLand.  Grid must hand
    # such faces to the grounding line alone.
    mk = zeros(Int, 12, 22)
    mk[1, :] .= 1;  mk[end, :] .= 1
    mk[:, 1] .= 1;  mk[:, end] .= 1
    mk[2:11, 2:3]  .= 2
    mk[2:11, 4:20] .= 3
    mk[2:11, 21]   .= 0
    mk[6:7, 6:7]   .= 1          # rock island inside the shelf
    mk[8, 6:7]     .= 2          # grounded ice abutting it -> mixed corners
    z_draft = zeros(FT, size(mk))
    z_draft[mk .== 3] .= FT(-200.0)
    grid = Grid(mk, z_draft, FT(2000.0), FT(2000.0); domain_cropping = NoDomainCropping())
    m = Model(grid; forcing = ISOMIPForcing(:warm; FT))
    g = getfield(m, :geometry)

    for (gl, ln, gd) in ((g.glNu, g.lndNu, wall_faces(g).grdNu), (g.glSu, g.lndSu, wall_faces(g).grdSu),
                         (g.glEv, g.lndEv, wall_faces(g).grdEv), (g.glWv, g.lndWv, wall_faces(g).grdWv))
        @test !any((gl .== 1) .& (ln .== 1))   # disjoint...
        @test gl .+ ln ≈ gd                    # ...and exhaustive
    end
    # The geometry really does contain such corners, i.e. this is not vacuous:
    # without the partition, glNu and lndNu would overlap here.
    raw_lndNu = 1 .- Laddie.ym1((1 .- g.lnd) .* (1 .- Laddie.xm1(g.lnd)))
    @test count((g.glNu .== 1) .& (raw_lndNu .== 1)) > 0

    # And the composed slip factor is exactly the default value on every wall
    # face, and zero elsewhere.
    slip_gl, slip_land = Laddie._wall_slips(m)
    slipN = slip_gl .* g.glNu .+ slip_land .* g.lndNu
    @test all(slipN[wall_faces(g).grdNu .== 1] .== 1)
    @test all(slipN[wall_faces(g).grdNu .== 0] .== 0)
end

@testset "Gaps BC: mask plumbing, SinkGapsBC bit-identical, ConnectedGapsBC differs" begin
    # 20x10 interior domain (22x12 with border ring), x along dim 1, no cropping
    # so mask indices map 1:1 onto grid indices:
    #   x 2-3 grounded (2), x 4-20 shelf (3), x 21 open ocean (0)
    # with a 3x3 ice-shelf gap punched into the middle of the shelf.
    function gappy_mask()
        mk = zeros(Int, 22, 12)
        mk[1, :] .= 1;  mk[end, :] .= 1
        mk[:, 1] .= 1;  mk[:, end] .= 1
        mk[2:3,  2:11] .= 2
        mk[4:20, 2:11] .= 3
        mk[21,   2:11] .= 0
        mk[10:12, 5:7] .= 4          # the gap
        return mk
    end
    gap_ix = CartesianIndices((10:12, 5:7))
    z_draft_raw = fill(-400.0, 22, 12)
    forcing = ISOMIPForcing(:warm; FT)
    build(mk, gaps = SinkGapsBC(); params = Params(; FT), kw...) =
        Simulation(Model(Grid(mk, z_draft_raw, 2000.0, 2000.0; FT,
                              domain_cropping = NoDomainCropping(), kw...);
                         forcing, params, boundary = BoundaryConditions(; gaps)))

    # -- Bucket 1: derived masks -------------------------------------------
    mc = build(gappy_mask(), ConnectedGapsBC())
    @test all(mc.model.tmask[gap_ix] .== 1)          # gaps are dynamically active
    @test all(mc.model.imask[gap_ix] .== 0)          # but carry no ice
    @test all(mc.model.ocn[gap_ix]   .== 0)          # and are not open ocean
    @test all(mc.model.z_draft[gap_ix] .== 0)        # layer sits at the sea surface
    @test mc.model.imask != mc.model.tmask
    @test all(mc.model.imask .<= mc.model.tmask)           # imask is a subset of tmask
    # An interior gap is not an ice front: no ocean neighbour anywhere near it.
    @test all(mc.model.isf[gap_ix] .== 0)
    # Shelf cells are untouched by the gap treatment.
    shelf = (gappy_mask() .== 3)
    @test all(mc.model.imask[shelf] .== 1) && all(mc.model.z_draft[shelf] .== -400.0)

    # The grid knows nothing of the treatment: one grid drives both, and only
    # the model's geometry differs.
    gappy_grid = Grid(gappy_mask(), z_draft_raw, 2000.0, 2000.0; FT,
                      domain_cropping = NoDomainCropping())
    @test count(==(4), gappy_grid.mask) == length(gap_ix)
    sink_model = Model(gappy_grid; forcing)
    conn_model = Model(gappy_grid; forcing,
                       boundary = BoundaryConditions(; gaps = ConnectedGapsBC()))
    @test sink_model.grid === conn_model.grid
    @test count(==(4), sink_model.resolved_mask) == 0
    @test conn_model.resolved_mask == gappy_mask()
    @test conn_model.tmask == mc.model.tmask
    @test !hasfield(Grid, :tmask) && !hasfield(Grid, :dzdx) && !hasfield(Grid, :f)
    # Building a grid never modifies the caller's mask, even when preprocessing.
    ocean_in = copy(gappy_mask()); ocean_in[ocean_in .== 4] .= 0
    before = copy(ocean_in)
    footprint = zeros(Bool, 22, 12); footprint[4:20, 2:11] .= true
    g_marked = Grid(ocean_in, z_draft_raw, 2000.0, 2000.0; FT,
                    preprocess = [MarkGapsPreprocess(footprint)],
                    domain_cropping = NoDomainCropping())
    @test ocean_in == before
    @test count(==(4), g_marked.mask) == length(gap_ix)
    @test g_marked.crop == (1:22, 1:12) && g_marked.input_size == (22, 12)
    @test g_marked.x == 2000.0 .* (1:20) && g_marked.y == 2000.0 .* (1:10)

    # -- Bucket 1: validation ----------------------------------------------
    params = Params(; FT)
    # A gap on the border ring is rejected under ConnectedGapsBC, where it stays
    # an active cell; under SinkGapsBC it is demoted to ocean first, so it is
    # legal there — the mask is normalised before it is validated.
    edge = gappy_mask(); edge[1, 10] = 4
    @test_throws ArgumentError build(edge, ConnectedGapsBC())
    @test build(edge).model.resolved_mask[1, 10] == 0
    # 4 is now legal; 5 is not
    bad = gappy_mask(); bad[6, 6] = 5
    @test_throws ArgumentError build(bad)

    # -- Bucket 2: SinkGapsBC is exactly the pre-gap behaviour -------------
    # Demoting gaps to open ocean must reproduce a mask that never had them.
    ocean_mask = gappy_mask(); ocean_mask[ocean_mask .== 4] .= 0
    m_sink  = build(gappy_mask(), SinkGapsBC())
    m_plain = build(ocean_mask)                     # SinkGapsBC is the default
    @test m_sink.model.resolved_mask == m_plain.model.resolved_mask
    run!(m_sink;  days = 1.0, verbose = false)
    run!(m_plain; days = 1.0, verbose = false)
    @test m_sink.model.H.present == m_plain.model.H.present
    @test m_sink.model.T.present == m_plain.model.T.present
    @test m_sink.model.U.present == m_plain.model.U.present
    @test m_sink.model.melt == m_plain.model.melt

    # -- Bucket 2: ConnectedGapsBC keeps the gaps, MarkGapsPreprocess derives them
    @test sum(mc.model.tmask) == sum(m_sink.model.tmask) + length(gap_ix)
    # Same geometry expressed as a reference ice footprint over an all-ocean gap.
    # Marking gaps is geometry (a preprocess step); treating them is the BC.
    refgeo = zeros(22, 12); refgeo[4:20, 2:11] .= 500.0   # reference ice thickness
    connected = ConnectedGapsBC()
    m_ref = build(ocean_mask, connected; preprocess = [MarkGapsPreprocess(refgeo)])
    @test m_ref.model.mask == mc.model.mask
    # A Bool footprint is taken as-is.
    m_bool = build(ocean_mask, connected; preprocess = [MarkGapsPreprocess(refgeo .> 0)])
    @test m_bool.model.mask == mc.model.mask
    # Under SinkGapsBC the marked gaps are demoted again: no gap, no difference.
    m_refsink = build(ocean_mask; preprocess = [MarkGapsPreprocess(refgeo)])
    @test m_refsink.model.resolved_mask == m_plain.model.resolved_mask
    # A footprint that does not match the mask is caught, not silently broadcast.
    @test_throws ArgumentError build(ocean_mask, connected;
                                     preprocess = [MarkGapsPreprocess(zeros(4, 4))])
    @test !hasfield(ConnectedGapsBC, :refgeo)

    # Marking runs before cropping, so a gap at the edge of the reference
    # footprint — outside the bounding box of today's shelf — is part of the
    # active region the crop keeps, rather than cropped away before it exists.
    edge_mask = copy(ocean_mask)
    edge_mask[10:12, 5:7] .= 3                                   # no interior hole
    edge_mask[16:20, 2:11] .= 0                                  # shelf ends at x = 15
    edge_ref = zeros(Bool, 22, 12); edge_ref[4:18, 2:11] .= true
    edge_grid = Grid(edge_mask, z_draft_raw, 2000.0, 2000.0; FT,
                     preprocess = [MarkGapsPreprocess(edge_ref)],
                     domain_cropping = MinRectangleDomainCropping(margin = 2))
    m_edge = Model(edge_grid; forcing, boundary = BoundaryConditions(; gaps = connected))
    @test count(==(4), m_edge.mask) == 10 * 3                  # x 16:18 are gaps
    @test sum(m_edge.tmask) == 10 * (15 - 4 + 1) + 10 * 3      # shelf + gaps all kept
    @test size(m_edge.mask, 1) == (18 - 4 + 1) + 4             # footprint + 2-cell ring

    # -- Bucket 3: no melt in gaps, and no ice-ocean heat exchange either ---
    @test all(mc.model.melt[gap_ix] .== 0)
    @test all(mc.model.Tb[gap_ix] .== mc.model.T.present[gap_ix])
    # Tb = T makes  melt*Tb - gamT*(T - Tb)  vanish identically in gap cells,
    # which is what keeps heat flowing across the gap instead of draining out.
    exch = T_ice_ocean_exchange(mc.model)
    @test all(exch[gap_ix] .== 0)
    @test any(exch[shelf] .!= 0)               # still active under the ice

    # -- Bucket 4: convection must never reset a gap cell ------------------
    # A gap samples ambient at the sea surface (z_draft = 0), which is the
    # coldest, freshest water in the column, so `drho < 0` there is close to
    # unconditional.  Ungated, ResetToAmbientConvection would overwrite the T/S anomaly
    # the layer carries across the gap every single step, rebuilding the very
    # sink ConnectedGapsBC exists to remove.
    # Cool every active cell to drive the whole domain convectively unstable.
    # Under LinearEOS: cooling by 5 K takes the layer below RoquetEOS's Θ₀ = −4.5 °C, where
    # cooler water is lighter.
    function destabilize(scheme)
        m = build(gappy_mask(), ConnectedGapsBC();
                  params = Params(; FT, convection = scheme, equation_of_state = LinearEOS()))
        m.model.T.present[m.model.tmask .> 0] .-= 5
        Laddie.density!(m.model)
        @test all(m.model.drho[gap_ix] .< 0) && all(m.model.drho[shelf] .< 0)
        return m, copy(m.model.T.present), copy(m.model.S.present)
    end

    m_rst, T0, S0 = destabilize(ResetToAmbientConvection(FT(0.005)))
    Laddie.convection!(m_rst.model)
    @test m_rst.model.T.present[gap_ix] == T0[gap_ix]      # gaps keep their heat ...
    @test m_rst.model.S.present[gap_ix] == S0[gap_ix]
    @test all(m_rst.model.convective_instability[gap_ix] .== 0)        # ... and are never flagged
    @test all(m_rst.model.T.present[shelf] .!= T0[shelf])  # ice-covered cells do reset
    @test all(m_rst.model.convective_instability[shelf] .== 1)

    # RelaxToAmbientConvection is the same sink applied gradually, so conv2 is gated too.
    m_rlx, _, _ = destabilize(RelaxToAmbientConvection(FT(10000.0)))
    Laddie.convection!(m_rlx.model)
    Laddie.precompute_integration_terms!(m_rlx.model, m_rlx.model.H.present, 2 * m_rlx.clock.dt)
    @test all(m_rlx.model.conv2[gap_ix] .== 0)
    @test all(m_rlx.model.conv2[shelf] .> 0)

    # ClampDensityConvection is deliberately *not* gated: the buoyancy floor is the one
    # convection treatment LADDIE v2 also has, and it applies over its whole
    # active domain, gaps included.
    m_cld, _, _ = destabilize(ClampDensityConvection(FT(0.005)))
    Laddie.convection!(m_cld.model)
    @test all(m_cld.model.drho[gap_ix] .≈ FT(0.005) / m_cld.model.rho0_seawater)

    # End-to-end: gap cells really do sit below the reset threshold during a
    # run — ungated the reset would keep firing there — yet the layer still
    # arrives warmer than the surface ambient it is crossing.
    m_cv = build(gappy_mask(), ConnectedGapsBC();
                 params = Params(; FT, convection = ResetToAmbientConvection(FT(0.005))))
    @test getfield(m_cv.model, :params).convection isa ResetToAmbientConvection
    run!(m_cv; days = 1.0, verbose = false)
    @test any(m_cv.model.drho[gap_ix] .< FT(0.005) / m_cv.model.rho0_seawater)
    @test all(m_cv.model.convective_instability[gap_ix] .== 0)
    @test all(m_cv.model.T.present[gap_ix] .> m_cv.model.Ta[gap_ix])

    # -- Connected differs from sink, and stays physical -------------------
    run!(mc; days = 1.0, verbose = false)
    @test all(isfinite, mc.model.H.present) && all(isfinite, mc.model.melt)
    @test all(mc.model.melt[mc.model.imask .> 0] .>= 0)
    @test all(mc.model.melt[gap_ix] .== 0)           # still zero after integrating
    @test mc.model.melt != m_sink.model.melt
end

@testset "Gaps BC: LeakyGapsBC, mélange cover, open-water heat loss, convection" begin
    # The 3x3 gap of the testset above, on 2 km cells: L = 4A/P = 6 km.
    function gappy_mask()
        mk = zeros(Int, 22, 12)
        mk[1, :] .= 1;  mk[end, :] .= 1
        mk[:, 1] .= 1;  mk[:, end] .= 1
        mk[2:3,  2:11] .= 2
        mk[4:20, 2:11] .= 3
        mk[21,   2:11] .= 0
        mk[10:12, 5:7] .= 4
        return mk
    end
    gap_ix = CartesianIndices((10:12, 5:7))
    z_draft_raw = fill(-400.0, 22, 12)
    forcing = ISOMIPForcing(:warm; FT)
    # Under the default schemes before 2026-11-23, at which the δρ ordering below was
    # measured; under the current ones the connected gap is the less unstable one after
    # one day (min δρ −6.3e-5 against −1.5e-4), while the leaky gap still drains.
    build(gaps) =
        Simulation(Model(Grid(gappy_mask(), z_draft_raw, 2000.0, 2000.0; FT,
                              domain_cropping = NoDomainCropping());
                         forcing, params = Params(; FT, OLD_DEFAULT_SCHEMES...),
                         boundary = BoundaryConditions(; gaps)))

    # -- Construction ------------------------------------------------------
    @test LeakyGapsBC().melange_cover == 0.9
    @test LeakyGapsBC().surface_heat_loss === 0.0 && LeakyGapsBC().ice_salinity === 5.0
    @test LeakyGapsBC().convection_time === 1e4
    @test LeakyGapsBC(1).melange_cover === 1.0
    @test LeakyGapsBC(; melange_cover = 0.3, surface_heat_loss = 300).surface_heat_loss == 300
    @test_throws ArgumentError LeakyGapsBC(1.5)
    @test_throws ArgumentError LeakyGapsBC(-0.1)
    @test_throws ArgumentError LeakyGapsBC(; surface_heat_loss = -1)
    @test_throws ArgumentError LeakyGapsBC(; ice_salinity = -1)
    @test_throws ArgumentError LeakyGapsBC(; convection_time = 0)
    @test occursin("LeakyGapsBC(α = 0.9)", sprint(show, BoundaryConditions(; gaps = LeakyGapsBC())))
    @test occursin("Q = 100.0 W m⁻²", sprint(show, BoundaryConditions(; gaps = LeakyGapsBC(; surface_heat_loss = 100))))
    let p32 = Laddie._promote_param(LeakyGapsBC(0.5, 100), Float32)
        @test p32.melange_cover isa Float32 && p32.surface_heat_loss isa Float32 && p32.convection_time isa Float32
    end

    # -- Per-cell fields: drag factor α and heat loss (1 − α) Q in gaps ------
    mq = build(LeakyGapsBC(0.25, 400.0))
    @test all(mq.model.gap_drag[gap_ix] .== 0.25) && count(!=(1), mq.model.gap_drag) == length(gap_ix)
    @test all(mq.model.gap_heat[gap_ix] .== 300) && count(!iszero, mq.model.gap_heat) == length(gap_ix)
    @test all(iszero, build(LeakyGapsBC(1.0, 400.0)).model.gap_heat)   # full cover: no exchange
    # Other gap conditions carry the slots as scalars: no work, no memory.
    @test build(ConnectedGapsBC()).model.gap_drag === zero(FT)
    @test build(SinkGapsBC()).model.gap_heat === zero(FT)
    # Drag of a face: C_d scaled by the mean cover of its cells, exactly C_d off gaps.
    @test Laddie._face_drag(2.5e-3, [1.0 1.0], 1, 1, 1, 2) === 2.5e-3
    @test Laddie._face_drag(2.5e-3, [0.5 1.0], 1, 1, 1, 2) ≈ 2.5e-3 * 0.75
    @test Laddie._face_drag(2.5e-3, 0.0, 1, 1, 1, 2) === 2.5e-3

    # -- Runs: finite, never a sink, no melt in gaps -----------------------
    sims = Dict(:conn => build(ConnectedGapsBC()), :a0 => build(LeakyGapsBC(0.0)),
                :a1 => build(LeakyGapsBC(1.0)), :q => build(LeakyGapsBC(0.5, 2000.0)))
    @test sims[:a0].model.resolved_mask == sims[:conn].model.resolved_mask
    for s in values(sims)
        run!(s; days = 1.0, verbose = false)
        @test all(isfinite, s.model.H.present) && all(isfinite, s.model.T.present)
        @test all(s.model.melt[gap_ix] .== 0)
    end
    # This gap convects on its own (bucket 4).  Convection relaxes the layer
    # towards the water beneath it, so δρ approaches zero from below: the
    # leaky gap weakens the instability the connected gap keeps.
    mindrho(s) = minimum(s.model.drho[gap_ix])
    @test mindrho(sims[:conn]) < 0
    @test mindrho(sims[:conn]) < mindrho(sims[:a1]) <= 0
    gapmean(s, f) = sum(getproperty(s.model, f).present[gap_ix]) / length(gap_ix)
    @test gapmean(sims[:a1], :H) < gapmean(sims[:conn], :H)          # convected water leaves

    # -- The open-water surface, cell by cell --------------------------------
    # (1) no heat loss, stable: untouched; (2) warm layer: cooling only; (3) at the
    # surface freezing point: ice and brine; (4) unstable: convection towards
    # (Ta, Sa) and H_min; (5) the same under ice: not a gap, untouched.
    let eos = (; beta = 7.8e-4, a0 = 3.7e-5, aT = 0.0, aZ = 0.0), c_p = 3974.0, L = 3.34e5,
        l1 = -5.73e-2, l2 = 8.32e-2, rho0 = 1028.0, dt = 3600.0, tau = 1e4, S0 = 34.0, H0 = 10.0
        Tf = l1 * S0 + l2
        T = [Tf + 1.0 Tf + 1.0 Tf Tf + 0.5 Tf + 0.5]; S = fill(S0, 1, 5); H = fill(H0, 1, 5)
        Q = [0.0 100.0 100.0 0.0 0.0]
        Ta = fill(Tf, 1, 5); Sa = [35.0 35.0 35.0 S0 - 0.5 S0 - 0.5]
        tmask = ones(1, 5); imask = [0.0 0.0 0.0 0.0 1.0]
        step() = begin
            T1, S1, H1 = copy(T), copy(S), copy(H)
            Laddie._gap_surface_kernel!(KernelAbstractions.CPU())(
                T1, S1, H1, Ta, Sa, zeros(1, 5), tmask, imask, Q, 1.0, rho0, c_p, L, l1, l2, 0.0,
                5.0, tau, eos, dt, Laddie.DenseCells(); ndrange = (1, 5))
            (T1, S1, H1)
        end
        T1, S1, H1 = step()
        cool = 100 * dt / (rho0 * c_p * H0)
        @test (T1[1], S1[1], H1[1]) === (T[1], S[1], H[1])                 # Q = 0: identity
        @test T1[2] ≈ T[2] - cool && S1[2] === S0 && H1[2] === H0          # cooling only
        h = c_p * cool * H0 / L
        @test T1[3] ≈ Tf && H1[3] ≈ H0 - h                                 # ice at T_f
        @test S1[3] ≈ (S0 * H0 - 5 * h) / (H0 - h)                         # brine
        k = dt / tau
        @test T1[4] ≈ (T[4] + k * Tf) / (1 + k) && S1[4] ≈ (S0 + k * Sa[4]) / (1 + k)
        @test H1[4] ≈ (H0 + k * 1.0) / (1 + k)                             # detrains
        @test (T1[5], S1[5], H1[5]) === (T[5], S[5], H[5])                 # under ice
    end
end

@testset "Gaps BC: meltwater crosses a gap in the ISOMIP+ boundary current" begin
    # The science test for ConnectedGapsBC.  ISOMIP+ channel, coarsened to
    # 60x20 so three runs stay cheap.  Coriolis steers the plume into a
    # boundary current against the high-y wall (y = 19-21 of 22), which is
    # where a gap does the most damage — Jesse et al. (2026), Fig. 3.
    # Fields are [x, y]: x runs along the channel, y across it.
    dx, dy = 8000.0, 4000.0
    base = build_isomip(CPU(); FT, nx = 60, ny = 20, dx, dy, isomipcond = :warm)
    mask0, ywall = copy(base.model.mask), 19:21
    ygap, xgap = 19:21, 30:32              # the gap: 12 km across, 24 km along

    # Melt-through thins the ice it eats through, so taper the draft to zero
    # over six cells around the gap rather than leaving a 400 m cliff at its
    # edge.  A cliff is admissible — the reference accepts exactly that — but
    # its pressure slope, some 40x the shelf's own, would swamp the signal
    # being measured here.
    z_draft = copy(base.model.z_draft)
    for i in axes(z_draft, 1), j in axes(z_draft, 2)
        r = max(max(first(ygap) - j, j - last(ygap), 0),
                max(first(xgap) - i, i - last(xgap), 0))
        z_draft[i, j] *= clamp(r / 6, 0, 1)
    end
    gappy = copy(mask0); gappy[xgap, ygap] .= 4

    # Under the default schemes before 2026-11-23 (centred momentum advection,
    # FixedGamTMelting, …), at which the contrast below was measured.  Under the current
    # defaults the sink no longer collapses the downstream current: downstream melt
    # sink 166, connected 157, no gap 157 (with centred advection alone 164, 202, 198).
    function channel(mask, bc)
        grid = Grid(mask, z_draft, dx, dy; FT, domain_cropping = NoDomainCropping())
        m = Simulation(Model(grid; forcing = ISOMIPForcing(:warm; FT),
                             params = Params(; FT, OLD_DEFAULT_SCHEMES...),
                             boundary = BoundaryConditions(; gaps = bc)))
        run!(m; days = 20.0, verbose = false)
        return m
    end
    m_sink = channel(gappy, SinkGapsBC())
    m_conn = channel(gappy, ConnectedGapsBC())
    m_none = channel(mask0, SinkGapsBC())    # same draft, no gap: the control
    m_leak1 = channel(gappy, LeakyGapsBC(1.0))          # full mélange cover
    m_leak0 = channel(gappy, LeakyGapsBC(0.0))          # open water, no heat loss
    m_leakq = channel(gappy, LeakyGapsBC(0.0, 600.0))   # open water, winter heat loss

    for m in (m_sink, m_conn, m_none)
        @test all(isfinite, m.model.melt) && all(isfinite, m.model.H.present)
        @test all(m.model.melt .>= 0)
    end
    @test all(m_conn.model.melt[xgap, ygap] .== 0)   # a gap has no ice to melt

    mn(a) = sum(a) / length(a)
    meltsum(m, xs) = sum(m.model.melt[xs, ywall]) * m.model.seconds_per_year
    up, down = 5:22, 36:58

    # Upstream of the gap the two treatments are indistinguishable, and both
    # match the no-gap control: what happens at the gap does not reach back.
    @test meltsum(m_conn, up) ≈ meltsum(m_sink, up) rtol = 1e-3
    @test meltsum(m_conn, up) ≈ meltsum(m_none, up) rtol = 1e-3

    # At the gap the two diverge completely: the sink terminates the boundary
    # current (Fig. 3r), the connected layer carries it through (Fig. 3v).
    @test maximum(abs.(m_sink.model.U.present[xgap, ywall])) < 0.05
    @test minimum(maximum(abs.(m_conn.model.U.present[x, ywall])) for x in xgap) > 0.2

    # Downstream the sink has drained the cavity and melt collapses, while
    # the connected layer arrives faster, thicker and warmer and melts almost
    # as much as if the gap had never opened — which is the point, given the
    # gap itself melts nothing.
    @test meltsum(m_conn, down) > 1.4 * meltsum(m_sink, down)
    @test meltsum(m_conn, down) ≈ meltsum(m_none, down) rtol = 0.05
    @test mn(abs.(m_conn.model.U.present[down, ywall])) >
          1.2 * mn(abs.(m_sink.model.U.present[down, ywall]))
    @test mn(m_conn.model.T.present[down, ywall]) >
          mn(m_sink.model.T.present[down, ywall]) + 0.01

    # LeakyGapsBC.  Full cover is the connected gap: this gap layer stays
    # stable, so convection never fires.  Open water drops the ice drag, and
    # the faster current melts more downstream than the connected one; the
    # heat loss of the open water takes part of that back.  Nothing reaches
    # back upstream.
    @test meltsum(m_leak1, down) ≈ meltsum(m_conn, down) rtol = 1e-6
    @test meltsum(m_leak0, down) > meltsum(m_conn, down)
    @test meltsum(m_conn, down) < meltsum(m_leakq, down) < meltsum(m_leak0, down)
    for m in (m_leak1, m_leak0, m_leakq)
        @test meltsum(m, up) ≈ meltsum(m_conn, up) rtol = 1e-3
    end
end

@testset "Front pressure: V1FrontPressure is v1, ZeroExteriorFrontPressure drops the term" begin
    # The depth-gradient part of the PGF at a one-sided face (ice front, or a
    # SinkGapsBC gap-sink edge) differs between references: Python LADDIE v1.x
    # keeps the one-sided difference toward a masked-to-zero neighbour, LADDIE
    # v2 drops the term (mask_cf_b truncation).  See f90-diffs.md §4.
    p_full = Params(; FT, front_pressure = V1FrontPressure())
    p_trunc = Params(; FT, front_pressure = ZeroExteriorFrontPressure())
    @test Params(; FT).front_pressure isa ZeroGradientFrontPressure   # the default

    m = build_isomip(CPU(); FT, nx = 20, ny = 10, isomipcond = :warm, params = p_full)
    run!(m; days = 0.5, verbose = false)
    g = getfield(m.model, :geometry)
    # Under V1FrontPressure the interior term is live and the gate is exactly 1.0,
    # so nothing is altered anywhere.
    up = u_pressure_depth(m.model)
    @test any(!iszero, up[Laddie.ip_count(g.tmask).==2])
    @test all(_pgf_gate(m.model, Laddie.ip_count(g.tmask)) .== 1)

    # Selecting the truncation is bit-identical in the interior and exactly
    # zero on one-sided faces.
    m_t = build_isomip(CPU(); FT, nx = 20, ny = 10, isomipcond = :warm, params = p_trunc)
    run!(m_t; days = 0.5, verbose = false)
    g_t = getfield(m_t.model, :geometry)
    up_t = u_pressure_depth(m_t.model)
    vp_t = v_pressure_depth(m_t.model)
    @test all(iszero, up_t[Laddie.ip_count(g_t.tmask).!=2])
    @test all(iszero, vp_t[Laddie.jp_count(g_t.tmask).!=2])

    # A SinkGapsBC gap edge is exactly such a one-sided face once the gap
    # is demoted to ocean, so it must be gated the same way as the true
    # ice front — build a hand-made domain with an interior gap to check.
    mk = zeros(Int, 12, 22)
    mk[1, :] .= 1;  mk[end, :] .= 1
    mk[:, 1] .= 1;  mk[:, end] .= 1
    mk[2:11, 2:3]  .= 2
    mk[2:11, 4:20] .= 3
    mk[2:11, 21]   .= 0
    mk[5:7, 10:12] .= 4
    z_draft = zeros(FT, size(mk))
    z_draft[mk .== 3] .= FT(-200.0)
    forcing = ISOMIPForcing(:warm; FT)
    gap_grid = Grid(mk, z_draft, FT(2000.0), FT(2000.0); domain_cropping = NoDomainCropping())
    m_gap = Simulation(Model(gap_grid; forcing, params = p_trunc))
    run!(m_gap; days = 0.5, verbose = false)
    g_gap = getfield(m_gap.model, :geometry)
    up_gap = u_pressure_depth(m_gap.model)
    vp_gap = v_pressure_depth(m_gap.model)
    @test all(iszero, up_gap[Laddie.ip_count(g_gap.tmask).!=2])
    @test all(iszero, vp_gap[Laddie.jp_count(g_gap.tmask).!=2])

    # Guard against the assertions above going vacuous: the gate only has
    # teeth on faces where momentum is actually solved (umask/vmask == 1),
    # and the ISOMIP channel has no such face in y at all — the gap domain
    # must supply both, or this testset stops testing the fix.
    @test count((Laddie.ip_count(g_gap.tmask) .== 1) .& (g_gap.umask .== 1)) > 0
    @test count((Laddie.jp_count(g_gap.tmask) .== 1) .& (g_gap.vmask .== 1)) > 0

    # The choice is not cosmetic: on a domain that has an ice front, the two
    # settings must actually integrate to different states.
    m_full2 = Simulation(Model(gap_grid; forcing, params = p_full))
    run!(m_full2; days = 0.5, verbose = false)
    @test m_full2.model.U.present != m_gap.model.U.present
    @test all(isfinite, m_gap.model.melt) && all(isfinite, m_full2.model.melt)
end

@testset "Front pressure: ZeroGradientFrontPressure also drops the density-gradient term" begin
    # ZeroExteriorFrontPressure keeps the density-gradient part of the PGF at a
    # one-sided face, a difference toward the masked-to-zero δρ of the ocean
    # cell.  ZeroGradientFrontPressure drops it too, so that no lateral gradient acts
    # across the ice front (Lambert et al. 2026), and leaves the interior alone.
    # The ISOMIP channel has no one-sided face with a live velocity point, so
    # use the hand-made domain of the testset above: an ice front in y and a
    # SinkGapsBC gap, whose edges are one-sided faces in both directions.
    mk = zeros(Int, 12, 22)
    mk[1, :] .= 1;  mk[end, :] .= 1
    mk[:, 1] .= 1;  mk[:, end] .= 1
    mk[2:11, 2:3]  .= 2
    mk[2:11, 4:20] .= 3
    mk[2:11, 21]   .= 0
    mk[5:7, 10:12] .= 4
    z_draft = zeros(FT, size(mk))
    z_draft[mk .== 3] .= FT(-200.0)
    forcing = ISOMIPForcing(:warm; FT)
    grid = Grid(mk, z_draft, FT(2000.0), FT(2000.0); domain_cropping = NoDomainCropping())
    run(front_pressure) = (m = Simulation(Model(grid; forcing, params = Params(; FT, front_pressure)));
                           run!(m; days = 0.5, verbose = false); m.model)
    m_t = run(ZeroExteriorFrontPressure())
    m_z = run(ZeroGradientFrontPressure())
    g = getfield(m_z, :geometry)
    ip, jp = Laddie.ip_count(g.tmask), Laddie.jp_count(g.tmask)
    front_u = (ip .== 1) .& (g.umask .== 1)
    front_v = (jp .== 1) .& (g.vmask .== 1)
    @test count(front_u) > 0 && count(front_v) > 0   # the assertions below have teeth

    # Under the truncation the density term is live at one-sided faces; under
    # ZeroGradientFrontPressure both front terms vanish there.
    @test any(!iszero, u_pressure_density(m_t)[front_u])
    @test any(!iszero, v_pressure_density(m_t)[front_v])
    @test all(iszero, u_pressure_density(m_z)[front_u])
    @test all(iszero, v_pressure_density(m_z)[front_v])
    @test all(iszero, u_pressure_depth(m_z)[front_u])
    @test all(iszero, v_pressure_depth(m_z)[front_v])
    # Interior faces keep the term, with a gate of exactly 1, and the other
    # settings never gate it.
    @test all(_drho_gate(m_z, ip)[ip .== 2] .== 1)
    @test all(_drho_gate(m_t, ip) .== 1)

    # And the choice integrates to a different state.
    @test m_z.U.present != m_t.U.present
    @test all(isfinite, m_z.melt)

    # The thickness and density terms are the split of ∇P, P = ½ g δρ H² the layer's reduced
    # pressure.  At a one-sided face ZeroExteriorFrontPressure is the one-sided difference of P
    # against P = 0 in the masked neighbour, and V1FrontPressure 3× that: its face averages
    # collapse to the front cell's values.
    m_v = run(V1FrontPressure())
    # Hdrho is cached before the Robert–Asselin filter changes H and δρ; inside a step the
    # kernel reads them at one level, so refresh the cache to that of H.present.
    m_v.Hdrho .= m_v.H.present .* m_v.drho
    P(m) = (m.g / 2) .* m.drho .* m.H.present .^ 2 .* m.tmask
    u_split(m) = u_pressure_depth(m) .+ u_pressure_density(m)
    v_split(m) = v_pressure_depth(m) .+ v_pressure_density(m)
    dPdx(m) = (Laddie.xm1(P(m)) .- P(m)) ./ m.dx
    dPdy(m) = (Laddie.ym1(P(m)) .- P(m)) ./ m.dy
    @test u_split(m_t)[front_u] ≈ dPdx(m_t)[front_u]
    @test v_split(m_t)[front_v] ≈ dPdy(m_t)[front_v]
    @test u_split(m_v)[front_u] ≈ 3 .* dPdx(m_v)[front_u]
    @test v_split(m_v)[front_v] ≈ 3 .* dPdy(m_v)[front_v]
end

@testset "Open ocean: OutflowOnlyOpenOceanBC lets the layer leave through the front, never enter" begin
    # The hand-made domain of the front-pressure testsets: an ice front in y and a
    # SinkGapsBC gap, whose edges are one-sided faces in both directions.  Under
    # zero-gradient inflow the layer flows in through some of them (recirculating its own
    # water); OutflowOnlyOpenOceanBC clips every one-sided face velocity to point out of the
    # cavity.  The draft is flat, so only V1FrontPressure drives a flow through the
    # front from rest; under the default ZeroGradientFrontPressure the front faces stay at
    # rest and the three open-ocean conditions coincide.
    mk = zeros(Int, 12, 22)
    mk[1, :] .= 1;  mk[end, :] .= 1
    mk[:, 1] .= 1;  mk[:, end] .= 1
    mk[2:11, 2:3]  .= 2
    mk[2:11, 4:20] .= 3
    mk[2:11, 21]   .= 0
    mk[5:7, 10:12] .= 4
    z_draft = zeros(FT, size(mk))
    z_draft[mk .== 3] .= FT(-200.0)
    forcing = ISOMIPForcing(:warm; FT)
    grid = Grid(mk, z_draft, FT(2000.0), FT(2000.0); domain_cropping = NoDomainCropping())
    sim(open_ocean; kinks = ExactKinks()) =
        Simulation(Model(grid; forcing, params = Params(; FT, kinks, front_pressure = V1FrontPressure()),
                         boundary = BoundaryConditions(; open_ocean)))
    g = getfield(Model(grid; forcing), :geometry)
    # The sign of the outward normal of each face (+1 when the ocean is on the + side,
    # 0 between two active cells), and the one-sided faces with a live velocity point.
    # The circshift wraps only into the grounded border ring, where both masks are 0.
    s_u = g.tmask .- Laddie.xm1(g.tmask)
    s_v = g.tmask .- Laddie.ym1(g.tmask)
    front_u = (g.umask .== 1) .& (s_u .!= 0)
    front_v = (g.vmask .== 1) .& (s_v .!= 0)
    @test count(front_u) > 0 && count(front_v) > 0
    outward(m, level) = vcat((s_u .* getfield(m.U, level))[front_u], (s_v .* getfield(m.V, level))[front_v])

    # Started from rest the layer only flows out of this domain, so to give the
    # assertions teeth, start with 5 cm/s *into* the cavity on every front face.
    function inflow_start(open_ocean; kinks = ExactKinks(), steps = 5)
        m = sim(open_ocean; kinks)
        for level in (:past, :present, :future)
            getfield(m.model.U, level) .= FT(-0.05) .* s_u .* front_u
            getfield(m.model.V, level) .= FT(-0.05) .* s_v .* front_v
        end
        for _ = 1:steps
            time_step!(m)
        end
        return m.model
    end
    # Zero-gradient inflow (v1/v2, no longer the default) keeps flowing in.
    @test any(<(0), outward(inflow_start(ZeroGradientOpenOceanBC()), :future))
    # OutflowOnlyOpenOceanBC clips the newest level on every front face, with exact and with
    # smooth kinks (the smooth max is ≥ 0 too).  The filtered `present` still holds
    # a fading share of the imposed inflow: the Robert–Asselin filter mixes in `past`.
    for kinks in (ExactKinks(), SmoothKinks())
        m_o = inflow_start(OutflowOnlyOpenOceanBC(); kinks)
        @test all(>=(0), outward(m_o, :future))
        @test all(isfinite, m_o.H.future) && all(isfinite, m_o.U.future) && all(isfinite, m_o.V.future)
    end

    # Started from rest, every level stays outward (the filter mixes nonnegative
    # values), outflow still happens, and the state differs from both other options.
    run(open_ocean) = (m = sim(open_ocean); run!(m; days = 0.5, verbose = false); m.model)
    m_o = run(OutflowOnlyOpenOceanBC())
    for level in (:past, :present, :future)
        @test all(>=(0), outward(m_o, level))
    end
    @test any(>(0), outward(m_o, :present))
    @test all(isfinite, m_o.melt) && all(isfinite, m_o.H.present)
    @test m_o.H.present != run(ZeroGradientOpenOceanBC()).H.present
    @test m_o.H.present != run(NoInflowOpenOceanBC()).H.present
    @test sprint(show, BoundaryConditions(; open_ocean = OutflowOnlyOpenOceanBC())) |> contains("OutflowOnlyOpenOceanBC")
end

@testset "Wall advection: none (v2), slip-scaled, v1" begin
    # The slip factor always sets the viscous wall stress; `wall_advection`
    # decides which factor forms the momentum advected across a wall face.
    # LADDIE v2 skips grounded neighbours in its advection schemes entirely, so
    # its wall lives in `compute_viscUV` alone.
    mk(wa, gl, ln) = build_isomip(CPU(); FT, nx = 20, ny = 10, isomipcond = :warm,
        boundary = BoundaryConditions(;
            grounding_line_slip = gl, land_slip = ln, wall_advection = wa)).model
    m_ss = mk(SlipScaledWallAdvection(), NoSlipAtGL(), NoSlipAtLand())
    m_v2 = mk(NoWallAdvection(), PartialSlipAtGL(1.0), PartialSlipAtLand(1.0))
    m_v1 = mk(V1WallAdvection(), NoSlipAtGL(), NoSlipAtLand())

    # The viscosity kernels add s − 1 on top of the stored zero.
    @test Laddie._viscosity_slips(m_ss) === (one(FT), one(FT))
    @test Laddie._viscosity_slips(m_v2) === (zero(FT), zero(FT))
    @test Laddie.advection_slips(m_ss) === Laddie._wall_slips(m_ss) === (FT(2), FT(2))
    # Zeroed in the advection, untouched in the viscosity.
    @test Laddie.advection_slips(m_v2) === (zero(FT), zero(FT))
    # v1: its slip = 1 is no slip in the viscosity and 1 in the advection.
    @test Laddie.advection_slips(m_v1) === (one(FT), one(FT))
end
