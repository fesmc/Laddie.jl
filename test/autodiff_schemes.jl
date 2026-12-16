# Forward-mode AD through each non-default scheme, checked against central differences
# (helpers in setup.jl).

# Non-default schemes, each in its own run: a gradient test per scheme (AGENTS.md).
# ISOMIP+ is never supercooled on its own, so the frazil case starts 0.05 K below the
# freezing point under the ice; without that it would test nothing.  The conduction
# schemes differ only where the base refreezes, and the convection schemes only where the
# layer is denser than the ambient water, so those cases start supercooled too.  A case
# whose scheme is the default names a `reference` scheme it must differ from instead.
const AD_SCHEME_CASES = (
    "RelaxedFrazilIce" => (; schemes = (; frazil_ice = RelaxedFrazilIce()), supercooling = 0.05),
    "AdvectiveMomentumForm" => (; schemes = (; momentum_form = AdvectiveMomentumForm())),
    "AdvectiveTracerForm" => (; schemes = (; tracer_form = AdvectiveTracerForm())),
    "PresentClosureLevel" => (; schemes = (; integrator = LeapfrogIntegrator(; closure_level = PresentClosureLevel()))),
    "FBRK3Integrator" => (; schemes = (; integrator = FBRK3Integrator()),
                          reference = (; integrator = LeapfrogIntegrator(; closure_level = PresentClosureLevel()))),
    # The loss is ~20× less sensitive here, so round-off dominates the central difference at
    # the 1e-6 step; at 1e-4 it agrees with the AD gradient to 3e-7.
    "TurbulentGamTMelting" => (; schemes = (; melting = TurbulentGamTMelting()), step = 1e-4),
    "LinearEOS" => (; schemes = (; equation_of_state = LinearEOS())),
    "PrescribedLateralViscosity" => (; schemes = (; lateral_viscosity = PrescribedLateralViscosity())),
    "CentredMomentumAdvection" => (; schemes = (; momentum_advection = CentredMomentumAdvection())),
    "ResetToAmbientConvection" => (; schemes = (; convection = ResetToAmbientConvection()), supercooling = 0.05),
    "RelaxToAmbientConvection, convecting" => (; schemes = (; convection = RelaxToAmbientConvection()), supercooling = 0.05,
                                     reference = (; convection = ClampDensityConvection())),
    "HollandJenkinsIceConduction" =>
        (; schemes = (; ice_conduction = HollandJenkinsIceConduction()), supercooling = 0.05),
    "MeltOnlyIceConduction, refreezing" => (; schemes = (; ice_conduction = MeltOnlyIceConduction()), supercooling = 0.05,
                                         reference = (; ice_conduction = NoIceConduction())),
)

@testset "ForwardDiff through $name matches central differences" for (name, case) in AD_SCHEME_CASES
    loss(x) = ad_melt_loss(x; case.schemes, supercooling = get(case, :supercooling, 0.0))
    # The scheme acts: the loss differs from the reference's (by default, the default
    # schemes) under the same start.
    @test loss(AD_X0) != Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        ad_melt_loss(AD_X0; schemes = get(case, :reference, (;)), supercooling = get(case, :supercooling, 0.0))
    end
    g = ad_gradient(loss)
    @test all(isfinite, g)
    for k in eachindex(AD_X0)
        h = get(case, :step, 1e-6) * AD_X0[k]
        e = zeros(length(AD_X0)); e[k] = h
        fd = (loss(AD_X0 .+ e) - loss(AD_X0 .- e)) / 2h
        @test g[k] ≈ fd rtol = 1e-5
    end
end
