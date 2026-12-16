# Forward-mode AD: ForwardDiff through a whole run, checked against central differences.
# The helpers (`ad_melt`, `ad_gradient`) are in setup.jl; the per-scheme cases in
# autodiff_schemes.jl.

@testset "ForwardDiff gradient matches central differences" begin
    x0 = AD_X0
    primal = Ref{Matrix{Float64}}()
    g = ad_gradient() do x
        melt = ad_melt(x)
        primal[] = ForwardDiff.value.(melt)
        sum(melt) / length(melt)
    end
    @test all(isfinite, g)
    # The primal of the dual run is the Float64 run, bit for bit.  (Compared on
    # the field: a Float64 `sum` reassociates under SIMD, a Dual one does not.)
    @test primal[] == ad_melt(x0)
    # The loss has kinks (max/clamp floors) close to x0, so the step must stay small:
    # a relative step of 1e-3 already crosses one for γ_T.
    for k in eachindex(x0)
        h = 1e-6 * x0[k]
        e = zeros(length(x0)); e[k] = h
        fd = (ad_melt_loss(x0 .+ e) - ad_melt_loss(x0 .- e)) / 2h
        @test g[k] ≈ fd rtol = 1e-5
    end
end

# The kernels launched over an `ActiveCells` map compute what the dense ones do on it, so
# the gradient is the dense one, bit for bit.
@testset "ForwardDiff through an ActiveCells map equals dense" begin
    g_dense = ad_gradient(x -> ad_melt_loss(x; cells = DenseCells()))
    g_mapped = ad_gradient(x -> ad_melt_loss(x; cells = ActiveCells()))
    @test all(isfinite, g_mapped)
    @test g_mapped == g_dense
end

@testset "ForwardDiff through SmoothKinks matches central differences" begin
    # With the kinks smoothed, a step a hundred times larger than above still agrees.
    g = ad_gradient(x -> ad_melt_loss(x; kinks = SmoothKinks()))
    for k in eachindex(AD_X0)
        h = 1e-4 * AD_X0[k]
        e = zeros(length(AD_X0)); e[k] = h
        fd = (ad_melt_loss(AD_X0 .+ e; kinks = SmoothKinks()) - ad_melt_loss(AD_X0 .- e; kinks = SmoothKinks())) / 2h
        @test g[k] ≈ fd rtol = 1e-5
    end
end

@testset "ForwardDiff through adaptive dt and file output" begin
    # The dt controller runs on primal values, so the derivative is taken at the dt
    # sequence the Float64 run would choose.
    @test all(isfinite, ad_gradient(x -> ad_melt_loss(x; time_stepper = AdaptiveTimeStepper())))
    # NetCDF output, restart files and the log get plain floats.
    tmp = mktempdir()
    output = OutputConfig(; name = "ad", resultdir = tmp, saveday = 1.0, restday = 1.0)
    @test all(isfinite, ad_gradient(x -> ad_melt_loss(x; output)))
    Laddie.NCDatasets.NCDataset(joinpath(tmp, "ad", "output.nc")) do ds
        @test eltype(ds["melt"][:, :, end]) <: Union{Missing,Float32}
    end
end

@testset "ForwardDiff through the RoquetEOS parameters" begin
    # Cb, Θ₀ and T_h, scaled so that the base point AD_X0 is the paper's values; the
    # tag and the Dual type are those of the closures above.
    function ad_eos_loss(x)
        T = eltype(x)
        eos = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
            RoquetEOS(T(0.011) * x[1] / 2.5e-3, T(-4.5) * x[2] / 1.8e-4, T(2.5e-5) * x[3] / 2.5, T(0.77))
        end
        params = Params(; FT = T, equation_of_state = eos)
        sim = build_isomip(CPU(); FT = T, nx = 20, ny = 10, isomipcond = :warm, params)
        run!(sim; days = 2.0, verbose = false)
        return sum(sim.model.melt) / length(sim.model.melt)
    end
    g = ad_gradient(ad_eos_loss)
    @test all(isfinite, g)
    @test any(!iszero, g)
    for k in eachindex(AD_X0)
        h = 1e-6 * AD_X0[k]
        e = zeros(length(AD_X0)); e[k] = h
        fd = (ad_eos_loss(AD_X0 .+ e) - ad_eos_loss(AD_X0 .- e)) / 2h
        @test g[k] ≈ fd rtol = 1e-4
    end
end
