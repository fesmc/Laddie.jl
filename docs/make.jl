using Pkg
Pkg.activate(@__DIR__)
Pkg.instantiate()

using Laddie
using Documenter
using DocumenterCitations
using Literate

# Bibliography for every `[key](@citet)` / `[key](@citep)` in the pages.
bib = CitationBibliography(
    joinpath(@__DIR__, "assets", "laddie-description.bib");
    style = :authoryear,
)

# Run Literate on the example scripts → Documenter-flavoured markdown.
const EXAMPLES = ["isomip.jl"]
exdir  = joinpath(@__DIR__, "src", "examples")
gendir = joinpath(@__DIR__, "src", "generated")
isdir(gendir) && rm(gendir; recursive = true)
mkpath(gendir)
for ex in EXAMPLES
    Literate.markdown(joinpath(exdir, ex), gendir; documenter = true)
end

# Crosson–Dotson needs local data and ~10 min, so its page shows the code without running
# it. Set LADDIE_DOCS_CROSSON_DOTSON=true to run it as a regression check (it asserts its
# tolerances and rewrites the committed figure).
cd_script = joinpath(exdir, "crosson-dotson.jl")
if get(ENV, "LADDIE_DOCS_CROSSON_DOTSON", "false") == "true"
    Base.include(Module(:CrossonDotson), cd_script)
end
Literate.markdown(cd_script, gendir; documenter = true, codefence = "```julia" => "```")

# The Amundsen Sea example needs BedMachine v3 and the Lambert et al. (2026) output, so it
# is static too. Set LADDIE_DOCS_ASE=true to run it (with `julia -t 8`, as the page says).
ase_script = joinpath(exdir, "lambert-ase.jl")
if get(ENV, "LADDIE_DOCS_ASE", "false") == "true"
    Base.include(Module(:LambertASE), ase_script)
end
Literate.markdown(ase_script, gendir; documenter = true, codefence = "```julia" => "```")

# The ice-shelf gaps example needs the Jesse et al. (2026) model output (7.6 GB) and ~7 min,
# so it is static in the same way. Set LADDIE_DOCS_JESSE=true to run it.
jesse_script = joinpath(exdir, "jesse-gaps.jl")
if get(ENV, "LADDIE_DOCS_JESSE", "false") == "true"
    # A bare Module has no `include` of its own, and the script includes its regridding
    # helper, so give the sandbox module one that resolves relative to the included file.
    jesse_mod = Module(:JesseGaps)
    Core.eval(jesse_mod, :(include(path) = Base.include(@__MODULE__, path)))
    Base.include(jesse_mod, jesse_script)
end
Literate.markdown(jesse_script, gendir; documenter = true, codefence = "```julia" => "```")

# The inverse-problems example needs a CUDA GPU for its Reactant half (~6 min), so it is
# static too. Set LADDIE_DOCS_INVERSE=true to run it.
inv_script = joinpath(exdir, "inverse-problems.jl")
if get(ENV, "LADDIE_DOCS_INVERSE", "false") == "true"
    Base.include(Module(:InverseProblems), inv_script)
end
Literate.markdown(inv_script, gendir; documenter = true, codefence = "```julia" => "```")

# The reproductions page shows one comparison with published LADDIE runs, statically: it
# needs `papers/`. Set LADDIE_DOCS_REPRODUCTIONS=true to run every comparison in its table
# (reproductions_all.jl, a few hours) and print the rows.
rep_script = joinpath(exdir, "reproductions.jl")
if get(ENV, "LADDIE_DOCS_REPRODUCTIONS", "false") == "true"
    Base.include(Module(:Reproductions), joinpath(exdir, "reproductions_all.jl"))
end
Literate.markdown(rep_script, gendir; documenter = true, codefence = "```julia" => "```")

DocMeta.setdocmeta!(Laddie, :DocTestSetup, :(using Laddie); recursive=true)

makedocs(;
    modules  = [Laddie],
    authors  = "JanJereczek <jan.jereczek@gmail.com> and contributors",
    sitename = "Laddie.jl",
    format   = Documenter.HTML(;
        canonical = "https://fesmc.github.io/Laddie.jl",
        edit_link = "main",
        assets    = String[],
        collapselevel = 1,          # the sidebar lists pages, not their sections
    ),
    plugins = [bib],
    pages = [
        "Home"           => "index.md",
        "LADDIE versions" => "versions.md",
        "Physics" => [
            "Overview" => "physics/index.md",
            "Equation of state" => "physics/equation_of_state.md",
            "Melting" => "physics/melting.md",
            "Ice conduction" => "physics/ice_conduction.md",
            "Entrainment" => "physics/entrainment.md",
            "Convection" => "physics/convection.md",
            "Frazil ice" => "physics/frazil_ice.md",
            "Lateral viscosity" => "physics/lateral_viscosity.md",
            "Coriolis parameter" => "physics/coriolis.md",
            "Equation reference" => "physics/equations.md",
        ],
        "Boundary conditions" => [
            "Overview" => "bcs/index.md",
            "Wall slip" => "bcs/walls.md",
            "Wall momentum advection" => "bcs/wall_advection.md",
            "Open-ocean boundary" => "bcs/open_ocean.md",
            "Ice-front pressure gradient" => "bcs/front_pressure.md",
            "Ice-shelf gaps" => "bcs/gaps.md",
            "Ocean forcing" => "bcs/ocean_forcing.md",
            "Ice forcing" => "bcs/ice_forcing.md",
        ],
        "Numerics" => [
            "Overview" => "numerics/index.md",
            "Momentum advection" => "numerics/momentum_advection.md",
            "Tracer form" => "numerics/tracer_form.md",
            "Momentum form and closure level" => "numerics/momentum_form.md",
            "Laplacian weights" => "numerics/laplacian_weights.md",
            "Time stepping" => "numerics/time_stepping.md",
            "CFL number" => "numerics/cfl.md",
            "Simulation end" => "numerics/simulation_end.md",
            "Maximum layer thickness" => "numerics/max_layer_thickness.md",
            "Tracer bounds" => "numerics/tracer_bounds.md",
            "Kinks" => "numerics/kinks.md",
            "Ice-base slope" => "numerics/ice_slope.md",
            "Mask preprocessing" => "numerics/preprocessing.md",
            "Domain cropping" => "numerics/domain_cropping.md",
        ],
        "Preprocessing" => "preprocessing.md",
        "Output and restarts" => "output.md",
        "Adding a scheme" => "extending.md",
        "Active cells" => "active_cells.md",
        "Reactant backend" => "reactant.md",
        "Examples" => [
            "ISOMIP+" => "generated/isomip.md",
            "Crosson–Dotson" => "generated/crosson-dotson.md",
            "Amundsen Sea" => "generated/lambert-ase.md",
            "Ice-shelf gaps" => "generated/jesse-gaps.md",
            "Inverse problems" => "generated/inverse-problems.md",
            "Reproducing published runs" => "generated/reproductions.md",
        ],
        "API reference" => [
            "Setup and running" => "API_public.md",
            "Published setups" => "API_published.md",
            "Automatic differentiation" => "API_ad.md",
        ],
        "References" => "references.md",
    ],
    checkdocs = :exports,
    warnonly = [:example_block],
)

deploydocs(;
    repo      = "github.com/fesmc/Laddie.jl",
    devbranch = "main",
)
