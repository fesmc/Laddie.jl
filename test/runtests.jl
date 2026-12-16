# Each file holds the testsets of one area and runs in a worker process of its own
# (ParallelTestRunner.jl); setup.jl defines what they share and is included before each
# file.  Arguments select files by name prefix and set the workers, e.g.
# `Pkg.test("Laddie"; test_args = ["numerics", "--jobs=4"])`; `--list` lists the files.
using Laddie
using ParallelTestRunner: find_tests, parse_args, filter_tests!, runtests
import CUDA

# Laddie in each worker's Main, as in a REPL: `show` prints its types unqualified.
const init_worker_code = :(using Laddie)
const init_code = quote
    include($(joinpath(@__DIR__, "setup.jl")))
end

testsuite = find_tests(@__DIR__)
# Shared definitions, and the Reactant suite with its own environment.
for name in ("setup", "equation_terms", "reactant/sharding")
    delete!(testsuite, name)
end

args = parse_args(ARGS)
if filter_tests!(testsuite, args)
    # The GPU tests need a functional CUDA device.
    CUDA.functional() || delete!(testsuite, "gpu")
end

runtests(Laddie, args; testsuite, init_worker_code, init_code)
