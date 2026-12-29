# The serial Julia suite (Pkg.test()). The multi-rank tests are in test/mpi/run.jl, which run_regression.sh runs as its
# own part.
using Test
using TOML
using DistributedBridge

# packages the library may depend on: MPI.jl and the standard library, never an application
const ALLOWED_DEPENDENCIES = Set(["MPI", "Sockets", "Serialization", "LinearAlgebra"])

@testset "DistributedBridge" begin
    @testset "dependencies are generic" begin
        project = TOML.parsefile(joinpath(pkgdir(DistributedBridge), "Project.toml"))
        @test issubset(keys(get(project, "deps", Dict())), ALLOWED_DEPENDENCIES)
        @test !haskey(project, "sources")                       # nothing pinned to a developer's checkout
    end

    @testset "MPI test harness" begin
        include("mpi/harness.jl")
        # a command that ends, one that fails and one that never ends; the last must be killed and reported
        @test first(run_bounded(`$(Base.julia_cmd()) --startup-file=no -e 'print("done")'`; timeout = 120)) == :ok
        @test first(run_bounded(`$(Base.julia_cmd()) --startup-file=no -e 'exit(3)'`; timeout = 120)) == :failed
        started = time()
        status, output = run_bounded(`$(Base.julia_cmd()) --startup-file=no -e 'sleep(3600)'`; timeout = 5)
        @test status == :timeout
        @test time() - started < 60
        # a command that ignores SIGTERM and prints a failure marker still times out (SIGKILL ends it)
        status, output = run_bounded(`sh -c 'trap "" TERM; echo FAILURE_INJECTED; sleep 3600'`; timeout = 3)
        @test status == :timeout
        # a launcher that exits while a child it left behind keeps the output open must not block the harness
        started = time()
        status, output = run_bounded(`sh -c 'sleep 3600 & echo launched'`; timeout = 120)
        @test status == :ok
        @test time() - started < 60
    end
end
