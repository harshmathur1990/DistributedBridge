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
        # exit statuses that GNU timeout also uses, and a SIGKILL, before the limit: failures, not timeouts (a deadlock
        # case must not pass because its worker was killed by something else)
        for script in ("kill -9 \$\$", "exit 137", "exit 124")
            @test first(run_bounded(`sh -c $script`; timeout = 60)) == :failed
        end
        # a launcher that exits while a child it left behind keeps the output open must not block the harness
        started = time()
        status, output = run_bounded(`sh -c 'sleep 3600 & echo launched'`; timeout = 120)
        @test status == :ok
        @test time() - started < 60
        if Sys.islinux() && Sys.which("timeout") !== nothing
            # a supervisor killed outright (as by a part timeout): its case's processes are gone within a bounded time
            mktempdir() do directory
                pidfile = joinpath(directory, "worker.pid")
                script = joinpath(directory, "supervisor.jl")
                write(script, """
                    include($(repr(joinpath(@__DIR__, "mpi", "harness.jl"))))
                    run_bounded(`sh -c "echo \\\$\\\$ > $pidfile; exec sleep 3600"`; timeout = 600)
                    """)
                supervisor = run(`$(Base.julia_cmd()) --startup-file=no $script`; wait = false)
                @test timedwait(() -> isfile(pidfile) && !isempty(strip(read(pidfile, String))), 120) === :ok
                worker = parse(Int, strip(read(pidfile, String)))
                kill(supervisor, Base.SIGKILL); wait(supervisor)
                gone() = !success(pipeline(`kill -0 $worker`; stderr = devnull))
                @test timedwait(gone, 30) === :ok
            end
        end
    end
end
