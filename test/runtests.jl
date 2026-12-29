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
        # exit statuses 124 and 137 (those of GNU timeout), and a SIGKILL, before the limit: failures, not timeouts (a
        # deadlock case must not pass because its worker was killed by something else)
        for script in ("kill -9 \$\$", "exit 137", "exit 124")
            @test first(run_bounded(`sh -c $script`; timeout = 60)) == :failed
        end
        # an external SIGTERM before the limit, to the command or to its whole group, is a failure, even after the
        # command printed what a deadlock case expects
        for target in ("\$\$", "0")         # the command's own process, its whole group
            script = "echo STALL_REACHED; sleep 0.1; kill -TERM $target; sleep 30"
            @test first(run_bounded(`sh -c $script`; timeout = 60)) == :failed
        end
        # a timeout is recognised whatever the command printed last (here a line without its newline)
        @test first(run_bounded(`sh -c 'printf partial; sleep 30'`; timeout = 1)) == :timeout
        # a command that ends shortly before the limit is not a timeout, however late the supervisor looks: the wrapper
        # run directly, its end observed only well after the limit
        for script in ("sleep 0.2", "sleep 0.2; exit 1")
            expiry = tempname()
            lifetime = Pipe()
            Base.link_pipe!(lifetime; reader_supports_async = false, writer_supports_async = true)
            wrapper = run(pipeline(Cmd(`bash -c $_WATCHDOG _ $expiry 0.5 sh -c $script`; detach = true);
                                   stdin = lifetime.out, stdout = devnull, stderr = devnull); wait = false)
            group = getpid(wrapper)
            close(lifetime.out)
            sleep(1.5)
            @test process_exited(wrapper) && wrapper.exitcode == (endswith(script, "exit 1") ? 1 : 0)
            @test !isfile(expiry)
            run(pipeline(ignorestatus(`kill -s KILL -- -$group`); stderr = devnull)); close(lifetime.in)
            rm(expiry * ".claim"; force = true, recursive = true)
        end
        # a fractional limit is kept, and is reported as a timeout
        started = time()
        @test first(run_bounded(`sleep 30`; timeout = 1.5)) == :timeout
        @test time() - started < 20
        # a command that waits for all of its child processes (waitpid(-1) until none is left) is not kept waiting by
        # the harness's own processes
        if Sys.which("python3") !== nothing
            drain = "import os, subprocess\nsubprocess.Popen(['sleep', '1'])\nwhile True:\n    try:\n        os.wait()\n" *
                    "    except ChildProcessError:\n        break\n"
            started = time()
            @test first(run_bounded(`python3 -c $drain`; timeout = 60)) == :ok
            @test time() - started < 20
        end
        # a launcher that exits while a child it left behind keeps the output open must not block the harness
        started = time()
        status, output = run_bounded(`sh -c 'sleep 3600 & echo launched'`; timeout = 120)
        @test status == :ok
        @test time() - started < 60
        if Sys.which("python3") !== nothing
            # a supervisor killed outright (as by a part timeout): its case's processes are gone within a bounded time
            mktempdir() do directory
                pidfile = joinpath(directory, "worker.pid")
                script = joinpath(directory, "supervisor.jl")
                write(script, """
                    include($(repr(joinpath(@__DIR__, "mpi", "harness.jl"))))
                    run_bounded(`sh -c "echo \\\$\\\$ > $pidfile; exec sleep 3600"`; timeout = 600)
                    """)
                # the supervisor's parent never reaps it, so once killed it stays a zombie, which a check of its pid
                # would take for alive
                parent_pid = joinpath(directory, "supervisor.pid")
                keeper = "import subprocess, sys, time\np = subprocess.Popen(sys.argv[2:])\n" *
                         "open(sys.argv[1], 'w').write(str(p.pid))\ntime.sleep(600)\n"
                parent = run(`python3 -c $keeper $parent_pid $(Base.julia_cmd()) --startup-file=no $script`; wait = false)
                @test timedwait(() -> isfile(pidfile) && !isempty(strip(read(pidfile, String))), 120) === :ok
                worker = parse(Int, strip(read(pidfile, String)))
                supervisor = parse(Int, strip(read(parent_pid, String)))
                run(`kill -9 $supervisor`)
                gone() = !success(pipeline(`kill -0 $worker`; stderr = devnull))
                @test timedwait(gone, 30) === :ok
                kill(parent, Base.SIGKILL); wait(parent)
            end
        end
    end
end
