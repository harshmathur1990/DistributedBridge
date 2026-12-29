# The MPI tests: each worker of test/mpi/workers on the rank counts given below, each run with a hard timeout. Run
# from the repository root: julia --project=. test/mpi/run.jl [TIMEOUT_SECONDS]
# Prints one line per case and MPI_TESTS_OK at the end; the exit status is nonzero when a case did not end as expected.
import MPI
include("harness.jl")

timeout = isempty(ARGS) ? 300 : parse(Float64, ARGS[1])
workers = joinpath(@__DIR__, "workers")
mpiexec = MPI.mpiexec()

# (worker, ranks, expected status, marker the output must contain, timeout): smoke prints the rank count it verified;
# stall and failure check that a hang and a dead rank are reported, not waited on, and their markers show that the
# deliberate hang or failure was reached. Every worker gets the requested rank count as its first argument.
cases = [[("smoke.jl", r, :ok, "SMOKE_OK ranks=$r", timeout) for r in 1:4]...,
         ("stall.jl", 2, :timeout, "STALL_REACHED", 60),
         ("failure.jl", 2, :failed, "FAILURE_INJECTED", timeout)]

failed = 0
for (worker, ranks, expected, marker, limit) in cases
    started = time()
    status, output = run_ranks(mpiexec, joinpath(workers, worker), ranks; timeout = limit, args = [string(ranks)])
    ok = status === expected && occursin(marker, output)
    global failed += !ok
    println(rpad(worker, 14), " ranks=", ranks, "  ", rpad(status, 8), " expected ", rpad(expected, 8),
            " marker ", occursin(marker, output) ? "seen" : "MISSING",
            ok ? " PASS" : " FAIL", "  ", round(time() - started; digits = 1), " s")
    ok || println(output)
end
failed == 0 ? println("MPI_TESTS_OK") : (println("MPI_TESTS_FAILED count=", failed); exit(1))
