# The MPI tests: each worker of test/mpi/workers on the rank counts given below, each run with a hard timeout. Run
# from the repository root: julia --project=. test/mpi/run.jl [TIMEOUT_SECONDS]
# Prints one line per case and MPI_TESTS_OK at the end; the exit status is nonzero when a case did not end as expected.
import MPI
include("harness.jl")

timeout = isempty(ARGS) ? 300 : parse(Float64, ARGS[1])
workers = joinpath(@__DIR__, "workers")
mpiexec = MPI.mpiexec()

# (worker, ranks, expected status, marker the output must contain, timeout, extra arguments, marker it must not
# contain): smoke prints the rank count it verified; stall and failure check that a hang and a dead rank are reported,
# not waited on, and their markers show that the deliberate hang or failure was reached. context checks the context,
# its collectives and layouts with MPI initialized by the context or by the caller; split, a context on a communicator
# other than COMM_WORLD; abort, that a failure inside with_rank_failure_abort ends every rank, also ranks stalled
# outside MPI; split_abort, also when the failing context has one rank of a larger job; lifecycle, that finalizing one
# of several contexts leaves the others working, in either order; threads, the thread rules; deferred, the last context
# closed off the thread that initialized MPI; transfers, scatter and gather plans (transfers_shrunk: a shrunk shared
# buffer aborts the job; transfers_invalid: a wrong-sized global array on the root, or local array on the last rank,
# aborts the job from that rank, in a scatter and in a gather); halos, halo exchange plans and their adjoints
# (halos_invalid: a wrong-sized padded block on the last rank aborts the job, forward and adjoint); irregular, irregular
# exchanges, piece transfers and segment reductions with the root at rank 0 and at the last rank (pieces_invalid: a
# gathered piece too short, a segment step out of order, or pieces received out of order, repeated or skipped, on the
# last rank, or a batched scatter without every buffer on the root, aborts the job); root_execute, the root's work with
# the other ranks waiting outside MPI, its failures, timeouts and the agreement after the root's status
# (root_execute_abort: a failure once every peer acknowledged aborts the job, in four ways). Every worker gets the
# requested rank count as its first argument and runs with 2 Julia threads.
cases = [[("smoke.jl", r, :ok, "SMOKE_OK ranks=$r", timeout, String[], nothing) for r in 1:4]...,
         ("stall.jl", 2, :timeout, "STALL_REACHED", 60, String[], nothing),
         ("failure.jl", 2, :failed, "FAILURE_INJECTED", timeout, String[], nothing),
         [("context.jl", r, :ok, "CONTEXT_OK ranks=$r owner=context", timeout, String[], nothing) for r in 1:4]...,
         [("context.jl", r, :ok, "CONTEXT_OK ranks=$r owner=caller", timeout, ["caller"], nothing) for r in (1, 3)]...,
         ("split.jl", 4, :ok, "SPLIT_OK ranks=4 groups=2", timeout, String[], nothing),
         [("abort.jl", r, :failed, "BRIDGE_RANK_FAILURE rank=$(r - 1) of $r", timeout, String[], "ABORT_NOT_REACHED")
          for r in (2, 3)]...,
         [("abort.jl", r, :failed, "BRIDGE_RANK_FAILURE rank=$(r - 1) of $r", 120, ["outside"], "ABORT_NOT_REACHED")
          for r in (2, 4)]...,
         ("split_abort.jl", 4, :failed, "BRIDGE_RANK_FAILURE rank=0 of 1", 120, String[], "ABORT_NOT_REACHED"),
         [("lifecycle.jl", r, :ok, "LIFECYCLE_OK ranks=$r order=$o", timeout, [o], nothing)
          for r in (1, 2) for o in ("owner-first", "owner-last")]...,
         [("threads.jl", r, :ok, "THREADS_OK ranks=$r threads=2", timeout, String[], nothing) for r in (1, 2)]...,
         [("deferred.jl", r, :ok, "DEFERRED_OK ranks=$r mode=$m", timeout, [m], nothing)
          for r in (1, 2) for m in ("explicit", "exit")]...,
         ("abort.jl", 3, :failed, "BRIDGE_RANK_FAILURE rank=2 of 3", 120, ["task"], "ABORT_NOT_REACHED"),
         [("transfers.jl", r, :ok, "TRANSFERS_OK ranks=$r", timeout, String[], nothing) for r in 1:4]...,
         ("transfers_shrunk.jl", 3, :failed, "TRANSFER_PLAN_FAILURE rank=0 of 3", 120, String[], "SHRUNK_NOT_ABORTED"),
         [("transfers_invalid.jl", 3, :failed, "TRANSFER_PLAN_FAILURE rank=$(w == "global" ? 0 : 2) of 3", 120, [w, o],
           "INVALID_NOT_ABORTED") for w in ("global", "local") for o in ("scatter", "gather")]...,
         [("halos.jl", r, :ok, "HALOS_OK ranks=$r", timeout, String[], nothing) for r in 1:4]...,
         [("halos_invalid.jl", 3, :failed, "HALO_PLAN_FAILURE rank=2 of 3", 120, [o], "INVALID_NOT_ABORTED")
          for o in ("forward", "adjoint")]...,
         [("irregular.jl", r, :ok, "IRREGULAR_OK ranks=$r", timeout, String[], nothing) for r in 1:4]...,
         [("pieces_invalid.jl", 3, :failed, "PIECE_PLAN_FAILURE rank=2 of 3", 120, [o], "INVALID_NOT_ABORTED")
          for o in ("piece", "order", "reorder", "repeat", "skip")]...,
         ("pieces_invalid.jl", 3, :failed, "PIECE_PLAN_FAILURE rank=0 of 3", 120, ["missing"], "INVALID_NOT_ABORTED"),
         [("root_execute.jl", r, :ok, "ROOT_EXECUTE_OK ranks=$r root=$(r - 1)", timeout, String[], nothing) for r in (1, 2, 4)]...,
         [("root_execute_abort.jl", 4, :failed, marker, 120, [m], "ROOT_EXECUTE_NOT_ABORTED")
          for (m, marker) in (("proceed-first", "ROOT_EXECUTE_FAILURE rank=0 of 4"), ("ack-then-close", "ROOT_EXECUTE_FAILURE rank="),
                              ("ack-then-raise", "ROOT_EXECUTE_FAILURE rank=1 of 4"), ("decision-stall", "ROOT_EXECUTE_FAILURE rank="))]...]

failed = 0
for (worker, ranks, expected, marker, limit, extra, forbidden) in cases
    started = time()
    status, output = run_ranks(mpiexec, joinpath(workers, worker), ranks; timeout = limit, threads = 2,
                               args = [string(ranks); extra])
    clean = forbidden === nothing || !occursin(forbidden, output)
    ok = status === expected && occursin(marker, output) && clean
    global failed += !ok
    println(rpad(worker, 14), " ranks=", ranks, " ", rpad(join(extra, " "), 7), rpad(status, 8), " expected ",
            rpad(expected, 8), " marker ", occursin(marker, output) ? "seen" : "MISSING", clean ? "" : " FORBIDDEN SEEN",
            ok ? " PASS" : " FAIL", "  ", round(time() - started; digits = 1), " s")
    ok || println(output)
end
failed == 0 ? println("MPI_TESTS_OK") : (println("MPI_TESTS_FAILED count=", failed); exit(1))
