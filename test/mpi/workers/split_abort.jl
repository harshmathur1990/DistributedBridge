# A failure on a context of one rank, split from a 4-rank job (groups of 3 and 1): the failing rank must still abort
# the job, or the other three, waiting in a job-wide collective, would never end. The failing rank catches the error
# and keeps waiting (as an application's cleanup can), so only the abort ends the job; without it the case times out.
using DistributedBridge
import MPI

MPI.Init(threadlevel = :funneled)
world = MPI.COMM_WORLD
w = MPI.Comm_rank(world)
MPI.Comm_size(world) == parse(Int, ARGS[1]) == 4 || error("split_abort.jl runs on 4 ranks")
part = MPI.Comm_split(world, w == 3 ? 1 : 0, w)
context = initialize_parallel(comm = part)
try
    with_rank_failure_abort(context; label = "BRIDGE_RANK_FAILURE") do
        nranks(context) == (w == 3 ? 1 : 3) || error("wrong group size")
        w == 3 && (sleep(1); error("injected failure on the single-rank group"))
        MPI.Barrier(world)                                   # the other three wait for the failed rank
    end
catch
    sleep(3600)                                              # the failed rank's cleanup, which never meets them
end
println("ABORT_NOT_REACHED rank=$w"); flush(stdout)
MPI.Finalize()
