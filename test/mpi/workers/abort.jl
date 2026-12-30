# A rank that fails inside with_rank_failure_abort while the others wait: every rank must be aborted (the harness
# reports a failure, not a timeout), and the failure must be printed with its label and rank first. The others wait in
# a collective ("collective", the second argument) or outside MPI ("outside": a sleep, as a rank stalled in a long
# computation), which only an abort of the whole job ends.
using DistributedBridge

context = initialize_parallel()
n = nranks(context)
waiting = get(ARGS, 2, "collective")
barrier(context)
with_rank_failure_abort(context; label = "BRIDGE_RANK_FAILURE") do
    rank(context) == n - 1 && (sleep(1); error("injected failure on the last rank"))
    waiting == "outside" ? sleep(3600) : barrier(context)   # the other ranks wait here for the failed one
end
println("ABORT_NOT_REACHED rank=$(rank(context))"); flush(stdout)
finalize_parallel!(context)
