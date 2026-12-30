# A rank that fails inside with_rank_failure_abort while the others wait in a collective: every rank must be aborted
# (the harness reports a failure, not a timeout), and the failure must be printed with its label and rank first.
using DistributedBridge

context = initialize_parallel()
n = nranks(context)
barrier(context)
with_rank_failure_abort(context; label = "BRIDGE_RANK_FAILURE") do
    rank(context) == n - 1 && error("injected failure on the last rank")
    barrier(context)                                      # the other ranks wait here for the failed one
end
println("ABORT_NOT_REACHED rank=$(rank(context))"); flush(stdout)
finalize_parallel!(context)
