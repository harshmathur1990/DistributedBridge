# An array of the wrong size passed to an execution, which the other ranks have entered: the failing rank must abort the
# job (the harness reports a failure, not a timeout). ARGS[2] = "global" (the root's global array) or "local" (the last
# rank's local array), ARGS[3] = "scatter" or "gather".
using DistributedBridge

context = initialize_parallel()
which, op = ARGS[2], ARGS[3]
layout = CartesianLayout(context, (8, 6))
plan = TransferPlan(context, layout, Float64, (2, 8, 6))
g = rand(2, 8, 6); x = zeros(local_dims(plan))
op == "scatter" ? scatter!(x, isroot(context) ? g : nothing, plan) : gather!(isroot(context) ? g : nothing, x, plan)
bad_global = which == "global" && isroot(context)
bad_local = which == "local" && rank(context) == nranks(context) - 1
gg = bad_global ? rand(2, 8, 5) : g
xx = bad_local ? zeros(local_dims(plan) .+ (1, 0, 0)) : x
op == "scatter" ? scatter!(xx, isroot(context) ? gg : nothing, plan) : gather!(isroot(context) ? gg : nothing, xx, plan)
# ranks the bad array does not concern may finish their part of the execution (a gather's send, a scatter's receive)
# before the abort reaches them: they wait here, which only the failing rank's abort ends (or, without it, the timeout)
barrier(context)
println("INVALID_NOT_ABORTED rank=$(rank(context))"); flush(stdout)
finalize_parallel!(context)
