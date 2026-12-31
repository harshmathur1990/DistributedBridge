# An array of the wrong size passed to a halo exchange, which the other ranks have entered: the failing rank (the last)
# must abort the job (the harness reports a failure, not a timeout). ARGS[2] = "forward" or "adjoint".
using DistributedBridge

context = initialize_parallel()
op = ARGS[2]
layout = CartesianLayout(context, (8, 6))
plan = HaloExchangePlan(context, layout, Float64, (2, 8, 6))
x = rand(local_dims(plan)...); p = zeros(padded_dims(plan))
op == "forward" ? exchange_halos!(p, x, plan) : exchange_halos_adjoint!(x, p, plan)
bad = rank(context) == nranks(context) - 1
pp = bad ? zeros(padded_dims(plan) .+ (0, 1, 0)) : p
op == "forward" ? exchange_halos!(pp, x, plan) : exchange_halos_adjoint!(x, pp, plan)
# the other ranks may finish their exchanges with their neighbours before the abort reaches them: they wait here, which
# only the failing rank's abort ends (or, without it, the timeout)
barrier(context)
println("INVALID_NOT_ABORTED rank=$(rank(context))"); flush(stdout)
finalize_parallel!(context)
