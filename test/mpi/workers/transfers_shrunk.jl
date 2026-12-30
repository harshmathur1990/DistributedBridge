# A shared packing buffer shrunk below a plan's need after the plan was created: the root finds it inside an execution
# the other ranks have entered, so it must abort the job (the harness reports a failure, not a timeout).
using DistributedBridge

context = initialize_parallel()
layout = CartesianLayout(context, (8, 6))
shared = isroot(context) ? Vector{Float64}(undef, 2 * 48) : nothing
plan = TransferPlan(context, layout, Float64, (2, 8, 6); buffer = shared)
x = zeros(local_dims(plan)); g = rand(2, 8, 6)
scatter!(x, isroot(context) ? g : nothing, plan)
isroot(context) && resize!(shared, 1)
scatter!(x, isroot(context) ? g : nothing, plan)
println("SHRUNK_NOT_ABORTED rank=$(rank(context))"); flush(stdout)
finalize_parallel!(context)
