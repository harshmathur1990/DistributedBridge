# TransferPlan on every rank of COMM_WORLD: scatter and gather against the serial reference (each rank's block of the
# global array, computed here), for both schedules, the decomposed axes at the end and inside the array, uneven
# blocks, Float64 and Int32, threaded packing, and a buffer shared by two plans; the dot-product identity
# <scatter(x), y> = <x, gather(y)>; and no allocation in an execution after a warm-up (threads off).
using DistributedBridge
using Random

context = initialize_parallel()
r, n = rank(context), nranks(context)
n == parse(Int, ARGS[1]) || error("started on $n ranks, not $(ARGS[1])")
check(condition, what) = condition || error("rank $r: $what")
function block(a, plan, q)                                  # rank q's block of the global array a
    xs, ys = local_ranges(plan.layout, q); ax, ay = plan.axes
    return a[ntuple(d -> d == ax ? xs : d == ay ? ys : Colon(), ndims(a))...]
end
scatter_allocations(x, g, p) = @allocated scatter!(x, g, p)
gather_allocations(g, x, p) = @allocated gather!(g, x, p)

for (dims, axes) in (((3, 7, 5), (2, 3)), ((7, 5), (1, 2)), ((2, 9, 6, 4), (2, 3)), ((4, 6, 3, 5), (2, 4))),
        T in (Float64, Int32), schedule in (:batched, :sequential), threads in (false, true)
    layout = CartesianLayout(context, (dims[axes[1]], dims[axes[2]]))
    plan = TransferPlan(context, layout, T, dims; axes = axes, schedule = schedule, threads = threads)
    label = "dims $dims axes $axes $T $schedule threads=$threads"
    # the same global array on every rank (rank 0's, broadcast), so each can check its own block
    g = T <: Integer ? T.(rand(MersenneTwister(1), -1000:1000, dims)) : rand(MersenneTwister(1), T, dims)
    broadcast_buffer!(g, context)
    x = zeros(T, local_dims(plan))
    scatter!(x, isroot(context) ? g : nothing, plan)
    check(x == block(g, plan, r), "scatter: wrong block ($label)")
    y = T <: Integer ? T.(rand(MersenneTwister(100 + r), -1000:1000, local_dims(plan))) :
                       rand(MersenneTwister(100 + r), T, local_dims(plan))
    gathered = zeros(T, dims)
    gather!(isroot(context) ? gathered : nothing, y, plan)
    ys = gather_object(y, context)
    if isroot(context)
        reference = zeros(T, dims)
        for q in 0:n-1
            xs_, ys_ = local_ranges(layout, q); ax, ay = axes
            reference[ntuple(d -> d == ax ? xs_ : d == ay ? ys_ : Colon(), length(dims))...] .= ys[q+1]
        end
        check(gathered == reference, "gather: wrong global array ($label)")
    end
    # the adjoint: sum over ranks of <scatter(g), y> equals <g, gather(y)> on the root
    lhs = global_sum(sum(Float64.(x) .* Float64.(y)), context)
    rhs = broadcast_object(isroot(context) ? sum(Float64.(g) .* Float64.(gathered)) : nothing, context)
    check(isapprox(lhs, rhs; rtol = 1e-12), "dot-product identity: $lhs vs $rhs ($label)")
    if !threads
        scatter!(x, isroot(context) ? g : nothing, plan); gather!(isroot(context) ? gathered : nothing, y, plan)
        a = scatter_allocations(x, isroot(context) ? g : nothing, plan)
        b = gather_allocations(isroot(context) ? gathered : nothing, y, plan)
        check(a == 0 && b == 0, "an execution allocated $a (scatter) and $b (gather) bytes ($label)")
    end
end

# two plans sharing the root's buffer, used one after the other
layout = CartesianLayout(context, (8, 6))
p1 = TransferPlan(context, layout, Float64, (2, 8, 6))
shared = Vector{Float64}(undef, max(buffer_length(p1), 1))
p2 = TransferPlan(context, layout, Float64, (2, 8, 6); buffer = isroot(context) ? shared : nothing)
p3 = TransferPlan(context, layout, Float64, (8, 6, 3); axes = (1, 2), buffer = isroot(context) ? Vector{Float64}(undef, 3 * 48) : nothing)
g1 = reshape(collect(1.0:96.0), 2, 8, 6); g3 = reshape(collect(1.0:144.0), 8, 6, 3)
x1 = zeros(local_dims(p2)); x3 = zeros(local_dims(p3))
scatter!(x1, isroot(context) ? g1 : nothing, p2); scatter!(x3, isroot(context) ? g3 : nothing, p3)
check(x1 == block(g1, p2, r) && x3 == block(g3, p3, r), "plans with given buffers")
# a shared buffer grown with resize! for a larger plan keeps serving both (shrunk, see transfers_shrunk.jl)
isroot(context) && n > 1 && resize!(shared, 2 * length(shared))
scatter!(x1, isroot(context) ? g1 : nothing, p2)
check(x1 == block(g1, p2, r), "a grown shared buffer")
# a buffer too short on the root fails on every rank, none left waiting in the constructor's collectives
failed = try
    TransferPlan(context, layout, Float64, (2, 8, 6); buffer = isroot(context) ? Vector{Float64}(undef, 3) : nothing)
    false
catch exception
    exception isa DimensionMismatch || rethrow()
    true
end
check(failed == (n > 1), "a short buffer on the root was $(failed ? "refused" : "accepted") on $n ranks")
finalize_parallel!(context)
r == 0 && (println("TRANSFERS_OK ranks=$n"); flush(stdout))
