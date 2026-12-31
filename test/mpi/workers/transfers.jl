# TransferPlan on every rank of COMM_WORLD: scatter and gather against the serial reference (each rank's block of the
# global array, computed here), for both schedules, the decomposed axes at the end and inside the array, uneven
# blocks, Float64 and Int32, threaded packing, and one Vector lent to two plans; the dot-product identity
# <scatter(x), y> = <x, gather(y)>; no allocation in an execution after a warm-up (threads off); and creations refused
# on every rank together: a short root buffer, an argument refused on one rank, plans created in another order or with
# another schedule or element type on one rank, blocks beyond an MPI message's Cint count, arrays beyond an Int.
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
    # these arrays are below a task's share of values: no allocation, threads on or off
    scatter!(x, isroot(context) ? g : nothing, plan); gather!(isroot(context) ? gathered : nothing, y, plan)
    a = scatter_allocations(x, isroot(context) ? g : nothing, plan)
    b = gather_allocations(isroot(context) ? gathered : nothing, y, plan)
    check(a == 0 && b == 0, "an execution allocated $a (scatter) and $b (gather) bytes ($label)")
end

# A large array with threads on (3 x 2^20 values): right blocks, and the root's allocations bounded by its tasks (at most
# one per thread and a few hundred bytes each), not growing with the number of ranks; none on the other ranks.
let dims = (3, 1024, 1024), layout = CartesianLayout(context, (1024, 1024))
    for schedule in (:batched, :sequential)
        plan = TransferPlan(context, layout, Float64, dims; schedule = schedule, threads = true)
        g = isroot(context) ? reshape(collect(1.0:prod(dims)), dims) : nothing
        x = zeros(local_dims(plan)); h = isroot(context) ? zeros(dims) : nothing
        scatter!(x, g, plan); gather!(h, x, plan)
        xs, ys = local_ranges(layout, r)
        check(x == reshape(collect(1.0:prod(dims)), dims)[:, xs, ys], "large threaded scatter ($schedule)")
        check(!isroot(context) || h == g, "large threaded gather ($schedule)")
        a = scatter_allocations(x, g, plan); b = gather_allocations(h, x, plan)
        limit = isroot(context) ? 2048 * Threads.nthreads() * (schedule === :batched ? 1 : n) : 0
        check(a <= limit && b <= limit, "large threaded $schedule execution allocated $a and $b bytes (limit $limit)")
    end
end

# Blocks of one contiguous run each (every rank owns one y row of a (1, n) grid), 2^21 values per block, threads on: a
# sequential execution copies each block on the calling task, with no allocation on any number of ranks; a batched one
# splits at most one task per block. Just above 2^20 values a copy still runs on one task.
let dims = (1024, 2048, n), layout = CartesianLayout(context, (2048, n); grid = (1, n))
    plan = TransferPlan(context, layout, Float64, dims; schedule = :sequential, threads = true)
    check(plan.run_starts[2] - plan.run_starts[1] == 1, "the blocks are single runs")
    g = isroot(context) ? reshape(collect(1.0:prod(dims)), dims) : nothing
    x = zeros(local_dims(plan)); h = isroot(context) ? zeros(dims) : nothing
    scatter!(x, g, plan); gather!(h, x, plan)
    check(x == reshape(collect(1.0:prod(dims)), dims)[:, :, r+1:r+1], "single-run threaded scatter")
    check(!isroot(context) || h == g, "single-run threaded gather")
    a = scatter_allocations(x, g, plan); b = gather_allocations(h, x, plan)
    check(a == 0 && b == 0, "single-run sequential execution allocated $a and $b bytes on $n ranks")
end
let probe = TransferPlan(serial_context(), CartesianLayout(1, (1, 1)), Float64, (2^20 + 1, 1, 1); threads = true)
    check(DistributedBridge._tasks(probe, 2^20 + 1, 10^6) == 1, "a copy just above 2^20 values uses one task")
    check(DistributedBridge._tasks(probe, 2^22, 1) == 1, "a single run uses one task")
end

# one Vector lent to two plans: p2 is built with it, then it is grown with resize! and p3, which needs more, is built
# with the same Vector; scatters and gathers of the two alternate, each checked against the serial reference
layout = CartesianLayout(context, (8, 6))
p1 = TransferPlan(context, layout, Float64, (2, 8, 6))
shared = Vector{Float64}(undef, max(buffer_length(p1), 1))
p2 = TransferPlan(context, layout, Float64, (2, 8, 6); buffer = isroot(context) ? shared : nothing)
p3_length = isroot(context) && n > 1 ? 3 * 48 : 1                 # what p3 (8, 6, 3) needs on the root, batched
isroot(context) && resize!(shared, max(length(shared), p3_length))
p3 = TransferPlan(context, layout, Float64, (8, 6, 3); axes = (1, 2), buffer = isroot(context) ? shared : nothing)
check(!isroot(context) || n == 1 || (p2.buffer === shared && p3.buffer === shared), "the plans hold the lent Vector")
g2 = reshape(collect(1.0:96.0), 2, 8, 6); g3 = reshape(collect(1.0:144.0), 8, 6, 3)
x2 = zeros(local_dims(p2)); x3 = zeros(local_dims(p3))
for round in 1:3
    scatter!(x2, isroot(context) ? g2 .+ round : nothing, p2)
    check(x2 == block(g2 .+ round, p2, r), "p2 scatter, round $round, with the shared buffer")
    scatter!(x3, isroot(context) ? g3 .* round : nothing, p3)
    check(x3 == block(g3 .* round, p3, r), "p3 scatter, round $round, with the shared buffer")
    y2 = fill(Float64(100r + round), local_dims(p2)); y3 = fill(Float64(-100r - round), local_dims(p3))
    h2 = zeros(2, 8, 6); h3 = zeros(8, 6, 3)
    gather!(isroot(context) ? h2 : nothing, y2, p2)
    gather!(isroot(context) ? h3 : nothing, y3, p3)
    if isroot(context)
        for q in 0:n-1
            xs_, ys_ = local_ranges(layout, q)
            check(all(==(100q + round), h2[:, xs_, ys_]), "p2 gather, round $round, block of rank $q")
            check(all(==(-100q - round), h3[xs_, ys_, :]), "p3 gather, round $round, block of rank $q")
        end
    end
end
# every rank refuses together, and none is left waiting in a later collective of the constructor:
# a buffer too short on the root (DimensionMismatch everywhere)
function refused(f, kind)
    try
        f(); return false
    catch exception
        exception isa kind || rethrow()
        return true
    end
end
check(refused(() -> TransferPlan(context, layout, Float64, (2, 8, 6);
                                 buffer = isroot(context) ? Vector{Float64}(undef, 3) : nothing), DimensionMismatch) == (n > 1),
      "a short buffer on the root")
# arguments of the wrong type on one rank, which a typed signature would reject there alone (a TypeError or MethodError
# before the constructor's reduction): a Float32 buffer on the root, and on the last rank dims as a Vector, axes of
# floats, the schedule as a String, threads as an Int
check(refused(() -> TransferPlan(context, layout, Float64, (2, 8, 6);
                                 buffer = isroot(context) ? zeros(Float32, 96) : nothing), ArgumentError),
      "a Float32 buffer on the root")
last_ = r == n - 1
for (label, make) in (("dims as a Vector", () -> TransferPlan(context, layout, Float64, last_ ? [2, 8, 6] : (2, 8, 6))),
                      ("axes of floats", () -> TransferPlan(context, layout, Float64, (2, 8, 6); axes = last_ ? (2.0, 3.0) : (2, 3))),
                      ("a String schedule", () -> TransferPlan(context, layout, Float64, (2, 8, 6); schedule = last_ ? "batched" : :batched)),
                      ("threads as an Int", () -> TransferPlan(context, layout, Float64, (2, 8, 6); threads = last_ ? 1 : false)))
    check(refused(make, ArgumentError), "$label on the last rank")
end
# two ranks refusing for different reasons at once (a short buffer on the root, axes on the last rank): every rank
# throws the same kind, DimensionMismatch (on one rank, the axes come first: ArgumentError)
check(refused(() -> TransferPlan(context, layout, Float64, (8, 6, 3); axes = r == n - 1 ? (2, 1) : (1, 2),
                                 buffer = isroot(context) ? Vector{Float64}(undef, 3) : nothing),
              n > 1 ? DimensionMismatch : ArgumentError), "different refusals on two ranks")
# an argument refused on one rank only (the last rank's axes)
check(refused(() -> TransferPlan(context, layout, Float64, (8, 6, 3); axes = r == n - 1 ? (2, 1) : (1, 2)), ArgumentError),
      "invalid axes on the last rank only")
# plans created in a different order on different ranks: (6, 8, 6) then (12, 8, 6) on rank 0, the reverse elsewhere.
# The first tags agree, the plans do not: both creations fail on every rank
first_, second_ = r == 0 ? ((6, 8, 6), (12, 8, 6)) : ((12, 8, 6), (6, 8, 6))
for dims in (first_, second_)
    check(refused(() -> TransferPlan(context, layout, Float64, dims), ArgumentError) == (n > 1), "plans created in another order")
end
# the same dims but another schedule, or another element type, on rank 0
check(refused(() -> TransferPlan(context, layout, Float64, (2, 8, 6); schedule = r == 0 ? :sequential : :batched),
              ArgumentError) == (n > 1), "another schedule on rank 0")
check(refused(() -> TransferPlan(context, layout, r == 0 ? Float32 : Float64, (2, 8, 6)), ArgumentError) == (n > 1),
      "another element type on rank 0")
# the failed creations took no tag: a plan created now works
p4 = TransferPlan(context, layout, Float64, (2, 8, 6))
x4 = zeros(local_dims(p4)); scatter!(x4, isroot(context) ? g2 : nothing, p4)
check(x4 == block(g2, p4, r), "a plan created after the refused ones")
# blocks beyond an MPI message's Cint count, and arrays beyond an Int, are refused before anything is allocated
check(refused(() -> TransferPlan(context, layout, Float64, (2^31, 8, 6)), ArgumentError) == (n > 1), "a block beyond Cint")
check(refused(() -> TransferPlan(context, layout, Float64, (2^60, 8, 6)), ArgumentError), "an array beyond an Int")
finalize_parallel!(context)
r == 0 && (println("TRANSFERS_OK ranks=$n"); flush(stdout))
