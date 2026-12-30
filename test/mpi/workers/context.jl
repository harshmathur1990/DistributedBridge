# The context and its collectives on every rank of COMM_WORLD, on exactly the number of ranks given as the first
# argument: the duplicated communicator, every collective against values each rank can compute alone (from the default
# and from another root), the layouts each rank derives, and the ownership rules (MPI initialized by the context, and
# finalized by it, or not).
using DistributedBridge
import MPI

requested = parse(Int, ARGS[1])
owner_mode = get(ARGS, 2, "context")          # "context": the context initializes MPI; "caller": the worker does
owner_mode == "caller" && MPI.Init(threadlevel = :funneled)
context = initialize_parallel()
r, n = rank(context), nranks(context)
n == requested || error("started on $n ranks, not the $requested requested")
check(condition, what) = condition || error("rank $r: $what")

# the context communicates on its own duplicate of COMM_WORLD: same group, different communicator
comm = communicator(context)
check(MPI.Comm_compare(comm, MPI.COMM_WORLD) == MPI.CONGRUENT, "the communicator is not a congruent duplicate")
check(isparallel(context) && root(context) == 0 && isroot(context) == (r == 0), "rank, root or isroot")
check(r == MPI.Comm_rank(MPI.COMM_WORLD), "rank differs from COMM_WORLD's")

# collectives, each against what every rank can compute alone
barrier(context)
check(global_sum(r, context) == n * (n - 1) ÷ 2, "global_sum")
check(global_max(r, context) == n - 1 && global_min(r, context) == 0, "global_max/min")
values = [r, 10r, -r]
summed = global_sum(values, context)
check(summed == [n * (n - 1) ÷ 2, 10 * (n * (n - 1) ÷ 2), -(n * (n - 1) ÷ 2)] && values == [r, 10r, -r], "global_sum of an array")
check(global_max!(copy(values), context) == [n - 1, 10(n - 1), 0], "global_max!")
check(global_min!(copy(values), context) == [0, 0, -(n - 1)], "global_min!")
check(global_sum!(fill(1.5, 2), context) == fill(1.5n, 2), "global_sum!")
check(any_rank(r == n - 1, context) && !any_rank(false, context), "any_rank")
check(all_ranks(true, context) && all_ranks(r >= 0, context) && (n == 1 || !all_ranks(r == 0, context)), "all_ranks")
check(broadcast_object(r == 0 ? (tag = "root", data = [1, 2]) : nothing, context) == (tag = "root", data = [1, 2]),
      "broadcast_object from the context's root")
last_rank = n - 1
check(broadcast_object(r == last_rank ? "last" : "other", context; root = last_rank) == "last", "broadcast_object from another root")
buffer = r == 0 ? collect(1.0:4.0) : zeros(4)
broadcast_buffer!(buffer, context)
check(buffer == collect(1.0:4.0), "broadcast_buffer!")
buffer = fill(r, 3); broadcast_buffer!(buffer, context; root = last_rank)
check(buffer == fill(last_rank, 3), "broadcast_buffer! from another root")
gathered = gather_object((rank = r, host = gethostname()), context)
check(r == 0 ? [g.rank for g in gathered] == collect(0:n-1) : gathered === nothing, "gather_object to the root")
gathered = gather_object(r^2, context; root = last_rank)
check(r == last_rank ? gathered == [k^2 for k in 0:n-1] : gathered === nothing, "gather_object to another root")
try
    broadcast_object(1, context; root = n)
    error("rank $r: a root outside the context was accepted")
catch exception
    exception isa ArgumentError || rethrow()
end

# layouts: each rank derives the same decomposition, and the owned blocks tile the index space (non-square, uneven)
for shape in ((7, 5), (5, 11), (n, 1)), grid in (:auto, :x_slabs)
    grid === :x_slabs && shape[1] < n && continue
    layout = CartesianLayout(context, shape; grid = grid)
    xs, ys = local_ranges(layout, r)
    counts = zeros(Int, shape); counts[xs, ys] .= 1
    check(global_sum(counts, context) == ones(Int, shape), "the blocks of $shape on grid $grid do not tile it")
    check(broadcast_object(process_grid(layout), context) == process_grid(layout), "ranks disagree on the grid")
end

# ownership: the context frees its duplicate; it finalizes MPI only when it initialized it
rank0 = r == 0
finalize_parallel!(context)
finalize_parallel!(context)                               # a second call does nothing
check(context.comm === nothing, "the communicator was not freed")
if owner_mode == "caller"
    check(!MPI.Finalized(), "the context finalized MPI it did not initialize")
    MPI.Barrier(MPI.COMM_WORLD)                           # the caller's communicator still works
    MPI.Finalize()
else
    check(MPI.Finalized(), "the context did not finalize MPI it initialized")
end
rank0 && (println("CONTEXT_OK ranks=$n owner=$owner_mode"); flush(stdout))
