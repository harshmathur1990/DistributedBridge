# A context on a communicator other than COMM_WORLD: COMM_WORLD (4 ranks) split into a group of the even and a group of
# the odd ranks. Each group's context sees only its own ranks, and its collectives run independently of the other
# group's; the caller's communicator stays valid after the contexts are finalized.
using DistributedBridge
import MPI

MPI.Init(threadlevel = :funneled)
world = MPI.COMM_WORLD
w, size = MPI.Comm_rank(world), MPI.Comm_size(world)
size == parse(Int, ARGS[1]) == 4 || error("split.jl runs on 4 ranks")
colour = w % 2
part = MPI.Comm_split(world, colour, w)
context = initialize_parallel(comm = part, root = 1)
check(condition, what) = condition || error("world rank $w: $what")
check(nranks(context) == 2 && rank(context) == w ÷ 2, "the context does not have its group's 2 ranks")
check(MPI.Comm_compare(communicator(context), part) == MPI.CONGRUENT, "not a duplicate of the given communicator")
check(isroot(context) == (rank(context) == 1), "the given root is not the root")
# each group sums its own world ranks: evens 0 + 2, odds 1 + 3
check(global_sum(w, context) == (colour == 0 ? 2 : 4), "a collective reached the other group")
check(broadcast_object(w, context) == (colour == 0 ? 2 : 3), "broadcast_object from the given root")
try
    initialize_parallel(comm = part, root = 2)
    error("world rank $w: a root outside the communicator was accepted")
catch exception
    exception isa ArgumentError || rethrow()
end
layout = CartesianLayout(context, (3, 4); grid = (1, 2))
check(local_ranges(layout, rank(context)) == (1:3, (rank(context) == 0 ? (1:2) : (3:4))), "layout of the group")
finalize_parallel!(context)
check(!MPI.Finalized(), "the context finalized MPI it did not initialize")
check(MPI.Allreduce(1, +, part) == 2, "the caller's communicator was freed")
MPI.free(part)
MPI.Barrier(world)
w == 0 && (println("SPLIT_OK ranks=$size groups=2"); flush(stdout))
MPI.Finalize()
