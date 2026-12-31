# Julia: context, collectives and layouts

```julia
using DistributedBridge

context = initialize_parallel()                  # MPI.COMM_WORLD, MPI initialized if it is not yet
layout = CartesianLayout(context, (nx, ny))      # the (nx, ny) index space over the context's ranks
xs, ys = local_ranges(layout, rank(context))     # what this rank owns
total = global_sum(local_value, context)
finalize_parallel!(context)
```

## Context

A `Context` is the set of processes that communicate and the communicator they use.

| Call | What it gives |
|---|---|
| `initialize_parallel(; comm = nothing, root = 0, threadlevel = :funneled)` | a context on the processes of `comm` (`nothing`: `MPI.COMM_WORLD`) |
| `initialize_parallel(; parallel = false)` | MPI initialized, a single-process context without a communicator |
| `serial_context()` | a single-process context that uses no MPI |
| `rank`, `nranks`, `root`, `isroot`, `isparallel` | this process's rank, the number of ranks, the root rank, whether this is it, whether the context uses MPI |
| `communicator(context)` | the context's own MPI communicator, for MPI calls the library does not make yet |
| `finalize_parallel!(context)` | frees the context's communicator; finalizes MPI when it closes the last open context and a context initialized MPI |
| `finalize_mpi!()` | completes a finalization left pending because the last context was closed off the thread that initialized MPI |

**Communicator and ownership.** A parallel context duplicates the communicator it is given, once, when it is created,
and communicates only on that duplicate. Its messages therefore never match messages of the application or of another
context, even with the same tags. `finalize_parallel!` frees the duplicate and never the caller's communicator.
MPI is finalized only if a context initialized it, and only when the last open context is finalized, so closing the
context that initialized MPI leaves the others working, in whatever order they are closed. If the application called
`MPI.Init` first, MPI stays initialized and the application calls `MPI.Finalize`. Free everything that communicates on a
context before finalizing it.

MPI may be finalized only on the thread that initialized it. At thread levels `serialized` and `multiple` a context
can belong to another thread; when such a context is the last to close, it closes normally and MPI's finalization stays
pending. `finalize_mpi!()` on the initializing thread completes it; otherwise MPI.jl finalizes MPI when the process ends
normally. At these thread levels the application serializes the creation and finalization of contexts across threads
(one at a time): a context created on one thread while another closes the last open context can find MPI already
finalized. An application that creates and finalizes its contexts on one thread, as FFNOML does, is not affected.

**Root.** `root` is the rank that sends and receives the data of root-based operations (object broadcast and gather
here; scatter and gather plans later). It is a property of the data movement only: which rank talks to an external
worker is chosen separately.

**Threads.** MPI is initialized with at least the requested thread level (`:funneled` by default) and is called only
from the thread that created the context: every collective and `finalize_parallel!` throw on any other thread
(`assert_mpi_thread(context)` checks it). Below thread level `serialized`, MPI allows calls only from the thread that
initialized it, so a context is created only there (also when the application initialized MPI), and MPI is finalized
there. Julia threads can run rank-local work between communication calls.

**Failures.** On a multi-rank run, an exception on one rank would leave the others waiting in their next collective.

```julia
with_rank_failure_abort(context; label = "MYAPP_RANK_FAILURE") do
    # work that communicates
end
```

prints `MYAPP_RANK_FAILURE rank=R of N`, the error and its backtrace, and aborts the whole MPI job (`MPI.Abort` on
`MPI.COMM_WORLD`) whenever MPI runs more than one process, also when the context itself has one rank of a larger job.
Call it on the context's thread (it throws on another). A failure in work it starts on other threads aborts the job
when that work is waited for inside it (`fetch`, `wait`, `@sync`), which brings the exception to the context's thread.
`abort_on_rank_failure` called directly on a thread that may not call MPI (below thread level `serialized`, any thread
but the one that initialized MPI) only prints.
The abort goes through `COMM_WORLD` because MPICH ends a process stalled outside MPI only on an abort of `COMM_WORLD`. In
a single-process run it prints and rethrows. `abort_on_rank_failure(exception, backtrace, context; label)` does the same inside an
existing `catch`.

## Collectives

Every rank of the context calls each collective, in the same order. On a serial context each returns its input.

| Call | Result on every rank (unless noted) |
|---|---|
| `barrier(context)` | returns when every rank has called it |
| `broadcast_object(value, context; root)` | `root`'s value (serialized: for metadata) |
| `broadcast_buffer!(buffer, context; root)` | `buffer` overwritten with `root`'s (same size on every rank) |
| `global_sum`, `global_max`, `global_min` | the reduction of a number, or elementwise of an array (a new array) |
| `global_sum!`, `global_max!`, `global_min!` | the elementwise reduction written into the array |
| `any_rank(flag, context)`, `all_ranks(flag, context)` | whether the flag is true on some rank, on every rank |
| `gather_object(value, context; root)` | on `root`, every rank's value in rank order; `nothing` elsewhere |

`root` defaults to the context's root. Agree with `any_rank` or `all_ranks` before any branch that changes which
collectives follow: a decision one rank takes alone can leave the others waiting.

## Cartesian layouts

A `CartesianLayout` splits an `(nx, ny)` index space over a `px × py` grid of ranks. Rank `r` sits at grid
coordinates `(r % px, r ÷ px)` and owns a contiguous block of x and of y indices. Each axis is split as evenly as
possible: of `n` indices over `p` ranks, the first `n % p` get one more, and every rank owns at least one index along
each axis.

```julia
CartesianLayout(context, (nx, ny))                              # grid = :auto
CartesianLayout(context, (nx, ny); grid = :x_slabs, min_columns = 2)
CartesianLayout(context, (nx, ny); grid = (px, py), periodic = (true, false))
CartesianLayout(nranks, (nx, ny); ...)                          # without a context
```

| `grid` | Process grid |
|---|---|
| `:auto` | among the grids with `px * py = nranks`, `px ≤ nx`, `py ≤ ny`: the one with the most nearly square blocks (smallest `abs(log((nx/px)/(ny/py)))`; on a tie the smaller `px`) |
| `:x_slabs` | `(nranks, 1)`: whole y rows per rank, at least `min_columns` x indices each |
| `(px, py)` | that grid (`px * py` must be the number of ranks) |

A layout holds indices only, no communicator and no data, so any rank can ask about any rank:

| Call | Result |
|---|---|
| `global_size(layout)`, `process_grid(layout)`, `nranks(layout)` | `(nx, ny)`, `(px, py)`, `px * py` |
| `coordinates(layout, r)`, `rank_at(layout, (cx, cy))` | grid coordinates of a rank, and back |
| `local_ranges(layout, r)`, `local_size(layout, r)` | the global x and y ranges a rank owns, and their lengths |
| `owner(layout, (i, j))` | the rank that owns global index `(i, j)` |
| `global_index(layout, r, (li, lj))`, `local_index(layout, (i, j))` | local to global index, and global to `(rank, local index)` |
| `neighbour(layout, r, axis, ±1)` | the adjacent rank along an axis; across the edge if that axis is periodic, `nothing` past an open edge |

Indices are 1-based, ranks and grid coordinates 0-based.

## Tests

The serial suite checks the serial context and its collectives, the grid choice on many shapes, that every index has
exactly one owner and that the index maps agree with each other, uneven splits, and neighbours at open and periodic
edges. The MPI workers (`test/mpi/workers`) run, each with a hard timeout:

- `context.jl` on 1–4 ranks, with MPI initialized by the context and (on 1 and 3 ranks) by the caller: the duplicate
  communicator, every collective against values each rank computes alone, from the default and from another root, the
  layouts each rank derives on non-square shapes, and the ownership rules on finalization.
- `split.jl` on 4 ranks: two contexts on the halves of a split `COMM_WORLD`, whose collectives stay within their group,
  with a non-zero root; the caller's communicator still works afterwards.
- `abort.jl`: a failure inside `with_rank_failure_abort` ends every rank, with the labelled message, while the other
  ranks wait in a barrier (2 and 3 ranks) or outside MPI (2 and 4 ranks).
- `split_abort.jl` on 4 ranks split 3 + 1: a failure on the one-rank context, whose rank then keeps waiting, still ends
  the three ranks waiting in a job-wide barrier.
- `lifecycle.jl` on 1 and 2 ranks: two open contexts, the first of which initialized MPI, closed in either order; the
  other keeps working, a third opened in between too, and MPI is finalized only with the last.
- `threads.jl` on 1 and 2 ranks with 2 Julia threads: a collective, a finalization, a new context and the failure
  wrapper on another thread are refused, and `abort_on_rank_failure` there only prints.
- `deferred.jl` on 1 and 2 ranks: at thread level `multiple`, the context of thread 2 closed last leaves MPI's
  finalization pending; `finalize_mpi!` on thread 1 completes it (refused on thread 2), or the process exit does.
- `abort.jl` with `task` on 3 ranks: a failure in a task on another thread, fetched inside the wrapper, aborts the job.

Every MPI worker runs with 2 Julia threads.
