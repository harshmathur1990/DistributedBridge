# Julia: scatter and gather plans

A `TransferPlan` moves an array between the root of a context and its blocks on every rank of a `CartesianLayout`:
`scatter!` from the root to the ranks, `gather!` back. It is built once and executed many times without allocating.

```julia
layout = CartesianLayout(context, (nx, ny))
plan = TransferPlan(context, layout, Float64, (n, nx, ny); axes = (2, 3))   # n values per column
local_array = zeros(local_dims(plan))                                        # (n, lx, ly) on this rank
scatter!(local_array, isroot(context) ? global_array : nothing, plan)
gather!(isroot(context) ? global_array : nothing, local_array, plan)
```

## The array

`dims` is the global size, and `axes = (ax, ay)` the two dimensions the layout decomposes (`ax < ay`, by default the
last two; `(dims[ax], dims[ay])` must be the layout's global size). Every other dimension stays whole on every rank, so
`(n, nx, ny)` fields and `(n, nx, ny, levels)` level stacks, with `axes = (2, 3)`, use the same plan type. Rank `r`'s
local array has size `local_dims(plan, r)`: `dims` with `lx`, `ly` (its block) in place of `nx`, `ny`. Arrays are dense
and column-major, of the plan's element type.

## Messages

The root sends to (scatter) or receives from (gather) every other rank in rank order, one message per rank, each holding
the rank's block in the order of its local array, so a non-root rank sends or receives its local array as it is.

| `schedule` | The root | Its buffer |
|---|---|---|
| `:batched` (default) | packs every block, then posts all messages and waits for them | the whole array |
| `:sequential` | packs and sends (or receives and unpacks) one block at a time, blocking | the largest block |

The other ranks need no buffer. `buffer = v` lends the root a `Vector` of at least `buffer_length(plan)` elements for
packing, which several plans may share: an execution finishes before it returns. `threads = true` packs and unpacks on
the root with Julia threads: one task per 2²⁰ values copied (rounded down), at most one per thread and per contiguous run
of the copy. Tasks take whole runs, so 2²⁰ values per task holds on average, not for each task (three runs of 750 000
values on two tasks: 1 500 000 and 750 000). A copy of fewer than 2·2²⁰ values, or a single run, stays on the calling task
without allocating; a larger one allocates its tasks (a few hundred bytes each). A batched execution copies every
rank's block in one loop split over the tasks, so the tasks, and what they allocate, do not grow with the number of
ranks; a sequential one splits each block's copy. The plan keeps
the lent `Vector`, not its memory, so its owner may grow it with `resize!` for another plan; if it has shrunk below the
plan's need, the root aborts the job at the next execution, since the other ranks are already waiting for it.

Each plan reserves its own MPI tag from the context when it is created. Creating a plan is collective: every rank
creates the same plans, with the same arguments, in the same order. The ranks compare, in one reduction, the first free
tag and a digest of the plan (element type, `dims`, `axes`, the layout's size, grid and periodicity, the root and the
schedule), so plans created in another order, or with other arguments, on some rank fail on every rank; the tag is
taken only when they agree, so a refused creation leaves the context usable. Every argument check runs before any rank
throws: an argument refused on one rank (a buffer too short on the root, axes that do not fit, or an argument of the
wrong type, such as a `Vector{Float32}` buffer for a `Float64` plan: the constructor types only the context and checks
the rest itself, so no `TypeError` or `MethodError` can stop one rank before the reduction) fails the creation on every
rank, never leaving the others in a later collective. Every rank throws the same kind of exception: `DimensionMismatch`
if some rank's problem is one, else `ArgumentError`; a rank whose own problem is of that kind throws it, the others name
the refusing rank.

Each rank's block travels as one MPI message, whose count MPI takes as a `Cint`: a block of more than
`typemax(Cint)` elements (2³¹ − 1) is refused at creation (decompose over more ranks, or split the array). The sizes
are computed with checked arithmetic, so an array whose element count overflows an `Int` is refused too.

Executing a plan is collective too. Once a rank is inside an execution the others may already be waiting for it, so a
check that fails there aborts the job (on more than one rank) instead of throwing on that rank alone: an array of the
wrong size or element type (the root's global array, any rank's local array), or a shared buffer shrunk below the plan's
need. On one rank these only throw.

## Adjoint

The gather is the adjoint of the scatter: summed over the ranks, `⟨scatter(x), y⟩` equals `⟨x, gather(y)⟩` on the
root. The tests check this identity.

## Tests

The serial suite runs both on a serial context, with the decomposed axes at the end and inside the array, and checks
the argument errors and the tag reservation. `test/mpi/workers/transfers.jl` runs on 1–4 ranks: scatter and gather
against each rank's block of the global array, for both schedules, Float64 and Int32, threaded and not, the decomposed
axes at the end and inside, uneven blocks; the dot-product identity; no allocation in an execution after a warm-up;
one `Vector` lent to two plans, grown between their creations, with their scatters and gathers alternating; and
creations refused on every rank together (a short root buffer, an argument refused on one rank only, arguments of the
wrong type on one rank (a Float32 buffer on the root, dims, axes, schedule, threads), two ranks refusing for different
reasons (every rank throws the same kind), plans created in
another order or with another schedule or element type on one rank, a block beyond a `Cint`, an array beyond an `Int`),
after which the context still creates working plans. `transfers_shrunk.jl` shrinks a shared buffer after its plan was
created, and `transfers_invalid.jl` passes a wrong-sized global array on the root, or local array on the last rank, to a
scatter and to a gather; the failing rank's abort must end the job, not leave it to the timeout.
