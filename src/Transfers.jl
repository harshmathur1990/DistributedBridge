# Moving an array between the root and its blocks on every rank of a Cartesian layout: scatter (root -> ranks) and
# gather (ranks -> root), planned once and executed many times.

"""
    TransferPlan(context, layout, T, dims; axes = (length(dims) - 1, length(dims)), schedule = :batched,
                 buffer = nothing, threads = false)

Scatter and gather of an array of element type `T` and global size `dims` whose dimensions `axes = (ax, ay)` (`ax <
ay`) are decomposed by `layout` (`(dims[ax], dims[ay]) == global_size(layout)`): rank `r` holds the block
`local_ranges(layout, r)` of those two dimensions and every index of the others. The local array of rank `r` has size
[`local_dims`](@ref)`(plan, r)`. Every other dimension stays whole, so `(n, nx, ny)` with `axes = (2, 3)` and
`(n, nx, ny, levels)` with `axes = (2, 3)` are both covered.

The root of the context sends to and receives from the other ranks in rank order, one message per rank, each rank's
block contiguous in the order of its local array. `schedule`:
- `:batched` — the root packs every block into one buffer and posts all its messages before waiting for them. The root
  needs a buffer of the whole array.
- `:sequential` — the root packs, sends (or receives and unpacks) one block at a time with blocking calls. The root
  needs a buffer of the largest block only.

`buffer`: a `Vector{T}` of at least [`buffer_length`](@ref) elements the root uses for packing, which several plans
may share (each execution finishes before it returns); `nothing`: the plan allocates its own on the root. The plan
keeps the `Vector` itself, not its memory: the owner may grow it with `resize!` for another plan. Every execution checks
that it is still long enough; if it has shrunk, the root aborts the job (the other ranks are already waiting for it). The other
ranks need none. `threads = true` packs and unpacks on the root with Julia threads: one task per 2²⁰ values copied,
rounded down, at most one per thread and per contiguous run. Tasks take whole runs, so 2²⁰ values per task holds on
average, not for every task (three runs of 750 000 values on two tasks give one 1 500 000 and the other 750 000).
Copies of fewer than 2·2²⁰ values, and single runs, stay on the calling task and allocate nothing; larger ones allocate
their tasks (a few hundred bytes each). A batched execution copies all the blocks in one split loop, so its tasks do not
grow with the number of ranks.

Creating a plan is collective: every rank of the context creates the same plans, with the same arguments, in the same
order (each reserves its own MPI tag). The ranks compare a digest of each plan (element type, `dims`, `axes`, the
layout's size, grid and periodicity, the root, the schedule and the tag); an argument refused on one rank (also one of
the wrong type: the constructor checks the types itself), or a plan that differs between ranks, fails the creation on
every rank, with the same kind of exception everywhere (`DimensionMismatch` if some rank's problem is one, else
`ArgumentError`). Each rank's block is one MPI message, so it may hold at most
`typemax(Cint)` elements; a larger block is refused (decompose over more ranks, or split the array). Executions are
collective too: an array of the wrong size or element type, found once the other ranks may be waiting in the execution,
aborts the job (on more than one rank), as a shrunk buffer does.

The gather is the adjoint of the scatter: `⟨scatter(x), y⟩`, summed over the ranks, equals `⟨x, gather(y)⟩` on the root.
"""
struct TransferPlan{T,N}
    context::Context
    layout::CartesianLayout
    dims::NTuple{N,Int}
    local_dims::NTuple{N,Int}       # this rank's block
    axes::NTuple{2,Int}
    outer::NTuple{3,Int}            # (A, B, C): the products of the dimensions before ax, between ax and ay, after ay
    counts::Vector{Int}             # elements of each rank's block
    offsets::Vector{Int}            # where each rank's block starts in the packed buffer (batched)
    run_starts::Vector{Int}         # the first run of each rank's block among all blocks' runs, and the total (n + 1)
    schedule::Symbol
    buffer::Vector{T}               # the root's packing buffer; empty elsewhere
    requests::Vector{MPI.Request}   # one per rank, reused by every batched execution
    datatype::MPI.Datatype
    tag::Int
    threads::Bool
end

# Only the context is typed: an argument of the wrong type on one rank must reach the collective refusal, not throw a
# MethodError or TypeError on that rank alone before it (the other ranks would wait for it in the constructor's
# reduction). `axes = nothing` is the default, the last two dimensions.
function TransferPlan(context::Context, layout, T, dims; axes = nothing, schedule = :batched, buffer = nothing,
                      threads = false)
    problem = _argument_problem(layout, T, dims, axes, schedule, buffer, threads)
    problem === nothing || _agree_or_throw(problem, context)          # throws, on every rank
    d = Tuple(Int(x) for x in dims)
    a = axes === nothing ? (length(d) - 1, length(d)) : (Int(axes[1]), Int(axes[2]))
    return _transfer_plan(context, layout, T, d, a, schedule, buffer, threads)
end

# The first argument of the wrong type, or nothing
function _argument_problem(layout, T, dims, axes, schedule, buffer, threads)
    layout isa CartesianLayout || return ArgumentError("the layout must be a CartesianLayout, not $(typeof(layout))")
    T isa Type || return ArgumentError("the element type must be a type, not $(repr(T))")
    dims isa Tuple && !isempty(dims) && all(x -> x isa Integer && typemin(Int) <= x <= typemax(Int), dims) ||
        return ArgumentError("dims must be a tuple of integers, not $(repr(dims))")
    axes === nothing || axes isa Tuple{Integer,Integer} && all(x -> typemin(Int) <= x <= typemax(Int), axes) ||
        return ArgumentError("axes must be a tuple of two integers, not $(repr(axes))")
    schedule isa Symbol || return ArgumentError("schedule must be a Symbol (:batched or :sequential), not $(repr(schedule))")
    buffer === nothing || buffer isa Vector{T} ||
        return ArgumentError("the buffer must be nothing or a Vector{$T}, not a $(typeof(buffer))")
    threads isa Bool || return ArgumentError("threads must be a Bool, not $(repr(threads))")
    return nothing
end

function _transfer_plan(context::Context, layout::CartesianLayout, ::Type{T}, dims::Dims{N}, (ax, ay)::NTuple{2,Int},
                        schedule::Symbol, buffer::Union{Nothing,Vector{T}}, threads::Bool) where {T,N}
    # every check is made before any rank throws: one reduction tells each rank whether some rank refused, and which
    # kind of error to throw, so none is left waiting in a later collective of the constructor
    problem, counts = _plan_problem(context, layout, T, dims, ax, ay, schedule)
    needed = problem !== nothing ? 0 : schedule === :batched ? sum(counts) : maximum(counts)
    uses_buffer = isroot(context) && nranks(context) > 1
    if problem === nothing && uses_buffer && buffer !== nothing && length(buffer) < needed
        problem = DimensionMismatch("the root's buffer of $(length(buffer)) elements for $needed")
    end
    _agree_or_throw(problem, context)
    outer = (prod(dims[1:ax-1]; init = 1), prod(dims[ax+1:ay-1]; init = 1), prod(dims[ay+1:end]; init = 1))
    offsets = cumsum([0; counts[1:end-1]])
    run_starts = cumsum([0; [outer[2] * local_size(layout, r)[2] * outer[3] for r in 0:nranks(layout)-1]])
    grid, periodic = process_grid(layout), layout.periodic
    descriptor = _digest(string(T), sizeof(T), N, dims..., ax, ay, global_size(layout)..., grid..., periodic...,
                         root(context), String(schedule))
    tag = _reserve_tags!(context, 1, descriptor)
    packing = !uses_buffer ? T[] : buffer === nothing ? Vector{T}(undef, needed) : buffer
    lx, ly = local_size(layout, rank(context))
    mine = ntuple(d -> d == ax ? lx : d == ay ? ly : dims[d], N)
    return TransferPlan{T,N}(context, layout, dims, mine, (ax, ay), outer, counts, offsets, run_starts, schedule, packing,
                             [MPI.Request() for _ in 1:nranks(context)], MPI.Datatype(T), tag, threads)
end

# The first argument this rank refuses (an exception, not thrown) or nothing, and the elements of every rank's block.
# The block sizes are computed with checked arithmetic; on more than one rank each block is one MPI message, whose count
# MPI takes as a Cint.
function _plan_problem(context::Context, layout::CartesianLayout, ::Type{T}, dims::Dims{N}, ax::Int, ay::Int,
                       schedule::Symbol) where {T,N}
    1 <= ax < ay <= N || return ArgumentError("axes ($ax, $ay) must be two increasing dimensions of $dims"), Int[]
    (dims[ax], dims[ay]) == global_size(layout) ||
        return DimensionMismatch("dimensions ($ax, $ay) of $dims are not the layout's $(global_size(layout))"), Int[]
    nranks(layout) == nranks(context) ||
        return ArgumentError("the layout has $(nranks(layout)) ranks, the context $(nranks(context))"), Int[]
    schedule in (:batched, :sequential) || return ArgumentError("schedule must be :batched or :sequential"), Int[]
    isbitstype(T) || return ArgumentError("the element type $T is not a bits type"), Int[]
    all(>=(0), dims) || return ArgumentError("negative dimension in $dims"), Int[]
    counts = Vector{Int}(undef, nranks(layout))
    try
        others = foldl(Base.checked_mul, (dims[d] for d in 1:N if d != ax && d != ay); init = 1)
        for r in 0:nranks(layout)-1
            counts[r+1] = Base.checked_mul(others, Base.checked_mul(local_size(layout, r)...))
        end
        foldl(Base.checked_add, counts; init = 0)          # the batched buffer
    catch exception
        exception isa OverflowError || rethrow()
        return ArgumentError("the array $dims has more elements than an Int holds"), Int[]
    end
    largest = maximum(counts)
    nranks(context) > 1 && largest > typemax(Cint) && return ArgumentError(
        "a rank's block of $largest elements exceeds the $(typemax(Cint)) an MPI message holds: decompose over more " *
        "ranks, or split the array"), Int[]
    return nothing, counts
end

# Throws on every rank when some rank has a problem (one reduction; none on a serial context). The reduction picks one
# kind of exception (DimensionMismatch over ArgumentError) and the lowest rank with a problem of that kind; every rank
# throws that kind: its own exception when it is of that kind, else one naming that rank (and its own problem, if any).
# `what`: the kind of plan, for the message.
function _agree_or_throw(problem, context::Context; what::String = "TransferPlan")
    n, base = nranks(context), nranks(context) + 1
    kind = problem === nothing ? 0 : problem isa DimensionMismatch ? 2 : 1
    code = kind == 0 ? 0 : kind * base + (n - rank(context))
    agreed = global_max(code, context)
    agreed == 0 && return nothing
    chosen = agreed ÷ base
    kind == chosen && throw(problem)
    message = "rank $(n - agreed % base) refused the $what" * (problem === nothing ? "" : "; this rank: $(problem.msg)")
    throw(chosen == 2 ? DimensionMismatch(message) : ArgumentError(message))
end

"""The size of rank `r`'s local array (default: this rank's)."""
local_dims(plan::TransferPlan) = plan.local_dims
function local_dims(plan::TransferPlan{T,N}, r::Integer) where {T,N}
    lx, ly = local_size(plan.layout, r)
    return ntuple(d -> d == plan.axes[1] ? lx : d == plan.axes[2] ? ly : plan.dims[d], N)
end

"""The elements a shared packing buffer of the plan must hold on the root (0 on the other ranks and on one rank)."""
buffer_length(plan::TransferPlan) =
    !isroot(plan.context) || nranks(plan.context) == 1 ? 0 :
    plan.schedule === :batched ? sum(plan.counts) : maximum(plan.counts)

"""
    scatter!(local_array, global_array, plan) -> local_array

Every rank's block of the root's `global_array` (size `dims`; ignored, and may be `nothing`, on the other ranks) into its
`local_array` (size `local_dims(plan)`).
"""
function scatter!(local_array, global_array, plan::TransferPlan)
    context = plan.context
    _check_local(local_array, plan)
    if nranks(context) == 1
        _check_global(global_array, plan)
        return copyto!(local_array, global_array)
    end
    comm = _comm(context)
    if !isroot(context)
        MPI.Recv!(local_array, comm; source = root(context), tag = plan.tag)
        return local_array
    end
    _check_global(global_array, plan)
    _check_buffer(plan)
    me = rank(context)
    if plan.schedule === :batched
        _pack_all!(plan.buffer, global_array, plan, true)
        for r in 0:nranks(context)-1
            r == me || _post!(plan, comm, r, true)
        end
        copyto!(local_array, 1, plan.buffer, plan.offsets[me+1] + 1, plan.counts[me+1])
        _wait_all(plan)
    else
        for r in 0:nranks(context)-1
            if r == me
                _pack!(local_array, 0, global_array, plan, r, true)
            else
                _pack!(plan.buffer, 0, global_array, plan, r, true)
                MPI.Send(view(plan.buffer, 1:plan.counts[r+1]), comm; dest = r, tag = plan.tag)
            end
        end
    end
    return local_array
end

"""
    gather!(global_array, local_array, plan) -> global_array

Every rank's `local_array` into its block of the root's `global_array` (ignored, and may be `nothing`, on the other
ranks). The adjoint of [`scatter!`](@ref).
"""
function gather!(global_array, local_array, plan::TransferPlan)
    context = plan.context
    _check_local(local_array, plan)
    if nranks(context) == 1
        _check_global(global_array, plan)
        return copyto!(global_array, local_array)
    end
    comm = _comm(context)
    if !isroot(context)
        MPI.Send(local_array, comm; dest = root(context), tag = plan.tag)
        return global_array
    end
    _check_global(global_array, plan)
    _check_buffer(plan)
    me = rank(context)
    if plan.schedule === :batched
        for r in 0:nranks(context)-1
            r == me || _post!(plan, comm, r, false)
        end
        copyto!(plan.buffer, plan.offsets[me+1] + 1, local_array, 1, plan.counts[me+1])
        _wait_all(plan)
        _pack_all!(plan.buffer, global_array, plan, false)
    else
        for r in 0:nranks(context)-1
            if r == me
                _pack!(local_array, 0, global_array, plan, r, false)
            else
                MPI.Recv!(view(plan.buffer, 1:plan.counts[r+1]), comm; source = r, tag = plan.tag)
                _pack!(plan.buffer, 0, global_array, plan, r, false)
            end
        end
    end
    return global_array
end

# The non-blocking send (or receive) of rank r's part of the packing buffer, into the plan's own request. MPI.jl's
# Isend and Irecv! attach the buffer to the request to keep it alive, which allocates each time; the plan keeps its
# buffer alive itself, so the call goes to MPI directly.
function _post!(plan::TransferPlan, comm::MPI.Comm, r::Int, send::Bool)
    offset, count = plan.offsets[r+1], plan.counts[r+1]
    GC.@preserve plan begin
        data = pointer(plan.buffer, offset + 1)
        send ? MPI.API.MPI_Isend(data, count, plan.datatype, r, plan.tag, comm, plan.requests[r+1]) :
               MPI.API.MPI_Irecv(data, count, plan.datatype, r, plan.tag, comm, plan.requests[r+1])
    end
    return nothing
end

function _wait_all(plan::TransferPlan)
    me = rank(plan.context)
    for r in 0:nranks(plan.context)-1
        r == me || MPI.Wait(plan.requests[r+1])
    end
    return nothing
end

# The checks of an execution. A rank checks its arrays once the others may already wait for it in the execution (a
# rank that throws there leaves them waiting), so on more than one rank a failed check aborts the job, as one rank alone
# cannot tell the others; on one rank it only throws.
function _check_local(local_array, plan::TransferPlan{T}) where T
    local_array isa DenseArray{T} ||
        _fail(ArgumentError("the local array must be a dense array of element type $T, not $(typeof(local_array))"), plan)
    size(local_array) == plan.local_dims ||
        _fail(DimensionMismatch("local array of size $(size(local_array)), not $(plan.local_dims)"), plan)
    return nothing
end

function _check_global(global_array, plan::TransferPlan{T}) where T
    global_array isa DenseArray{T} ||
        _fail(ArgumentError("the root needs a dense global array of element type $T, not $(typeof(global_array))"), plan)
    size(global_array) == plan.dims ||
        _fail(DimensionMismatch("global array of size $(size(global_array)), not $(plan.dims)"), plan)
    return nothing
end

# only the root packs, so only it can find its shared buffer shrunk
function _check_buffer(plan::TransferPlan)
    length(plan.buffer) >= buffer_length(plan) && return nothing
    _fail(DimensionMismatch("the root's packing buffer shrank to $(length(plan.buffer)) of $(buffer_length(plan)) elements"), plan)
end

@noinline function _fail(failure, plan::TransferPlan)
    nranks(plan.context) > 1 && abort_on_rank_failure(failure, backtrace(), plan.context; label = "TRANSFER_PLAN_FAILURE")
    throw(failure)
end

# Packing with Julia threads (`threads = true`): one task per `_VALUES_PER_TASK` values copied (rounded down), at most one
# per thread and per contiguous run. The tasks split the runs, not the values, so `_VALUES_PER_TASK` per task holds on
# average only. A copy below twice that, or of a single run, stays on the calling task and allocates nothing; a larger one
# allocates its tasks (a few hundred bytes each), as many for a batched execution on any number of ranks, since all the
# blocks are copied in one split loop.
const _VALUES_PER_TASK = 1 << 20

_tasks(plan::TransferPlan, values::Int, runs::Int) =
    plan.threads ? clamp(min(fld(values, _VALUES_PER_TASK), runs), 1, Threads.nthreads()) : 1

# rank r's block: (A, B, nx, ny, x0, y0, lx, ly) for _copy_run!
function _block_shape(plan::TransferPlan, r::Int)
    A, B, _ = plan.outer
    nx, ny = global_size(plan.layout)
    xs, ys = local_ranges(plan.layout, r)
    return (A, B, nx, ny, first(xs) - 1, first(ys) - 1, length(xs), length(ys))
end

# Copies rank r's block between the global array and `packed` from offset `offset` (its local array's order):
# pack = true global -> packed, false packed -> global. Runs of A·lx elements are contiguous in both.
function _pack!(packed::DenseArray, offset::Int, global_array::DenseArray, plan::TransferPlan, r::Int, pack::Bool)
    shape = _block_shape(plan, r)
    runs = plan.run_starts[r+2] - plan.run_starts[r+1]
    tasks = _tasks(plan, plan.counts[r+1], runs)
    if tasks == 1
        for k in 0:runs-1
            _copy_run!(packed, offset, global_array, shape, k, pack)
        end
    else
        chunk = cld(runs, tasks)
        @sync for t in 0:tasks-1
            lo, hi = t * chunk, min(runs, (t + 1) * chunk) - 1
            lo <= hi && Threads.@spawn for k in lo:hi
                _copy_run!(packed, offset, global_array, shape, k, pack)
            end
        end
    end
    return nothing
end

# Every rank's block between the global array and the packed buffer (batched, each block at its offset): one loop over
# the runs of all the blocks, split over the tasks once.
function _pack_all!(packed::DenseArray, global_array::DenseArray, plan::TransferPlan, pack::Bool)
    total = plan.run_starts[end]
    tasks = _tasks(plan, plan.offsets[end] + plan.counts[end], total)
    if tasks == 1
        _copy_runs!(packed, global_array, plan, 0, total - 1, pack)
    else
        chunk = cld(total, tasks)
        @sync for t in 0:tasks-1
            lo, hi = t * chunk, min(total, (t + 1) * chunk) - 1
            lo <= hi && Threads.@spawn _copy_runs!(packed, global_array, plan, lo, hi, pack)
        end
    end
    return nothing
end

# runs lo..hi (0-based) among all the blocks' runs, in rank order
function _copy_runs!(packed, global_array, plan::TransferPlan, lo::Int, hi::Int, pack::Bool)
    lo > hi && return nothing
    r = searchsortedlast(plan.run_starts, lo) - 1
    shape = _block_shape(plan, r)
    for k in lo:hi
        while k >= plan.run_starts[r+2]
            r += 1; shape = _block_shape(plan, r)
        end
        _copy_run!(packed, plan.offsets[r+1], global_array, shape, k - plan.run_starts[r+1], pack)
    end
    return nothing
end

# run k = b + B (jl + ly c) of a block (0-based b, jl, c): A·lx contiguous elements in the local and the global array
@inline function _copy_run!(packed, offset, global_array, shape, k, pack)
    A, B, nx, ny, x0, y0, lx, ly = shape
    b = k % B; t = k ÷ B; jl = t % ly; c = t ÷ ly
    run = A * lx
    g = 1 + A * (x0 + nx * (b + B * ((y0 + jl) + ny * c)))
    p = offset + 1 + run * k
    pack ? copyto!(packed, p, global_array, g, run) : copyto!(global_array, g, packed, p, run)
    return nothing
end
