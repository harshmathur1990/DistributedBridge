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
ranks need none. `threads = true` packs and unpacks on the root with Julia threads (faster for large arrays; each
execution then allocates its tasks).

Creating a plan is collective: every rank of the context creates the same plans in the same order (each reserves its
own MPI tag). Executions are collective too.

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
    schedule::Symbol
    buffer::Vector{T}               # the root's packing buffer; empty elsewhere
    requests::Vector{MPI.Request}   # one per rank, reused by every batched execution
    datatype::MPI.Datatype
    tag::Int
    threads::Bool
end

function TransferPlan(context::Context, layout::CartesianLayout, ::Type{T}, dims::Dims{N};
                      axes::NTuple{2,Integer} = (length(dims) - 1, length(dims)), schedule::Symbol = :batched,
                      buffer::Union{Nothing,Vector{T}} = nothing, threads::Bool = false) where {T,N}
    ax, ay = Int.(axes)
    1 <= ax < ay <= length(dims) || throw(ArgumentError("axes $axes must be two increasing dimensions of $dims"))
    (dims[ax], dims[ay]) == global_size(layout) ||
        throw(DimensionMismatch("dimensions $axes of $dims are not the layout's $(global_size(layout))"))
    nranks(layout) == nranks(context) ||
        throw(ArgumentError("the layout has $(nranks(layout)) ranks, the context $(nranks(context))"))
    schedule in (:batched, :sequential) || throw(ArgumentError("schedule must be :batched or :sequential"))
    outer = (prod(dims[1:ax-1]; init = 1), prod(dims[ax+1:ay-1]; init = 1), prod(dims[ay+1:end]; init = 1))
    counts = [prod(outer) * prod(local_size(layout, r)) for r in 0:nranks(layout)-1]
    offsets = cumsum([0; counts[1:end-1]])
    needed = schedule === :batched ? sum(counts) : maximum(counts)
    uses_buffer = isroot(context) && nranks(context) > 1
    # only the root checks its buffer: every rank learns the verdict before any throws, so none is left in a collective
    short = uses_buffer && buffer !== nothing && length(buffer) < needed
    any_rank(short, context) && throw(DimensionMismatch(short ? "buffer of $(length(buffer)) for $needed elements" :
                                                                "the root's buffer is too short"))
    packing = !uses_buffer ? T[] : buffer === nothing ? Vector{T}(undef, needed) : buffer
    tag = _reserve_tags!(context, 1)
    lx, ly = local_size(layout, rank(context))
    mine = ntuple(d -> d == ax ? lx : d == ay ? ly : dims[d], N)
    return TransferPlan{T,N}(context, layout, dims, mine, (ax, ay), outer, counts, offsets, schedule, packing,
                             [MPI.Request() for _ in 1:nranks(context)], MPI.Datatype(T), tag, threads)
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
function scatter!(local_array::DenseArray{T}, global_array, plan::TransferPlan{T}) where T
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
        for r in 0:nranks(context)-1
            _pack!(plan.buffer, plan.offsets[r+1], global_array, plan, r, true)
        end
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
function gather!(global_array, local_array::DenseArray{T}, plan::TransferPlan{T}) where T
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
        for r in 0:nranks(context)-1
            _pack!(plan.buffer, plan.offsets[r+1], global_array, plan, r, false)
        end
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

function _check_local(local_array, plan::TransferPlan)
    size(local_array) == plan.local_dims ||
        throw(DimensionMismatch("local array of size $(size(local_array)), not $(plan.local_dims)"))
    return nothing
end

# Only the root packs, so only it can find its shared buffer shrunk, inside an execution the others have entered: it
# aborts the job (on more than one process) rather than leave them waiting
function _check_buffer(plan::TransferPlan)
    length(plan.buffer) >= buffer_length(plan) && return nothing
    failure = DimensionMismatch("the root's packing buffer shrank to $(length(plan.buffer)) of $(buffer_length(plan)) elements")
    abort_on_rank_failure(failure, backtrace(), plan.context; label = "TRANSFER_PLAN_FAILURE")
    throw(failure)
end

function _check_global(global_array, plan::TransferPlan{T}) where T
    global_array isa DenseArray{T} || throw(ArgumentError("the root needs a dense global array of element type $T"))
    size(global_array) == plan.dims ||
        throw(DimensionMismatch("global array of size $(size(global_array)), not $(plan.dims)"))
    return nothing
end

# Copies rank r's block between the global array and `packed` from offset `offset` (its local array's order):
# pack = true global -> packed, false packed -> global. Runs of A·lx elements are contiguous in both.
function _pack!(packed::DenseArray, offset::Int, global_array::DenseArray, plan::TransferPlan, r::Int, pack::Bool)
    A, B, C = plan.outer
    nx, ny = global_size(plan.layout)
    xs, ys = local_ranges(plan.layout, r)
    shape = (A, B, nx, ny, first(xs) - 1, first(ys) - 1, length(xs), length(ys))
    runs = B * length(ys) * C
    if plan.threads && runs > 1
        Threads.@threads for k in 0:runs-1
            _copy_run!(packed, offset, global_array, shape, k, pack)
        end
    else
        for k in 0:runs-1
            _copy_run!(packed, offset, global_array, shape, k, pack)
        end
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
