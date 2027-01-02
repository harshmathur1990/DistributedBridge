# Exchanges between any pairs of ranks: each rank sends a buffer of its own length to every rank it names and receives
# one from every rank that names it (a sparse all-to-all of variable counts), planned once and executed many times.

"""
    IrregularExchangePlan(context, T, send_counts, receive_counts)

An exchange of elements of type `T` in which this rank sends `send_counts[q + 1]` elements to rank `q` and receives
`receive_counts[q + 1]` from it (both vectors of length `nranks(context)`, every count non-negative). What a rank sends
to `q` is what `q` expects from it: the plan compares the counts of every pair of ranks when it is created. The counts
to and from the rank itself must be equal: what a rank sends itself is not copied but read where it was written.

The plan holds the messages: [`send_buffer`](@ref)`(plan, q)` is the buffer of what goes to rank `q` (the caller packs
it), [`receive_buffer`](@ref)`(plan, q)` what came from `q`, after [`exchange!`](@ref); for the rank itself it is the
same memory as its send buffer. An execution posts every receive, then every send, and waits for them all: at most one
message to and one from each rank with a nonzero count, none to itself. Each message may hold at most `typemax(Cint)`
elements; a larger one is refused.

[`exchange_adjoint!`](@ref) is the transpose: each received buffer goes back to the rank it came from, where it
overwrites the send buffer it was sent from. `⟨exchange(x), y⟩ = ⟨x, exchange_adjoint(y)⟩`, summed over the ranks, with
`x` the send buffers and `y` the receive buffers (the rank's own counted once).

Creating a plan is collective: every rank creates the same plans in the same order, each with its own counts (each
plan reserves its own MPI tag, after every check). The ranks compare a digest of the plan first (its kind, element type
and rank count), so ranks creating different plans fail together rather than wait in each other's collectives. An
argument refused on one rank, or counts that do not match between two ranks, fail the creation on every rank with the same kind of exception (`DimensionMismatch` for mismatched counts, else
`ArgumentError`). Executions are collective too, and allocate nothing.
"""
struct IrregularExchangePlan{T}
    context::Context
    send_counts::Vector{Int}
    receive_counts::Vector{Int}
    send_offsets::Vector{Int}       # where the message to each rank starts in `send`
    receive_offsets::Vector{Int}    # where the message from each rank starts in `receive` (not the rank's own)
    send::Vector{T}
    receive::Vector{T}
    requests::Vector{MPI.Request}   # the receive from rank q at q + 1, the send to it at n + q + 1
    datatype::MPI.Datatype
    tag::Int
end

# Only the context is typed, as for a TransferPlan: a wrong argument on one rank must reach the collective refusal.
function IrregularExchangePlan(context::Context, T, send_counts, receive_counts)
    problem = _irregular_argument_problem(context, T, send_counts, receive_counts)
    _agree_or_throw(problem, context; what = "IrregularExchangePlan")
    return _irregular_plan(context, T, collect(Int, send_counts), collect(Int, receive_counts))
end

function _irregular_argument_problem(context::Context, T, send_counts, receive_counts)
    T isa Type || return ArgumentError("the element type must be a type, not $(repr(T))")
    isbitstype(T) || return ArgumentError("the element type $T is not a bits type")
    n, me = nranks(context), rank(context)
    for (counts, what) in ((send_counts, "send_counts"), (receive_counts, "receive_counts"))
        counts isa AbstractVector{<:Integer} ||
            return ArgumentError("$what must be a vector of integers, not $(typeof(counts))")
        length(counts) == n || return DimensionMismatch("$what has $(length(counts)) entries for $n ranks")
        all(c -> 0 <= c <= typemax(Int), counts) || return ArgumentError("$what holds a negative or too large count")
        try
            foldl(Base.checked_add, (Int(c) for c in counts); init = 0)
        catch exception
            exception isa OverflowError || rethrow()
            return ArgumentError("$what add up to more elements than an Int holds")
        end
        any(q -> q != me && counts[q+1] > typemax(Cint), 0:n-1) && return ArgumentError(
            "a message of $(maximum(counts)) elements in $what exceeds the $(typemax(Cint)) an MPI message holds")
    end
    send_counts[me+1] == receive_counts[me+1] || return DimensionMismatch(
        "this rank sends itself $(send_counts[me+1]) elements but expects $(receive_counts[me+1]) from itself")
    return nothing
end

function _irregular_plan(context::Context, ::Type{T}, send_counts::Vector{Int}, receive_counts::Vector{Int}) where T
    n, me = nranks(context), rank(context)
    # the descriptor first, as every plan compares it: a rank creating another kind of plan fails here, before the
    # all-to-all of the counts, which that plan would not enter
    tag = _agree_descriptor(context, 1, _digest("irregular", string(T), sizeof(T), n))
    problem = nothing
    if n > 1
        # what every rank sends this one, against what this one expects
        sent = similar(send_counts)
        MPI.Alltoall!(MPI.UBuffer(send_counts, 1), MPI.UBuffer(sent, 1), _comm(context))
        q = findfirst(k -> sent[k] != receive_counts[k], 1:n)
        q === nothing || (problem = DimensionMismatch(
            "rank $(q - 1) sends this rank $(sent[q]) elements, which expects $(receive_counts[q])"))
    end
    _agree_or_throw(problem, context; what = "IrregularExchangePlan")
    send_offsets = cumsum([0; send_counts[1:end-1]])
    others = [q == me ? 0 : receive_counts[q+1] for q in 0:n-1]
    receive_offsets = cumsum([0; others[1:end-1]])
    messages = any(q -> q != me && (send_counts[q+1] > 0 || receive_counts[q+1] > 0), 0:n-1)
    datatype = messages ? MPI.Datatype(T) : MPI.DATATYPE_NULL
    _take_tags!(context, 1)                              # every check passed
    requests = n > 1 ? [MPI.Request() for _ in 1:2n] : MPI.Request[]
    return IrregularExchangePlan{T}(context, send_counts, receive_counts, send_offsets, receive_offsets,
                                    Vector{T}(undef, sum(send_counts)), Vector{T}(undef, sum(others)), requests,
                                    datatype, tag)
end

"""
    send_buffer(plan, q)

The buffer of the elements this rank sends to rank `q` (`send_counts[q + 1]` of them), for the caller to fill before
[`exchange!`](@ref); after [`exchange_adjoint!`](@ref), the cotangent `q` sent back.
"""
function send_buffer(plan::IrregularExchangePlan, q::Integer)
    _check_peer(plan, q)
    return view(plan.send, plan.send_offsets[q+1]+1:plan.send_offsets[q+1]+plan.send_counts[q+1])
end

"""
    receive_buffer(plan, q)

The buffer of the elements this rank receives from rank `q` (`receive_counts[q + 1]` of them), filled by
[`exchange!`](@ref); for the rank itself, its [`send_buffer`](@ref) to itself. Before [`exchange_adjoint!`](@ref), the
caller fills it with the cotangent to send back.
"""
function receive_buffer(plan::IrregularExchangePlan, q::Integer)
    _check_peer(plan, q)
    q == rank(plan.context) && return send_buffer(plan, q)
    return view(plan.receive, plan.receive_offsets[q+1]+1:plan.receive_offsets[q+1]+plan.receive_counts[q+1])
end

_check_peer(plan::IrregularExchangePlan, q) = 0 <= q < nranks(plan.context) ||
    throw(ArgumentError("rank $q is outside the context's $(nranks(plan.context)) ranks"))

"""
    exchange!(plan) -> plan

Every rank's send buffers into the receive buffers of the ranks they are for (collective): see
[`IrregularExchangePlan`](@ref).
"""
function exchange!(plan::IrregularExchangePlan)
    _irregular_exchange!(plan, false)
    return plan
end

"""
    exchange_adjoint!(plan) -> plan

The transpose of [`exchange!`](@ref) (collective): every receive buffer back into the send buffer of the rank it came
from, overwriting it.
"""
function exchange_adjoint!(plan::IrregularExchangePlan)
    _irregular_exchange!(plan, true)
    return plan
end

# The forward exchange receives into `receive` and sends from `send`; the adjoint receives into `send` and sends from
# `receive`, with the counts swapped. Every receive is posted before any send.
function _irregular_exchange!(plan::IrregularExchangePlan, adjoint::Bool)
    n, me = nranks(plan.context), rank(plan.context)
    n == 1 && return nothing
    comm = _comm(plan.context)
    into, into_offsets, into_counts = adjoint ? (plan.send, plan.send_offsets, plan.send_counts) :
                                                (plan.receive, plan.receive_offsets, plan.receive_counts)
    from, from_offsets, from_counts = adjoint ? (plan.receive, plan.receive_offsets, plan.receive_counts) :
                                                (plan.send, plan.send_offsets, plan.send_counts)
    GC.@preserve plan begin
        for q in 0:n-1
            q == me || into_counts[q+1] == 0 || MPI.API.MPI_Irecv(pointer(into, into_offsets[q+1] + 1),
                into_counts[q+1], plan.datatype, q, plan.tag, comm, plan.requests[q+1])
        end
        for q in 0:n-1
            q == me || from_counts[q+1] == 0 || MPI.API.MPI_Isend(pointer(from, from_offsets[q+1] + 1),
                from_counts[q+1], plan.datatype, q, plan.tag, comm, plan.requests[n+q+1])
        end
        for q in 0:n-1
            q == me && continue
            into_counts[q+1] == 0 || MPI.Wait(plan.requests[q+1])
            from_counts[q+1] == 0 || MPI.Wait(plan.requests[n+q+1])
        end
    end
    return nothing
end
