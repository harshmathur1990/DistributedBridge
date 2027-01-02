# Pieces of variable length held by ranges of ranks: moved between the root and their owners one piece at a time
# (PieceTransferPlan), and summed along their owners in rank order, then delivered to the root (SegmentReducePlan). The
# application walks the pieces itself, between the calls, so that each piece is packed or unpacked as it moves and no
# buffer holds more than one piece (the plan lends none of its memory to the caller beyond the call's result).

"""
    PieceTransferPlan(context, T, lengths, owners; direction = :scatter, buffer = nothing)

Pieces `p = 1, 2, …` of `lengths[p]` elements of type `T`, held by the ranks `owners[p]` (a nonempty range of ranks).
[`local_pieces`](@ref)`(plan)` are this rank's, in increasing order.

`direction = :scatter` moves each piece from the root to its owners: the root sends it to every owner but itself, with
[`send_pieces!`](@ref) (every piece at once, non-blocking) or [`send_piece!`](@ref) (one piece, blocking), and each other
owner receives it with [`receive_piece!`](@ref). `direction = :gather` moves it from its owner (a piece of a gather has
one) to the root: the owner sends it with `send_piece!`, the root receives it with `receive_piece!` (pieces the root owns
do not move). Every rank calls these for its pieces in increasing order, the root for every piece that moves (a piece
only the root owns is not sent or received); the messages of one piece go to its owners in rank order. The plan checks
the order before any message: a piece skipped, repeated or out of order aborts the job, since pieces of equal length
would otherwise arrive in each other's place (they share the plan's tag). `send_pieces!` sends a whole round at once,
so the root calls it only between rounds of `send_piece!`.

`receive_piece!(plan, p)` receives into a buffer of the plan, of the largest piece this rank receives: `buffer`, a
`Vector{T}` that several plans may share (each call finishes before it returns; the plan keeps the `Vector`, which its
owner may grow), or `nothing` for one of its own. Each piece that moves is one MPI message, so it may hold at most
`typemax(Cint)` elements.

Creating a plan is collective: every rank creates the same plans with the same `lengths` and `owners`, in the same order
(each reserves its own MPI tag); a refused argument on one rank, or a plan that differs between ranks, fails the creation
on every rank. A call that breaks the plan (a wrong piece, rank or buffer) aborts the job on more than one rank: its
partners are already waiting. Executions allocate nothing.
"""
struct PieceTransferPlan{T}
    context::Context
    direction::Symbol
    lengths::Vector{Int}
    owners::Vector{UnitRange{Int}}
    pieces::Vector{Int}             # this rank's pieces
    sequence::Vector{Int}           # the pieces this rank sends or receives, in the order it must
    position::Base.RefValue{Int}    # the index in `sequence` of the next one
    buffer::Vector{T}               # receives a piece (lent or own)
    needed::Int                     # the elements `buffer` must hold on this rank
    requests::Vector{MPI.Request}   # the root of a scatter: one per message of send_pieces!
    datatype::MPI.Datatype
    tag::Int
end

function PieceTransferPlan(context::Context, T, lengths, owners; direction = :scatter, buffer = nothing)
    problem = _pieces_argument_problem(context, T, lengths, owners, buffer)
    # identity comparisons: `in` compares with ==, which for `missing` gives `missing`, a TypeError on this rank alone
    problem === nothing && !(direction === :scatter || direction === :gather) &&
        (problem = ArgumentError("direction must be :scatter or :gather, not $(repr(direction))"))
    problem === nothing && direction === :gather && any(o -> length(o) != 1, owners) &&
        (problem = ArgumentError("a piece of a gather has one owner"))
    n, me, top = nranks(context), rank(context), root(context)
    receives(p) = direction === :scatter ? me != top && me in owners[p] : me == top && first(owners[p]) != top
    needed = problem !== nothing ? 0 : maximum((lengths[p] for p in eachindex(lengths) if receives(p)); init = 0)
    problem === nothing && buffer !== nothing && length(buffer) < needed &&
        (problem = DimensionMismatch("the buffer of $(length(buffer)) elements for a piece of $needed"))
    _agree_or_throw(problem, context; what = "PieceTransferPlan")
    L, O = collect(Int, lengths), [Int(first(o)):Int(last(o)) for o in owners]
    messages = n > 1 && any(o -> o != top:top, O)
    descriptor = _digest("pieces", String(direction), string(T), sizeof(T), n, top, L, first.(O), last.(O))
    tag = _reserve_tags!(context, 1, descriptor)
    sent = direction === :scatter && me == top ? sum(o -> count(!=(top), o), O; init = 0) : 0
    mine = [p for p in eachindex(O) if me in O[p]]
    sequence = me == top ? [p for p in eachindex(O) if O[p] != top:top] : mine
    return PieceTransferPlan{T}(context, direction, L, O, mine, sequence, Ref(1),
                                buffer === nothing ? Vector{T}(undef, needed) : buffer, needed,
                                [MPI.Request() for _ in 1:sent], messages ? MPI.Datatype(T) : MPI.DATATYPE_NULL, tag)
end

# The first argument this rank refuses, or nothing (the checks shared with SegmentReducePlan)
function _pieces_argument_problem(context::Context, T, lengths, owners, buffer)
    T isa Type || return ArgumentError("the element type must be a type, not $(repr(T))")
    isbitstype(T) || return ArgumentError("the element type $T is not a bits type")
    lengths isa AbstractVector{<:Integer} || return ArgumentError("lengths must be a vector of integers, not $(typeof(lengths))")
    owners isa AbstractVector{<:AbstractUnitRange{<:Integer}} ||
        return ArgumentError("owners must be a vector of ranges of ranks, not $(typeof(owners))")
    length(lengths) == length(owners) ||
        return DimensionMismatch("$(length(lengths)) lengths for $(length(owners)) owner ranges")
    n = nranks(context)
    all(o -> !isempty(o) && 0 <= first(o) && last(o) < n, owners) ||
        return ArgumentError("every owner range must be a nonempty range of the context's $n ranks")
    all(>=(0), lengths) || return ArgumentError("negative length in lengths")
    n > 1 && any(>(typemax(Cint)), lengths) && return ArgumentError(
        "a piece of $(maximum(lengths)) elements exceeds the $(typemax(Cint)) an MPI message holds")
    buffer === nothing || buffer isa Vector{T} ||
        return ArgumentError("the buffer must be nothing or a Vector{$T}, not a $(typeof(buffer))")
    return nothing
end

"""The pieces this rank owns (of a [`PieceTransferPlan`](@ref) or the segments of a [`SegmentReducePlan`](@ref)), in
increasing order."""
local_pieces(plan::PieceTransferPlan) = plan.pieces

"""
    send_pieces!(plan, buffers) -> nothing

The root of a scatter sends every piece to each of its owners but itself, all the messages at once (non-blocking), and
waits for them: piece `p` from the start of `buffers[p]`. `buffers` is a `Vector{Vector{T}}`, which holds its vectors
(so they live until the sends complete); only the pieces with another owner are read, and each must be assigned and hold
at least `lengths[p]` elements. Every one is checked before the first message, and a missing or short one aborts the
job. A whole round: the root calls it only between rounds of [`send_piece!`](@ref).
"""
function send_pieces!(plan::PieceTransferPlan{T}, buffers) where T
    context = plan.context
    _piece_role(plan, isroot(context) && plan.direction === :scatter, "only the root of a scatter sends every piece")
    plan.position[] == 1 || _piece_fail(ArgumentError(
        "send_pieces! in the middle of a round of send_piece! (next piece $(plan.sequence[plan.position[]]))"), context)
    buffers isa Vector{Vector{T}} ||
        _piece_fail(ArgumentError("the buffers must be a Vector{Vector{$T}}, not a $(typeof(buffers))"), context)
    for p in plan.sequence
        p <= length(buffers) && isassigned(buffers, p) ||
            _piece_fail(ArgumentError("no buffer for piece $p among the $(length(buffers))"), context)
        _check_piece(buffers[p], p, plan, "piece")
    end
    nranks(context) == 1 && return nothing
    comm, top = _comm(context), root(context)
    k = 0
    GC.@preserve buffers begin                  # the vectors it holds stay alive until the sends complete
        for p in plan.sequence
            data = buffers[p]
            for q in plan.owners[p]
                q == top && continue
                k += 1
                MPI.API.MPI_Isend(pointer(data), plan.lengths[p], plan.datatype, q, plan.tag, comm, plan.requests[k])
            end
        end
        for request in plan.requests
            MPI.Wait(request)
        end
    end
    return nothing
end

"""
    send_piece!(plan, p, values) -> nothing

Piece `p` from the start of `values` (a dense vector of at least `lengths[p]` elements), blocking: on the root of a
scatter, to each of the piece's owners but itself; on the owner of a piece of a gather (not the root), to the root.
"""
function send_piece!(plan::PieceTransferPlan, p::Integer, values)
    context = plan.context
    _check_piece_index(plan, p)
    top, me = root(context), rank(context)
    if plan.direction === :scatter
        _piece_role(plan, me == top, "only the root sends the pieces of a scatter")
        _check_order(plan, p)
        _check_piece(values, p, plan, "piece")
        for q in plan.owners[p]
            q == top || _send!(values, plan.lengths[p], plan.datatype, q, plan.tag, _comm(context))
        end
    else
        _piece_role(plan, me in plan.owners[p] && me != top, "only the owner of a piece of a gather, not the root, sends it")
        _check_order(plan, p)
        _check_piece(values, p, plan, "piece")
        _send!(values, plan.lengths[p], plan.datatype, top, plan.tag, _comm(context))
    end
    return nothing
end

"""
    receive_piece!(plan, p) -> view of the plan's buffer
    receive_piece!(destination, plan, p) -> destination

Piece `p`, blocking: on an owner of a piece of a scatter (not the root), from the root; on the root of a gather, from
the piece's owner (not the root). Into the plan's buffer (the view of its first `lengths[p]` elements, valid until the
buffer's next use), or into the start of `destination` (a dense vector of at least `lengths[p]` elements).
"""
function receive_piece!(plan::PieceTransferPlan, p::Integer)
    _receive_piece!(plan.buffer, plan, p, true)
    return view(plan.buffer, 1:plan.lengths[p])
end

receive_piece!(destination, plan::PieceTransferPlan, p::Integer) = _receive_piece!(destination, plan, p, false)

function _receive_piece!(destination, plan::PieceTransferPlan, p::Integer, own::Bool)
    context = plan.context
    _check_piece_index(plan, p)
    top, me = root(context), rank(context)
    source = if plan.direction === :scatter
        _piece_role(plan, me in plan.owners[p] && me != top, "only an owner of a piece of a scatter, not the root, receives it")
        top
    else
        _piece_role(plan, me == top && first(plan.owners[p]) != top, "only the root receives a piece of a gather from its owner")
        first(plan.owners[p])
    end
    _check_order(plan, p)
    if own
        length(plan.buffer) >= max(plan.needed, plan.lengths[p]) || _piece_fail(DimensionMismatch(
            "the plan's buffer shrank to $(length(plan.buffer)) of $(plan.needed) elements"), context)
    else
        _check_piece(destination, p, plan, "destination")
    end
    _receive!(destination, plan.lengths[p], plan.datatype, source, plan.tag, _comm(context))
    return destination
end

_check_piece_index(plan::PieceTransferPlan, p) = 1 <= p <= length(plan.lengths) ||
    _piece_fail(ArgumentError("piece $p of a plan of $(length(plan.lengths))"), plan.context)

# p must be the next piece this rank sends or receives; then the one after it is (the first again after the last)
function _check_order(plan::PieceTransferPlan, p)
    k = plan.position[]
    k <= length(plan.sequence) && plan.sequence[k] == p || _piece_fail(ArgumentError(
        "rank $(rank(plan.context)): piece $p out of order; the next is " *
        (k <= length(plan.sequence) ? string(plan.sequence[k]) : "none")), plan.context)
    plan.position[] = k == length(plan.sequence) ? 1 : k + 1
    return nothing
end

_piece_role(plan::PieceTransferPlan, allowed::Bool, message) =
    allowed || _piece_fail(ArgumentError("rank $(rank(plan.context)): $message"), plan.context)

function _check_piece(data, p, plan::PieceTransferPlan{T}, what) where T
    data isa DenseVector{T} ||
        _piece_fail(ArgumentError("the $what must be a dense vector of element type $T, not $(typeof(data))"), plan.context)
    length(data) >= plan.lengths[p] ||
        _piece_fail(DimensionMismatch("the $what of $(length(data)) elements for piece $p of $(plan.lengths[p])"), plan.context)
    return nothing
end

@noinline function _piece_fail(failure, context::Context)
    nranks(context) > 1 && abort_on_rank_failure(failure, backtrace(), context; label = "PIECE_PLAN_FAILURE")
    throw(failure)
end

# Blocking messages of the first `count` elements of a dense vector, through MPI directly: MPI.jl's Send and Recv! wrap
# the array in a Buffer, which allocates
_send!(data, count, datatype, dest, tag, comm) =
    GC.@preserve data MPI.API.MPI_Send(pointer(data), count, datatype, dest, tag, comm)
_receive!(data, count, datatype, source, tag, comm) =
    GC.@preserve data MPI.API.MPI_Recv(pointer(data), count, datatype, source, tag, comm, MPI.API.MPI_STATUS_IGNORE[])

"""
    SegmentReducePlan(context, T, lengths, owners; buffer = nothing)

The sum of each segment `s = 1, 2, …` (`lengths[s]` elements of type `T`) over the ranks `owners[s]` that hold
contributions to it, in rank order, delivered to the root: bitwise the same on every run and any number of threads,
whatever the timing. The owner ranges must be contiguous and move forward: their first and their last ranks never
decrease from one segment to the next (each rank owns consecutive segments, and the segments it shares with the next
rank come last).

Every rank walks the segments it takes part in, [`reduce_segments`](@ref)`(plan)` (its own, and every segment on the
root), in that order. For each it owns, [`segment_accumulator!`](@ref)`(plan, s)` gives it the sum so far (zeros on the
first owner, else the sum of the earlier owners' contributions, received from the previous rank); it adds its
contributions in its own order, then calls [`ordered_segment_reduce!`](@ref)`(plan, s)`, which passes the sum to the
next owner, or the last owner's to the root. On the root, `ordered_segment_reduce!` returns the segment's total (for
every segment, also those it does not own: there it only receives the total); an empty view elsewhere (one type of
result on every rank, so that the call allocates nothing).

The plan holds the accumulator (the largest segment this rank owns); the root receives totals into `buffer` (a
`Vector{T}` of at least the largest segment whose last owner is not the root, which several plans may share), or into
one of its own (`nothing`). Each step is blocking; a segment is one MPI message from each owner to the next and from the
last to the root, so it may hold at most `typemax(Cint)` elements.

Creating a plan is collective, as for a [`PieceTransferPlan`](@ref). A step out of order, or by a rank that does not
take part, aborts the job on more than one rank. Steps allocate nothing.
"""
struct SegmentReducePlan{T}
    context::Context
    lengths::Vector{Int}
    owners::Vector{UnitRange{Int}}
    segments::Vector{Int}           # the segments this rank takes part in
    owned::Vector{Int}              # those it owns
    accumulator::Vector{T}
    zero::T                         # the first owner's sum so far
    buffer::Vector{T}               # the root's received totals (lent or own)
    needed::Int                     # the elements `buffer` must hold on this rank
    position::Base.RefValue{Int}    # the index in `segments` of the next step
    open::Base.RefValue{Bool}       # the accumulator of segments[position] has been handed out
    datatype::MPI.Datatype
    tag::Int
end

function SegmentReducePlan(context::Context, T, lengths, owners; buffer = nothing)
    problem = _pieces_argument_problem(context, T, lengths, owners, buffer)
    if problem === nothing && length(owners) > 1
        forward = all(s -> first(owners[s-1]) <= first(owners[s]) && last(owners[s-1]) <= last(owners[s]), 2:length(owners))
        forward || (problem = ArgumentError("the owner ranges must move forward: their first and last ranks never decrease"))
    end
    # the first owner starts from zero(T): a type without one is refused here, on every rank, not at the first owner's
    # step while the next owners wait for it
    start = problem === nothing ? _zero_of(T) : nothing
    start isa Exception && (problem = start)
    me, top = rank(context), root(context)
    accumulator = problem !== nothing ? 0 : maximum((lengths[s] for s in eachindex(lengths) if me in owners[s]); init = 0)
    needed = problem !== nothing || me != top ? 0 :
        maximum((lengths[s] for s in eachindex(lengths) if last(owners[s]) != top); init = 0)
    problem === nothing && buffer !== nothing && length(buffer) < needed &&
        (problem = DimensionMismatch("the root's buffer of $(length(buffer)) elements for a segment of $needed"))
    _agree_or_throw(problem, context; what = "SegmentReducePlan")
    n = nranks(context)
    L, O = collect(Int, lengths), [Int(first(o)):Int(last(o)) for o in owners]
    messages = n > 1 && any(o -> o != top:top, O)
    tag = _reserve_tags!(context, 1, _digest("segments", string(T), sizeof(T), n, top, L, first.(O), last.(O)))
    segments = [s for s in eachindex(O) if me in O[s] || me == top]
    return SegmentReducePlan{T}(context, L, O, segments, [s for s in segments if me in O[s]], Vector{T}(undef, accumulator),
                                start, buffer === nothing ? Vector{T}(undef, needed) : buffer, needed, Ref(1), Ref(false),
                                messages ? MPI.Datatype(T) : MPI.DATATYPE_NULL, tag)
end

local_pieces(plan::SegmentReducePlan) = plan.owned

# zero(T) as a T, or the exception that says why there is none
function _zero_of(::Type{T}) where T
    z = try
        zero(T)
    catch exception
        return ArgumentError("the element type $T has no zero ($(sprint(showerror, exception)))")
    end
    z isa T || return ArgumentError("zero($T) is a $(typeof(z)), not a $T")
    return z
end

"""The segments this rank takes part in, in the order it walks them: those it owns, and every segment on the root."""
reduce_segments(plan::SegmentReducePlan) = plan.segments

"""
    segment_accumulator!(plan, s) -> view of the plan's accumulator

On an owner of segment `s` (the next segment of [`reduce_segments`](@ref)): zeros on its first owner, else the sum of
the earlier owners' contributions, received from the previous rank (blocking). Add this rank's contributions to it, then
call [`ordered_segment_reduce!`](@ref).
"""
function segment_accumulator!(plan::SegmentReducePlan{T}, s::Integer) where T
    me = rank(plan.context)
    _check_step(plan, s)
    plan.open[] && _piece_fail(ArgumentError("segment $s: its accumulator was already handed out"), plan.context)
    me in plan.owners[s] || _piece_fail(ArgumentError("rank $me does not own segment $s"), plan.context)
    accumulator = view(plan.accumulator, 1:plan.lengths[s])
    if me == first(plan.owners[s])
        fill!(accumulator, plan.zero)
    else
        _receive!(plan.accumulator, plan.lengths[s], plan.datatype, me - 1, plan.tag, _comm(plan.context))
    end
    plan.open[] = true
    return accumulator
end

"""
    ordered_segment_reduce!(plan, s) -> the total on the root, else an empty view

The step after [`segment_accumulator!`](@ref) on an owner of segment `s`, and the only step on the root when it does
not own `s` (blocking): an owner passes its sum to the next owner, the last owner to the root. On the root, the
segment's total: its own accumulator when it is the last owner, else the total received into its buffer (valid until
the buffer's next use). Elsewhere an empty view of the accumulator.
"""
function ordered_segment_reduce!(plan::SegmentReducePlan, s::Integer)
    context = plan.context
    me, top = rank(context), root(context)
    _check_step(plan, s)
    owners, n = plan.owners[s], plan.lengths[s]
    owner = me in owners
    owner == plan.open[] || _piece_fail(ArgumentError(
        owner ? "segment $s: segment_accumulator! comes first on an owner" : "rank $me does not own segment $s"), context)
    total = view(plan.accumulator, 1:0)
    if owner
        if me != last(owners)
            _send!(plan.accumulator, n, plan.datatype, me + 1, plan.tag, _comm(context))
        elseif me == top
            total = view(plan.accumulator, 1:n)
        else
            _send!(plan.accumulator, n, plan.datatype, top, plan.tag, _comm(context))
        end
    end
    if me == top && last(owners) != me
        length(plan.buffer) >= plan.needed || _piece_fail(DimensionMismatch(
            "the root's buffer shrank to $(length(plan.buffer)) of $(plan.needed) elements"), context)
        _receive!(plan.buffer, n, plan.datatype, last(owners), plan.tag, _comm(context))
        total = view(plan.buffer, 1:n)
    end
    plan.open[] = false
    plan.position[] = plan.position[] == length(plan.segments) ? 1 : plan.position[] + 1
    return total
end

# a step must be for the next segment this rank takes part in
function _check_step(plan::SegmentReducePlan, s)
    k = plan.position[]
    k <= length(plan.segments) && plan.segments[k] == s && return nothing
    _piece_fail(ArgumentError("rank $(rank(plan.context)): segment $s out of order; the next is " *
                              (k <= length(plan.segments) ? string(plan.segments[k]) : "none")), plan.context)
end
