# Halos of the blocks of a Cartesian layout: each rank's block padded with the neighbouring ranks' edge values (the
# forward exchange) and the cotangent of the padded block summed back onto the ranks the values came from (its adjoint),
# planned once and executed many times.

"""
    HaloExchangePlan(context, layout, T, dims; axes = (length(dims) - 1, length(dims)), width = 1,
                     boundary = :replicate)

Halo exchange of an array of element type `T` and global size `dims` whose dimensions `axes = (ax, ay)` (`ax < ay`)
are decomposed by `layout`, as for a [`TransferPlan`](@ref): rank `r` holds the block `local_ranges(layout, r)`, of
size [`local_dims`](@ref)`(plan, r)`. The padded block has `width = (wx, wy)` (or one `width` for both) more indices on
each side of dimension `ax` and of `ay`: size [`padded_dims`](@ref)`(plan)`. A width of 0 leaves that dimension
unpadded (a halo along one dimension only).

[`exchange_halos!`](@ref) fills the padded block in two stages: the x stage the `wx` columns on each side of the
block's own rows from the x neighbours, then the y stage the `wy` rows on each side, across the whole padded x
extent, from the y neighbours: the corners come from the diagonal neighbours through the y stage. A neighbour is
[`neighbour`](@ref)`(layout, r, axis, ±1)`: across the edge of the grid along a periodic axis of the layout (a rank can
be its own neighbour), none past an open edge, where `boundary` fills the halo:
- `:replicate` — every halo column (row) is a copy of the block's edge column (row);
- `:zero` — zeros.

[`exchange_halos_adjoint!`](@ref) is the transpose: the y stage first, then the x stage; each halo's cotangent goes back
to the rank its values came from and is added to the columns (rows) they were copied from; at an open edge the halo
columns' sum is added to the edge column (`:replicate`) or dropped (`:zero`).

Each rank sends at most two messages per stage, to its two neighbours along that axis, and receives two (one blocking
send-receive per direction; a rank that is its own neighbour copies without MPI). A strip sent to another rank is one
MPI message, so it may hold at most `typemax(Cint)` elements; and every rank must own at least `wx` x and `wy` y
indices (the values of a halo come from the next rank only); larger strips and widths are refused. The plan's buffers
hold the largest strip of a stage that has a halo and a neighbour (none when no stage has both), and it creates an MPI
datatype only when it sends to other ranks, so a plan on a serial context needs no MPI.

Creating a plan is collective, as for a `TransferPlan`: every rank creates the same plans, with the same arguments, in
the same order (each reserves its own MPI tag); the ranks compare a digest of each plan (element type, `dims`, `axes`,
`width`, `boundary`, the layout's size, grid and periodicity, the tag), and an argument refused on one rank, or a plan
that differs between ranks, fails the creation on every rank with the same kind of exception. Executions are
collective too: an array of the wrong size or element type aborts the job (on more than one rank). The plan holds its
message buffers; an execution allocates nothing.

The two are adjoint: `⟨exchange_halos(x), y⟩ = ⟨x, exchange_halos_adjoint(y)⟩`, summed over the ranks.
"""
struct HaloExchangePlan{T,N}
    context::Context
    layout::CartesianLayout
    dims::NTuple{N,Int}
    local_dims::NTuple{N,Int}       # this rank's block
    padded_dims::NTuple{N,Int}      # and with its halos
    axes::NTuple{2,Int}
    width::NTuple{2,Int}
    boundary::Symbol
    outer::NTuple{3,Int}            # (A, B, C): the products of the dimensions before ax, between ax and ay, after ay
    neighbours::NTuple{4,Int}       # the ranks left, right (x), down, up (y) of this one; -1 past an open edge
    send::Vector{T}                 # the strip being sent
    receive::NTuple{2,Vector{T}}    # the strips received from the two neighbours of a stage
    datatype::MPI.Datatype
    tag::Int
end

# Only the context is typed, as for a TransferPlan: a wrong argument on one rank must reach the collective refusal.
function HaloExchangePlan(context::Context, layout, T, dims; axes = nothing, width = 1, boundary = :replicate)
    problem = _halo_argument_problem(layout, T, dims, axes, width, boundary)
    problem === nothing || _agree_or_throw(problem, context; what = "HaloExchangePlan")
    d = Tuple(Int(x) for x in dims)
    a = axes === nothing ? (length(d) - 1, length(d)) : (Int(axes[1]), Int(axes[2]))
    w = width isa Integer ? (Int(width), Int(width)) : (Int(width[1]), Int(width[2]))
    return _halo_plan(context, layout, T, d, a, w, boundary)
end

function _halo_argument_problem(layout, T, dims, axes, width, boundary)
    layout isa CartesianLayout || return ArgumentError("the layout must be a CartesianLayout, not $(typeof(layout))")
    T isa Type || return ArgumentError("the element type must be a type, not $(repr(T))")
    dims isa Tuple && !isempty(dims) && all(x -> x isa Integer && typemin(Int) <= x <= typemax(Int), dims) ||
        return ArgumentError("dims must be a tuple of integers, not $(repr(dims))")
    axes === nothing || axes isa Tuple{Integer,Integer} && all(x -> typemin(Int) <= x <= typemax(Int), axes) ||
        return ArgumentError("axes must be a tuple of two integers, not $(repr(axes))")
    width isa Integer && typemin(Int) <= width <= typemax(Int) ||
        width isa Tuple{Integer,Integer} && all(x -> typemin(Int) <= x <= typemax(Int), width) ||
        return ArgumentError("width must be an integer or a tuple of two, not $(repr(width))")
    boundary isa Symbol || return ArgumentError("boundary must be a Symbol (:replicate or :zero), not $(repr(boundary))")
    return nothing
end

function _halo_plan(context::Context, layout::CartesianLayout, ::Type{T}, dims::Dims{N}, (ax, ay)::NTuple{2,Int},
                    (wx, wy)::NTuple{2,Int}, boundary::Symbol) where {T,N}
    problem, buffer, messages, neighbours = _halo_problem(context, layout, T, dims, ax, ay, wx, wy, boundary)
    _agree_or_throw(problem, context; what = "HaloExchangePlan")
    me = rank(context)
    lx, ly = local_size(layout, me)
    mine = ntuple(d -> d == ax ? lx : d == ay ? ly : dims[d], N)
    padded = ntuple(d -> d == ax ? lx + 2wx : d == ay ? ly + 2wy : dims[d], N)
    outer = (prod(dims[1:ax-1]; init = 1), prod(dims[ax+1:ay-1]; init = 1), prod(dims[ay+1:end]; init = 1))
    # an MPI datatype only for a plan that sends to other ranks: a serial context has no MPI to create one with
    datatype = messages ? MPI.Datatype(T) : MPI.DATATYPE_NULL
    grid, periodic = process_grid(layout), layout.periodic
    descriptor = _digest("halo", string(T), sizeof(T), N, dims..., ax, ay, wx, wy, String(boundary),
                         global_size(layout)..., grid..., periodic...)
    tag = _reserve_tags!(context, 1, descriptor)
    return HaloExchangePlan{T,N}(context, layout, dims, mine, padded, (ax, ay), (wx, wy), boundary, outer, neighbours,
                                 Vector{T}(undef, buffer), (Vector{T}(undef, buffer), Vector{T}(undef, buffer)), datatype,
                                 tag)
end

# The first argument this rank refuses (an exception, not thrown) or nothing; the elements of this rank's buffers (the
# largest strip of a stage that has a halo and a neighbour, itself included); whether it sends to other ranks; and its
# neighbours left, right, down, up (-1 past an open edge). The sizes are computed with checked arithmetic; a strip sent
# to another rank is one MPI message, whose count MPI takes as a Cint.
function _halo_problem(context::Context, layout::CartesianLayout, ::Type{T}, dims::Dims{N}, ax::Int, ay::Int, wx::Int,
                       wy::Int, boundary::Symbol) where {T,N}
    refuse(problem) = (problem, 0, false, (-1, -1, -1, -1))
    1 <= ax < ay <= N || return refuse(ArgumentError("axes ($ax, $ay) must be two increasing dimensions of $dims"))
    (dims[ax], dims[ay]) == global_size(layout) ||
        return refuse(DimensionMismatch("dimensions ($ax, $ay) of $dims are not the layout's $(global_size(layout))"))
    nranks(layout) == nranks(context) ||
        return refuse(ArgumentError("the layout has $(nranks(layout)) ranks, the context $(nranks(context))"))
    boundary in (:replicate, :zero) || return refuse(ArgumentError("boundary must be :replicate or :zero"))
    isbitstype(T) || return refuse(ArgumentError("the element type $T is not a bits type"))
    all(>=(0), dims) || return refuse(ArgumentError("negative dimension in $dims"))
    wx >= 0 && wy >= 0 || return refuse(ArgumentError("negative halo width ($wx, $wy)"))
    smallest = minimum(local_size(layout, r)[1] for r in 0:nranks(layout)-1),
               minimum(local_size(layout, r)[2] for r in 0:nranks(layout)-1)
    wx <= smallest[1] && wy <= smallest[2] || return refuse(ArgumentError(
        "halo width ($wx, $wy) exceeds the smallest block ($(smallest[1]), $(smallest[2])): every rank must own at least " *
        "the width along each axis"))
    me = rank(context)
    lx, ly = local_size(layout, me)
    side(axis, step) = something(neighbour(layout, me, axis, step), -1)
    neighbours = (side(1, -1), side(1, 1), side(2, -1), side(2, 1))
    counts = (0, 0)
    try
        others = foldl(Base.checked_mul, (dims[d] for d in 1:N if d != ax && d != ay); init = 1)
        counts = (Base.checked_mul(others, Base.checked_mul(wx, ly)),
                  Base.checked_mul(others, Base.checked_mul(Base.checked_add(lx, Base.checked_mul(2, wx)), wy)))
        foldl(Base.checked_mul, (dims[d] for d in 1:N if d != ax && d != ay);
              init = Base.checked_mul(Base.checked_add(lx, 2wx), Base.checked_add(ly, 2wy)))   # the padded block
    catch exception
        exception isa OverflowError || rethrow()
        return refuse(ArgumentError("the padded block of $dims has more elements than an Int holds"))
    end
    buffer, messages = 0, false
    for (stage, width) in enumerate((wx, wy))
        pair = neighbours[2stage-1:2stage]
        width > 0 && any(>=(0), pair) || continue                   # nothing to send in this stage
        buffer = max(buffer, counts[stage])
        any(q -> q >= 0 && q != me, pair) || continue               # only copies to itself
        messages = true
        counts[stage] > typemax(Cint) && return refuse(ArgumentError(
            "a halo strip of $(counts[stage]) elements exceeds the $(typemax(Cint)) an MPI message holds"))
    end
    return nothing, buffer, messages, neighbours
end

local_dims(plan::HaloExchangePlan) = plan.local_dims
function local_dims(plan::HaloExchangePlan{T,N}, r::Integer) where {T,N}
    lx, ly = local_size(plan.layout, r)
    return ntuple(d -> d == plan.axes[1] ? lx : d == plan.axes[2] ? ly : plan.dims[d], N)
end

"""The size of this rank's padded block: its local array with `2wx` more indices along `ax` and `2wy` along `ay`."""
padded_dims(plan::HaloExchangePlan) = plan.padded_dims

"""
    exchange_halos!(padded, values, plan) -> padded

This rank's block `values` (size `local_dims(plan)`) into the centre of `padded` (size `padded_dims(plan)`), and its
halos from the neighbouring ranks (or the boundary): see [`HaloExchangePlan`](@ref).
"""
function exchange_halos!(padded, values, plan::HaloExchangePlan)
    _check_halo_array(values, plan.local_dims, "block", plan)
    _check_halo_array(padded, plan.padded_dims, "padded block", plan)
    wx, wy = plan.width
    lx, ly, X, Y = _extents(plan)
    _centre!(padded, values, plan, false)
    if wx > 0
        rows = wy+1:wy+ly
        left, right = plan.neighbours[1], plan.neighbours[2]
        # my last wx columns go right and the left halo comes from the left; then the other way
        _shift!(plan, padded, X, Y, lx+1:wx+lx, rows, right, 1:wx, rows, left, 1)
        _shift!(plan, padded, X, Y, wx+1:2wx, rows, left, wx+lx+1:X, rows, right, 2)
        left < 0 && _fill_halo!(padded, X, Y, 1:wx, rows, wx+1, plan, true)
        right < 0 && _fill_halo!(padded, X, Y, wx+lx+1:X, rows, wx+lx, plan, true)
        _unpack_received!(padded, X, Y, 1:wx, rows, left, 1, plan)
        _unpack_received!(padded, X, Y, wx+lx+1:X, rows, right, 2, plan)
    end
    if wy > 0
        columns = 1:X
        down, up = plan.neighbours[3], plan.neighbours[4]
        _shift!(plan, padded, X, Y, columns, ly+1:wy+ly, up, columns, 1:wy, down, 1)
        _shift!(plan, padded, X, Y, columns, wy+1:2wy, down, columns, wy+ly+1:Y, up, 2)
        down < 0 && _fill_halo!(padded, X, Y, columns, 1:wy, wy+1, plan, false)
        up < 0 && _fill_halo!(padded, X, Y, columns, wy+ly+1:Y, wy+ly, plan, false)
        _unpack_received!(padded, X, Y, columns, 1:wy, down, 1, plan)
        _unpack_received!(padded, X, Y, columns, wy+ly+1:Y, up, 2, plan)
    end
    return padded
end

"""
    exchange_halos_adjoint!(values_bar, padded_bar, plan) -> values_bar

The transpose of [`exchange_halos!`](@ref): `values_bar` (size `local_dims(plan)`) is the cotangent of this rank's block
given `padded_bar`, the cotangent of its padded block (size `padded_dims(plan)`), which serves as workspace: the
halos' cotangents are summed into its centre, which is then copied to `values_bar`.
"""
function exchange_halos_adjoint!(values_bar, padded_bar, plan::HaloExchangePlan)
    _check_halo_array(values_bar, plan.local_dims, "block cotangent", plan)
    _check_halo_array(padded_bar, plan.padded_dims, "padded block cotangent", plan)
    wx, wy = plan.width
    lx, ly, X, Y = _extents(plan)
    P = padded_bar
    if wy > 0
        columns = 1:X
        down, up = plan.neighbours[3], plan.neighbours[4]
        # the lower halo goes back down, and the upper halo of `down`... from up: the cotangent of my top rows
        _shift!(plan, P, X, Y, columns, 1:wy, down, columns, 1:wy, up, 1)
        _shift!(plan, P, X, Y, columns, wy+ly+1:Y, up, columns, 1:wy, down, 2)
        up < 0 ? _sum_halo!(P, X, Y, columns, wy+ly+1:Y, wy+ly, plan, false) :
                 _add_received!(P, X, Y, columns, ly+1:wy+ly, 1, plan)
        down < 0 ? _sum_halo!(P, X, Y, columns, 1:wy, wy+1, plan, false) :
                   _add_received!(P, X, Y, columns, wy+1:2wy, 2, plan)
    end
    if wx > 0
        rows = wy+1:wy+ly
        left, right = plan.neighbours[1], plan.neighbours[2]
        _shift!(plan, P, X, Y, 1:wx, rows, left, 1:wx, rows, right, 1)
        _shift!(plan, P, X, Y, wx+lx+1:X, rows, right, 1:wx, rows, left, 2)
        right < 0 ? _sum_halo!(P, X, Y, wx+lx+1:X, rows, wx+lx, plan, true) :
                    _add_received!(P, X, Y, lx+1:wx+lx, rows, 1, plan)
        left < 0 ? _sum_halo!(P, X, Y, 1:wx, rows, wx+1, plan, true) :
                   _add_received!(P, X, Y, wx+1:2wx, rows, 2, plan)
    end
    _centre!(P, values_bar, plan, true)
    return values_bar
end

# (lx, ly) of this rank's block and (X, Y) of its padded block
function _extents(plan::HaloExchangePlan)
    lx, ly = plan.local_dims[plan.axes[1]], plan.local_dims[plan.axes[2]]
    return lx, ly, lx + 2plan.width[1], ly + 2plan.width[2]
end

# Arrays are addressed as (A, X, B, Y, C): A, B, C from plan.outer, X and Y the extents of the two decomposed dimensions.
# The element (a, x, b, y, c), 1-based, is at a + A (x - 1 + X (b - 1 + B (y - 1 + Y (c - 1)))); a run of the A·|xs|
# elements of x in xs at fixed (b, y, c) is contiguous.
@inline _at(A, X, B, Y, x, b, y, c) = 1 + A * (x - 1 + X * (b - 1 + B * (y - 1 + Y * (c - 1))))

# the block <-> the centre of the padded block: to_block = false values -> padded, true padded -> values
function _centre!(padded, values, plan::HaloExchangePlan, to_block::Bool)
    A, B, C = plan.outer
    wx, wy = plan.width
    lx, ly, X, Y = _extents(plan)
    run = A * lx
    for c in 1:C, y in 1:ly, b in 1:B
        p = _at(A, X, B, Y, wx + 1, b, wy + y, c)
        v = _at(A, lx, B, ly, 1, b, y, c)
        to_block ? copyto!(values, v, padded, p, run) : copyto!(padded, p, values, v, run)
    end
    return nothing
end

# the box xs × ys of `array` <-> `buffer` (contiguous, in the array's order): pack = true array -> buffer
function _box!(buffer, array, X, Y, xs, ys, plan::HaloExchangePlan, pack::Bool)
    A, B, C = plan.outer
    run = A * length(xs)
    p = 1
    for c in 1:C, y in ys, b in 1:B
        g = _at(A, X, B, Y, first(xs), b, y, c)
        pack ? copyto!(buffer, p, array, g, run) : copyto!(array, g, buffer, p, run)
        p += run
    end
    return nothing
end

# One direction of a stage: the box (sxs, sys) to rank `dest` and, from rank `source`, the strip for the box (rxs, rys)
# into receive buffer `slot` (both -1 past an open edge: nothing sent or received). A rank that is its own neighbour
# copies its strip without MPI.
function _shift!(plan::HaloExchangePlan, array, X, Y, sxs, sys, dest::Int, rxs, rys, source::Int, slot::Int)
    count = plan.outer[1] * plan.outer[2] * plan.outer[3] * length(rxs) * length(rys)
    received = plan.receive[slot]
    dest >= 0 && _box!(plan.send, array, X, Y, sxs, sys, plan, true)
    me = rank(plan.context)
    if dest == me && source == me
        copyto!(received, 1, plan.send, 1, count)
    elseif dest >= 0 || source >= 0
        comm = _comm(plan.context)
        null = Int(MPI.API.MPI_PROC_NULL[])                         # an Int, as dest and source: no boxing
        GC.@preserve plan begin
            MPI.API.MPI_Sendrecv(pointer(plan.send), dest >= 0 ? count : 0, plan.datatype, dest >= 0 ? dest : null,
                                 plan.tag, pointer(received), source >= 0 ? count : 0, plan.datatype,
                                 source >= 0 ? source : null, plan.tag, comm, MPI.API.MPI_STATUS_IGNORE[])
        end
    end
    return nothing
end

# the strip received in `slot` into the halo box (xs, ys), when it came from a neighbour
_unpack_received!(array, X, Y, xs, ys, source::Int, slot::Int, plan::HaloExchangePlan) =
    source >= 0 && _box!(plan.receive[slot], array, X, Y, xs, ys, plan, false)

# array[box (xs, ys)] += the strip received in `slot` (the adjoint of a halo filled from a neighbour)
function _add_received!(array, X, Y, xs, ys, slot::Int, plan::HaloExchangePlan)
    A, B, C = plan.outer
    received = plan.receive[slot]
    run = A * length(xs)
    p = 0
    for c in 1:C, y in ys, b in 1:B
        g = _at(A, X, B, Y, first(xs), b, y, c) - 1
        @inbounds for k in 1:run
            array[g+k] += received[p+k]
        end
        p += run
    end
    return nothing
end

# The open-edge halo box (xs, ys) from the block's edge column (along_x) or row `edge`: copies of it (:replicate) or zeros
function _fill_halo!(array, X, Y, xs, ys, edge::Int, plan::HaloExchangePlan{T}, along_x::Bool) where T
    A, B, C = plan.outer
    if plan.boundary === :zero
        for c in 1:C, y in ys, b in 1:B
            g = _at(A, X, B, Y, first(xs), b, y, c) - 1
            @inbounds for k in 1:A*length(xs)
                array[g+k] = zero(T)
            end
        end
    elseif along_x
        for c in 1:C, y in ys, b in 1:B, x in xs
            copyto!(array, _at(A, X, B, Y, x, b, y, c), array, _at(A, X, B, Y, edge, b, y, c), A)
        end
    else
        for c in 1:C, y in ys, b in 1:B
            copyto!(array, _at(A, X, B, Y, first(xs), b, y, c), array, _at(A, X, B, Y, first(xs), b, edge, c), A * length(xs))
        end
    end
    return nothing
end

# The adjoint of _fill_halo!: with :replicate, the edge column (row) += the sum of the halo box's columns (rows), summed
# first in order; with :zero, nothing
function _sum_halo!(array, X, Y, xs, ys, edge::Int, plan::HaloExchangePlan, along_x::Bool)
    plan.boundary === :zero && return nothing
    A, B, C = plan.outer
    if along_x
        for c in 1:C, y in ys, b in 1:B
            e = _at(A, X, B, Y, edge, b, y, c) - 1
            @inbounds for a in 1:A
                s = array[_at(A, X, B, Y, first(xs), b, y, c)+a-1]
                for x in first(xs)+1:last(xs)
                    s += array[_at(A, X, B, Y, x, b, y, c)+a-1]
                end
                array[e+a] += s
            end
        end
    else
        for c in 1:C, b in 1:B
            for x in xs
                e = _at(A, X, B, Y, x, b, edge, c) - 1
                @inbounds for a in 1:A
                    s = array[_at(A, X, B, Y, x, b, first(ys), c)+a-1]
                    for y in first(ys)+1:last(ys)
                        s += array[_at(A, X, B, Y, x, b, y, c)+a-1]
                    end
                    array[e+a] += s
                end
            end
        end
    end
    return nothing
end

function _check_halo_array(array, dims, what, plan::HaloExchangePlan{T}) where T
    array isa DenseArray{T} ||
        _halo_fail(ArgumentError("the $what must be a dense array of element type $T, not $(typeof(array))"), plan)
    size(array) == dims || _halo_fail(DimensionMismatch("$what of size $(size(array)), not $dims"), plan)
    return nothing
end

@noinline function _halo_fail(failure, plan::HaloExchangePlan)
    nranks(plan.context) > 1 && abort_on_rank_failure(failure, backtrace(), plan.context; label = "HALO_PLAN_FAILURE")
    throw(failure)
end
