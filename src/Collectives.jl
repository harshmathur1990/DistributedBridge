# Collective operations on a context. Every rank of the context calls each of them, in the same order; on a serial
# context they return their input, as on one rank.

"""
    barrier(context)

Returns once every rank of the context has called it.
"""
function barrier(context::Context)
    comm = _comm(context)
    comm === nothing || MPI.Barrier(comm)
    return nothing
end

"""
    broadcast_object(value, context; root = root(context))

`root`'s `value` on every rank (serialized; for metadata, not for large arrays: use [`broadcast_buffer!`](@ref)). The
value given on the other ranks is ignored.
"""
function broadcast_object(value, context::Context; root::Integer = context.root)
    comm = _comm(context)
    comm === nothing && return value
    _check_root(root, context)
    return MPI.bcast(value, comm; root = root)
end

"""
    broadcast_buffer!(buffer, context; root = root(context)) -> buffer

Overwrites `buffer` on every rank with `root`'s (a dense array of an MPI element type, of the same size on every rank).
"""
function broadcast_buffer!(buffer::AbstractArray, context::Context; root::Integer = context.root)
    comm = _comm(context)
    comm === nothing && return buffer
    _check_root(root, context)
    MPI.Bcast!(buffer, comm; root = root)
    return buffer
end

"""
    global_sum(value, context), global_max(value, context), global_min(value, context)

The sum, maximum or minimum over ranks of a number, or elementwise of an array (a new array; the argument is kept), on
every rank.
"""
global_sum(value, context::Context) = _allreduce(value, +, context)
global_max(value, context::Context) = _allreduce(value, max, context)
global_min(value, context::Context) = _allreduce(value, min, context)
@doc (@doc global_sum) global_max
@doc (@doc global_sum) global_min

"""
    global_sum!(array, context), global_max!(array, context), global_min!(array, context) -> array

The elementwise sum, maximum or minimum over ranks of `array`, written into it on every rank.
"""
global_sum!(array::AbstractArray, context::Context) = _allreduce!(array, +, context)
global_max!(array::AbstractArray, context::Context) = _allreduce!(array, max, context)
global_min!(array::AbstractArray, context::Context) = _allreduce!(array, min, context)
@doc (@doc global_sum!) global_max!
@doc (@doc global_sum!) global_min!

"""
    any_rank(flag, context), all_ranks(flag, context)

Whether `flag` is true on at least one rank, or on every rank, the same answer on every rank. Use them to agree before
a branch that changes which collectives follow.
"""
any_rank(flag::Bool, context::Context) = global_max(Int(flag), context) == 1
all_ranks(flag::Bool, context::Context) = global_min(Int(flag), context) == 1
@doc (@doc any_rank) all_ranks

"""
    gather_object(value, context; root = root(context))

On `root`, the vector of every rank's `value` in rank order; `nothing` on the other ranks (serialized; for metadata).
"""
function gather_object(value, context::Context; root::Integer = context.root)
    comm = _comm(context)
    comm === nothing && return [value]
    _check_root(root, context)
    return MPI.gather(value, comm; root = root)
end

function _allreduce(value, op, context::Context)
    comm = _comm(context)
    comm === nothing && return value isa AbstractArray ? copy(value) : value
    return MPI.Allreduce(value, op, comm)
end

function _allreduce!(array::AbstractArray, op, context::Context)
    comm = _comm(context)
    comm === nothing || MPI.Allreduce!(array, op, comm)
    return array
end

_check_root(root, context::Context) = 0 <= root < context.size ||
    throw(ArgumentError("root $root is outside the context's $(context.size) ranks"))
