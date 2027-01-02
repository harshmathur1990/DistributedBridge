# The communication context: which processes take part, on which communicator, and who owns MPI and that communicator.

const _THREAD_LEVELS = Dict(:single => MPI.THREAD_SINGLE, :funneled => MPI.THREAD_FUNNELED,
                            :serialized => MPI.THREAD_SERIALIZED, :multiple => MPI.THREAD_MULTIPLE)

"""
    Context

The processes that communicate, and the communicator they use. Create one with [`initialize_parallel`](@ref) (MPI) or
[`serial_context`](@ref) (one process, no MPI), and end it with [`finalize_parallel!`](@ref).

A parallel context communicates on a duplicate of the communicator it was given, made once when it is created, so its
messages can never match those of the application or of another context on the same processes. It frees only that
duplicate, never the caller's communicator. MPI is finalized only if a context initialized it, and only when the last
open context is finalized: closing the context that initialized MPI leaves the others working.

MPI calls are made only by the thread that created the context, which at thread level `single` or `funneled` must be
the thread that initialized MPI; Julia threads may run inside rank-local work between communication calls. At thread
level `serialized` or `multiple`, where contexts can belong to different threads, the application serializes the
creation and finalization of contexts: a context created while the last one is being finalized can find MPI finalized.
"""
mutable struct Context
    const parallel::Bool
    const rank::Int
    const size::Int
    const root::Int
    comm::Union{Nothing,MPI.Comm}
    const owns_mpi::Bool
    const thread::Int
    open::Bool                  # created by initialize_parallel and not finalized yet
    next_tag::Int               # the first MPI tag no plan of this context has reserved yet
end

# MPI guarantees tags up to 32767; a context hands them to its plans in the order they are created
const _FIRST_TAG = 1
const _LAST_TAG = 32767

# the contexts of initialize_parallel still open, and whether one that initialized MPI has been finalized: MPI is
# finalized when both say so
const _STATE_LOCK = ReentrantLock()
const _OPEN_CONTEXTS = Ref(0)
const _FINALIZE_PENDING = Ref(false)

"""
    initialize_parallel(; comm = nothing, parallel = true, threadlevel = :funneled, root = 0) -> Context

A context on the processes of `comm` (`nothing`: `MPI.COMM_WORLD`). MPI is initialized at `threadlevel` (`:single`,
`:funneled`, `:serialized`, `:multiple`) unless it already is; then the level it was initialized with must be at least
`threadlevel`. `root` is the rank that sends and receives the data of root-based operations (scatter, gather, object
broadcast); it must lie in the communicator.

`parallel = false` initializes MPI in the same way but returns a single-process context without a communicator, for an
application that runs one process but needs MPI initialized (for example, for a library that uses `MPI.COMM_SELF`).
"""
function initialize_parallel(; comm::Union{Nothing,MPI.Comm} = nothing, parallel::Bool = true,
                             threadlevel::Symbol = :funneled, root::Integer = 0)
    haskey(_THREAD_LEVELS, threadlevel) ||
        throw(ArgumentError("threadlevel must be one of $(join(sort!(collect(keys(_THREAD_LEVELS))), ", "))"))
    required = _THREAD_LEVELS[threadlevel]
    owns = !MPI.Initialized()
    if owns
        provided = MPI.Init(threadlevel = threadlevel)
        provided >= required || throw(ArgumentError("MPI provides thread level $provided; $threadlevel is required"))
    else
        MPI.Finalized() && throw(ArgumentError("MPI has been finalized; a context cannot be created"))
        MPI.Query_thread() >= required || throw(ArgumentError(
            "MPI was initialized with thread level $(MPI.Query_thread()); $threadlevel is required"))
    end
    # below `serialized` only the thread that initialized MPI may call it, and every call of the context comes from the
    # thread that creates it
    MPI.Query_thread() >= MPI.THREAD_SERIALIZED || MPI.Is_thread_main() || throw(ArgumentError(
        "MPI was initialized on another thread at thread level $(MPI.Query_thread()): create the context, and use it, on " *
        "the thread that initialized MPI"))
    context = if parallel
        base = comm === nothing ? MPI.COMM_WORLD : comm
        size = MPI.Comm_size(base)
        0 <= root < size || throw(ArgumentError("root $root is outside the communicator of $size ranks"))
        duplicate = MPI.Comm_dup(base)
        Context(true, MPI.Comm_rank(duplicate), size, Int(root), duplicate, owns, Threads.threadid(), true, _FIRST_TAG)
    else
        Context(false, 0, 1, 0, nothing, owns, Threads.threadid(), true, _FIRST_TAG)
    end
    lock(() -> (_OPEN_CONTEXTS[] += 1), _STATE_LOCK)
    return context
end

"""
    serial_context() -> Context

A single-process context that uses no MPI. Every collective on it returns its input, as it would on one rank.
"""
serial_context() = Context(false, 0, 1, 0, nothing, false, Threads.threadid(), false, _FIRST_TAG)

"""
    finalize_parallel!(context)

Frees the context's communicator. MPI is finalized when this is the last open context and some context initialized
MPI (this one or one finalized earlier); otherwise MPI stays initialized for the contexts still open, or for the
application that initialized it. Call it on the thread that created the context; safe to call more than once. Free
every other resource that communicates on the context (plans, workers) first.

MPI may be finalized only on the thread that initialized it. When the last context is closed on another thread (at
thread level `serialized` or `multiple`, where contexts can belong to any thread), the context is closed and MPI's
finalization stays pending: [`finalize_mpi!`](@ref) completes it on the initializing thread, and otherwise MPI.jl
finalizes MPI when the process exits normally.
"""
function finalize_parallel!(context::Context)
    context.open || return nothing
    assert_mpi_thread(context)
    context.comm !== nothing && MPI.Initialized() && !MPI.Finalized() && MPI.free(context.comm)
    context.comm = nothing
    context.open = false
    finalize = lock(_STATE_LOCK) do
        _OPEN_CONTEXTS[] -= 1
        context.owns_mpi && (_FINALIZE_PENDING[] = true)
        _FINALIZE_PENDING[] && _OPEN_CONTEXTS[] == 0
    end
    finalize && MPI.Is_thread_main() && _finalize_mpi()     # elsewhere it stays pending for finalize_mpi! or the exit
    return nothing
end

"""
    finalize_mpi!() -> Bool

Completes a pending finalization of MPI: when every context is closed, a context initialized MPI, and the last one was
closed on a thread other than the one that initialized MPI. Call it on that thread. Returns whether MPI was finalized
by this call; does nothing (and returns false) when no finalization is pending. Throws on any other thread, and then
the finalization stays pending.
"""
function finalize_mpi!()
    pending = lock(() -> _FINALIZE_PENDING[] && _OPEN_CONTEXTS[] == 0, _STATE_LOCK)
    pending && MPI.Initialized() && !MPI.Finalized() || return false
    MPI.Is_thread_main() || throw(ArgumentError("MPI is finalized on the thread that initialized it"))
    _finalize_mpi()
    return true
end

function _finalize_mpi()
    MPI.Initialized() && !MPI.Finalized() && MPI.Finalize()
    lock(() -> (_FINALIZE_PENDING[] = false), _STATE_LOCK)
    return true
end

"""Whether the context runs on several MPI processes (a parallel context of one rank counts as parallel)."""
isparallel(context::Context) = context.parallel
"""This process's rank in the context (0-based)."""
rank(context::Context) = context.rank
"""The number of processes in the context."""
nranks(context::Context) = context.size
"""The rank that sends and receives the data of root-based operations."""
root(context::Context) = context.root
"""Whether this process is the context's root."""
isroot(context::Context) = context.rank == context.root

"""
    communicator(context) -> MPI.Comm

The context's own communicator (its duplicate), for an application's MPI calls that do not go through the library
yet. Messages sent on it match only messages on it; use it, not the communicator the context was created from. Throws
for a serial or finalized context.
"""
function communicator(context::Context)
    context.parallel || throw(ArgumentError("a serial context has no communicator"))
    context.comm === nothing && throw(ArgumentError("the context has been finalized"))
    return context.comm
end

"""
    assert_mpi_thread(context)

Throws when called from a thread other than the one that created the context: MPI is called only from that thread.
"""
function assert_mpi_thread(context::Context)
    Threads.threadid() == context.thread || throw(ArgumentError(
        "MPI operation attempted from Julia thread $(Threads.threadid()); MPI is restricted to thread $(context.thread), " *
        "which created the context"))
    return nothing
end

# the communicator of a parallel context, from its own thread; nothing for a serial one
function _comm(context::Context)
    context.parallel || return nothing
    assert_mpi_thread(context)
    return communicator(context)
end

"""
    abort_on_rank_failure(exception, backtrace, context; label = "RANK_FAILURE")

Prints the failure at once (`label rank=R of N`, then the error and its backtrace) and, when MPI runs more than one
process, aborts the MPI job: every process of `MPI.COMM_WORLD`, also those outside the context (a failure on a context
of one rank, split from a larger job, would otherwise leave the other processes waiting in a job-wide collective). An exception on one rank
otherwise leaves the others waiting in their next collective, and the failing rank waits too in any collective cleanup
before its error is printed. Call it in a `catch` before any collective cleanup; in a single-process run it only prints,
and the caller rethrows.

Below thread level `serialized` MPI may be called only from the thread that initialized it: there, on any other thread,
this only prints, without calling MPI, and the failure must reach that thread to abort the job (an exception in a task
reaches it through `fetch` or `wait`; see [`with_rank_failure_abort`](@ref)).

The abort goes through `MPI.COMM_WORLD`, not the context's communicator: MPICH ends a process stalled outside MPI (in
a sleep, or a long computation) only on an abort of `COMM_WORLD`; an abort on another communicator waits for the other
ranks to make MPI progress, and so never ends a rank that does not.
"""
function abort_on_rank_failure(exception, backtrace, context::Context; label::AbstractString = "RANK_FAILURE")
    message = sprint(showerror, exception, backtrace)
    println(stderr, label, " rank=", context.rank, " of ", context.size, "\n", message)
    flush(stderr)
    MPI.Initialized() && !MPI.Finalized() || return nothing
    MPI.Query_thread() >= MPI.THREAD_SERIALIZED || MPI.Is_thread_main() || return nothing   # MPI not callable here
    MPI.Comm_size(MPI.COMM_WORLD) > 1 && MPI.Abort(MPI.COMM_WORLD, 1)
    return nothing
end

"""
    with_rank_failure_abort(f, context; label = "RANK_FAILURE")

Runs `f()`; an exception aborts every rank through [`abort_on_rank_failure`](@ref) (in a single-process run it is
printed and rethrown). Call it on the context's thread (it throws elsewhere): work that `f` runs on other threads
reports its failures here when `f` waits for it (`fetch`, `wait`, `@sync`), and the abort is made from this thread.
"""
function with_rank_failure_abort(f, context::Context; label::AbstractString = "RANK_FAILURE")
    assert_mpi_thread(context)
    try
        return f()
    catch exception
        abort_on_rank_failure(exception, catch_backtrace(), context; label = label)
        rethrow()
    end
end

# `count` consecutive MPI tags for a plan of the context, the same on every rank: _agree_descriptor, then _take_tags!.
function _reserve_tags!(context::Context, count::Integer, descriptor::UInt64)
    base = _agree_descriptor(context, count, descriptor)
    _take_tags!(context, count)
    return base
end

# The first of the `count` tags a plan would take, once every rank agrees on it (collective; the tags are not taken).
# Plans are created collectively, in the same order on every rank: one reduction compares the first free tag and
# `descriptor` (a deterministic digest of everything the plan's messages depend on, its kind first: see _digest) across
# the ranks, so a rank that created other plans, the same plans in another order, or another kind of plan, makes the
# creation fail on every rank. Every plan's creation makes this reduction as its first after the argument check, before
# any collective of its own, so ranks creating different kinds of plan meet in it and fail, rather than in
# incompatible collectives. A plan takes its tags (_take_tags!) only after every check.
function _agree_descriptor(context::Context, count::Integer, descriptor::UInt64)
    base = context.next_tag
    base + count - 1 <= _LAST_TAG || throw(ArgumentError("the context has no $count MPI tags left (it reserved $(base - 1))"))
    if context.parallel
        d = Int64(descriptor >> 1)                          # 63 bits, so the negation cannot overflow
        extremes = global_max!(Int64[base, d, -base, -d], context)   # maxima, and minima as -max(-x)
        extremes[1] == -extremes[3] && extremes[2] == -extremes[4] || throw(ArgumentError(
            "ranks created different plans, or the same plans in another order: create the context's plans in the same " *
            "order, with the same arguments, on every rank"))
    end
    return base
end

# takes the `count` tags _agree_descriptor agreed on (local: every rank takes them, after the same checks)
_take_tags!(context::Context, count::Integer) = (context.next_tag += count; nothing)

# FNV-1a over the bytes of the values: the same on every process (unlike `hash`, which hashes a Symbol by its address).
# A vector of integers counts as its elements in order, then a separator of its own, so ([1, 2], 3) and ([1], 2, 3)
# differ.
function _digest(values...)
    h = 0xcbf29ce484222325
    for value in values
        if value isa AbstractVector
            for x in value
                h = _digest_bytes(h, x)
            end
            h = (h ⊻ 0xfe) * 0x100000001b3
        else
            h = _digest_bytes(h, value)
        end
    end
    return h
end

# the bytes of a string, or of an integer as an Int64 (least significant first), then a separator, so (12, 3) and
# (1, 23) differ
function _digest_bytes(h::UInt64, value)
    if value isa AbstractString
        for byte in codeunits(value)
            h = (h ⊻ byte) * 0x100000001b3
        end
    else
        x = reinterpret(UInt64, Int64(value))
        for k in 0:7
            h = (h ⊻ ((x >> (8k)) & 0xff)) * 0x100000001b3
        end
    end
    return (h ⊻ 0xff) * 0x100000001b3
end
