# The client side of the worker protocol (docs/design/worker-protocol.md): a connection from this process to a worker (a
# Python program of one or more ranks) that runs operations the application registered by name.

const _MAGIC = b"DBWK"
const _VERSION = 1
const _MIN_VERSION = 1
const _HELLO, _READY, _REQUEST, _RESPONSE, _ERROR, _SHUTDOWN, _BYE = 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07
const _REUSE_INPUTS = 0x01
const _FATAL = 0x01
const _DTYPE_CODES = Dict{DataType,UInt8}(Float32 => 1, Float64 => 2, Int32 => 3, Int64 => 4, UInt8 => 5)
const _CODE_TYPES = Dict{UInt8,DataType}(v => k for (k, v) in _DTYPE_CODES)
const _DTYPE_NAMES = Dict{String,DataType}("float32" => Float32, "float64" => Float64, "int32" => Int32,
                                           "int64" => Int64, "uint8" => UInt8)
const _CHUNK_BYTES = 1 << 24                # a converted payload moves through a buffer of this many bytes

"""
    WorkerError(kind, message, fatal)

An error frame from a worker: `kind` its class (`"refused"`, `"arguments"`, `"unknown-operation"`, `"reuse"`, or the
worker's exception type), `message` its text, `fatal` whether the worker has stopped (after a fatal error the client is
closed). A refused request leaves the worker serving.
"""
struct WorkerError <: Exception
    kind::String
    message::String
    fatal::Bool
end
Base.showerror(io::IO, e::WorkerError) =
    print(io, "worker ", e.fatal ? "failed" : "refused the request", " (", e.kind, "): ", e.message)

"""An array of an operation, as the worker announced it: name, element type, number of dimensions, the dimension its
ranks split it along (0: none), whether an input may be reused and whether an output may be absent."""
struct WorkerArray
    name::Symbol
    eltype::DataType
    ndims::Int
    axis::Int
    reusable::Bool
    optional::Bool
end

"""An operation the worker offers: its input and output arrays."""
struct WorkerOperation
    inputs::Vector{WorkerArray}
    outputs::Vector{WorkerArray}
end

"""
    WorkerClient

A connection to a worker; make one with [`launch_worker`](@ref) or [`connect_worker`](@ref), and end it with
`close`. [`execute!`](@ref) sends a request and waits for its answer; one request at a time (calls from several tasks
are serialized). The client's state is its own: an opaque handle.
"""
mutable struct WorkerClient
    socket::Sockets.TCPSocket
    process::Union{Nothing,Base.Process}
    log::Union{Nothing,IO}
    world::Int
    version::Int
    operations::Dict{Symbol,WorkerOperation}
    lock::ReentrantLock
    open::Bool
    next_id::UInt64
    head::IOBuffer                  # a frame's header and descriptors, reused
    chunk::Vector{UInt8}            # converted payloads, reused
end

"""The number of ranks of the worker."""
worker_ranks(w::WorkerClient) = w.world

"""The worker's operations: a `Dict` from name (Symbol) to [`WorkerOperation`](@ref)."""
worker_operations(w::WorkerClient) = w.operations

Base.isopen(w::WorkerClient) = w.open

# ---- encoding ----

_put_string(io, s::AbstractString, ::Type{L}) where L = (data = codeunits(s); write(io, htol(L(length(data)))); write(io, data))

function _put_metadata(io, metadata)
    write(io, htol(UInt32(length(metadata))))
    for (key, value) in pairs(metadata)
        _put_string(io, string(key), UInt16)
        if value isa Bool
            write(io, 0x00, UInt8(value))
        elseif value isa Integer
            write(io, 0x01, htol(Int64(value)))
        elseif value isa AbstractFloat
            write(io, 0x02, htol(Float64(value)))
        elseif value isa AbstractString
            write(io, 0x03); _put_string(io, value, UInt32)
        else
            throw(ArgumentError("metadata $key: a $(typeof(value)) is not a Bool, integer, float or string"))
        end
    end
end

function _put_head(io, kind, flags, id, name, metadata, descriptors)
    truncate(io, 0); seekstart(io)
    write(io, _MAGIC, htol(UInt16(_VERSION)), kind, flags, htol(UInt64(id)))
    _put_string(io, name, UInt16)
    _put_metadata(io, metadata)
    write(io, htol(UInt32(length(descriptors))))
    for (name, T, dims) in descriptors
        _put_string(io, string(name), UInt16)
        write(io, _DTYPE_CODES[T], UInt8(length(dims)))
        for d in dims
            write(io, htol(UInt64(d)))
        end
        write(io, htol(UInt64(prod(dims; init = 1) * sizeof(T))))
    end
    return io
end

# the payload of `value` as elements of type W, in column-major order: from its own memory when it is a dense array of
# W, else converted a chunk at a time
function _write_payload(w::WorkerClient, value::AbstractArray, ::Type{W}) where W
    if value isa DenseArray{W} && ENDIAN_BOM == 0x04030201
        GC.@preserve value unsafe_write(w.socket, pointer(value), sizeof(value))
        return nothing
    end
    per = length(w.chunk) ÷ sizeof(W)
    buffer = reinterpret(W, view(w.chunk, 1:per*sizeof(W)))
    n, i = length(value), 0
    while i < n
        m = min(per, n - i)
        @inbounds for j in 1:m
            buffer[j] = htol(convert(W, value[i+j]))
        end
        GC.@preserve w unsafe_write(w.socket, pointer(w.chunk), m * sizeof(W))
        i += m
    end
    return nothing
end

# ---- decoding ----

struct _Frame
    kind::UInt8
    version::Int
    flags::UInt8
    id::UInt64
    name::String
    metadata::Dict{String,Any}
    arrays::Vector{Tuple{Symbol,DataType,Vector{Int}}}
end

_get(s, ::Type{T}) where T = ltoh(read(s, T))
_get_string(s, ::Type{L}) where L = String(read(s, Int(_get(s, L))))

function _read_frame(s)
    magic = read(s, 4)
    length(magic) == 4 || throw(EOFError())
    magic == _MAGIC || throw(ArgumentError("not a worker-protocol frame (magic $(repr(String(magic))))"))
    version = Int(_get(s, UInt16)); kind = read(s, UInt8); flags = read(s, UInt8); id = _get(s, UInt64)
    name = _get_string(s, UInt16)
    metadata = Dict{String,Any}()
    for _ in 1:_get(s, UInt32)
        key = _get_string(s, UInt16)
        t = read(s, UInt8)
        metadata[key] = t == 0x00 ? read(s, UInt8) != 0 : t == 0x01 ? _get(s, Int64) : t == 0x02 ? _get(s, Float64) :
                        t == 0x03 ? _get_string(s, UInt32) :
                        throw(ArgumentError("metadata $key: unknown value type $t"))
    end
    arrays = Tuple{Symbol,DataType,Vector{Int}}[]
    for _ in 1:_get(s, UInt32)
        array = Symbol(_get_string(s, UInt16))
        code = read(s, UInt8); nd = read(s, UInt8)
        haskey(_CODE_TYPES, code) || throw(ArgumentError("array $array: unknown dtype code $code"))
        dims = [Int(_get(s, UInt64)) for _ in 1:nd]
        T = _CODE_TYPES[code]
        _get(s, UInt64) == prod(dims; init = 1) * sizeof(T) ||
            throw(ArgumentError("array $array: a byte length that disagrees with its dimensions"))
        push!(arrays, (array, T, dims))
    end
    return _Frame(kind, version, flags, id, name, metadata, arrays)
end

# the next payload, of `n` elements of type W, into `destination` (any element type): straight into its memory when it
# is a dense array of W, else through the chunk
function _read_payload!(w::WorkerClient, destination::AbstractArray, ::Type{W}, n::Int) where W
    if destination isa DenseArray{W} && ENDIAN_BOM == 0x04030201
        GC.@preserve destination unsafe_read(w.socket, pointer(destination), n * sizeof(W))
        return destination
    end
    per = length(w.chunk) ÷ sizeof(W)
    buffer = reinterpret(W, view(w.chunk, 1:per*sizeof(W)))
    i = 0
    while i < n
        m = min(per, n - i)
        GC.@preserve w unsafe_read(w.socket, pointer(w.chunk), m * sizeof(W))
        @inbounds for j in 1:m
            destination[i+j] = ltoh(buffer[j])
        end
        i += m
    end
    return destination
end

function _skip_payload(w::WorkerClient, nbytes::Int)
    while nbytes > 0
        m = min(nbytes, length(w.chunk))
        GC.@preserve w unsafe_read(w.socket, pointer(w.chunk), m)
        nbytes -= m
    end
end

function _parse_arrays(list::AbstractString)
    isempty(list) && return WorkerArray[]
    map(split(list, ',')) do entry
        parts = split(entry, ':')
        length(parts) >= 3 && haskey(_DTYPE_NAMES, parts[2]) ||
            throw(ArgumentError("worker announced an array as $(repr(entry))"))
        axis = 0; reusable = optional = false
        for flag in parts[4:end]
            startswith(flag, "axis=") ? (axis = parse(Int, flag[6:end])) :
            flag == "reusable" ? (reusable = true) : flag == "optional" ? (optional = true) :
            throw(ArgumentError("worker announced an array as $(repr(entry))"))
        end
        WorkerArray(Symbol(parts[1]), _DTYPE_NAMES[parts[2]], parse(Int, parts[3]), axis, reusable, optional)
    end
end

# ---- connection ----

"""
    connect_worker(host, port; token, timeout = 180, port_file = nothing, process = nothing, log = nothing)
        -> WorkerClient

Connects to a worker at `host:port` (with `port = 0`, the port the worker writes to `port_file`, waited for) and runs
the handshake with `token`, retrying until `timeout` seconds have passed, or until `process` (the worker's launcher,
if this process started it) has exited. The deadline bounds every wait: a connection attempt, and a worker that accepts
the connection but never answers the handshake. The client takes `process` and `log` (an open stream) and closes them with
itself. A refused handshake (another token, no common protocol version) throws a [`WorkerError`](@ref).
"""
function connect_worker(host::AbstractString, port::Integer; token::AbstractString, timeout::Real = 180,
                        port_file = nothing, process = nothing, log = nothing)
    timeout > 0 || throw(ArgumentError("the timeout must be positive"))
    deadline = time() + timeout
    last_problem = "no attempt"
    while time() < deadline
        process === nothing || process_running(process) || error("the worker exited before it answered the handshake")
        p = Int(port)
        if p == 0
            port_file === nothing && throw(ArgumentError("port 0 needs the port_file the worker reports its port in"))
            text = isfile(port_file) ? strip(read(port_file, String)) : ""
            p = something(tryparse(Int, text), 0)
        end
        if p > 0
            socket = Sockets.TCPSocket()
            connected = try
                _within(socket, deadline - time(), "connecting to the worker") do
                    Sockets.connect(socket, host, p)
                end
                true
            catch exception
                exception isa Base.IOError || exception isa _Timeout || rethrow()
                last_problem = sprint(showerror, exception)
                isopen(socket) && close(socket)
                false
            end
            if connected
                try
                    return _within(() -> _handshake(socket, token, process, log), socket, deadline - time(),
                                   "the worker's answer to the handshake")
                catch exception
                    exception isa _Timeout || rethrow()
                    error("timed out after $timeout s connecting to the worker at $host:$p: " *
                          sprint(showerror, exception))
                end
            end
        else
            last_problem = "the worker has not reported its port in $port_file"
        end
        sleep(0.2)
    end
    error("timed out after $timeout s connecting to the worker at $host:$port: $last_problem")
end

# Closes a connection at once. `close` waits for a write still pending on the socket, which a peer that stopped reading
# never completes: shutdown(2) on its descriptor first makes that write fail.
function _sever(socket)
    isopen(socket) || return nothing
    try
        ccall(:shutdown, Cint, (Cint, Cint), reinterpret(Cint, Base._fd(socket)), 2)
    catch               # no descriptor (not connected yet): close alone ends it
    end
    close(socket)
    return nothing
end

"""A wait on a worker's socket that took longer than its deadline (the socket has been closed)."""
struct _Timeout <: Exception
    what::String
    seconds::Float64
end
Base.showerror(io::IO, e::_Timeout) = print(io, e.what, ": no answer within ", round(e.seconds; digits = 1), " s")

# f(), with `socket` closed once `seconds` have passed: a read, write or connection blocked on it then fails, and that
# failure is reported as a _Timeout
function _within(f, socket, seconds::Real, what::AbstractString)
    seconds > 0 || (_sever(socket); throw(_Timeout(what, 0.0)))
    fired = Ref(false)
    timer = Timer(_ -> (fired[] = true; _sever(socket)), seconds)
    try
        return f()
    catch exception
        fired[] && !(exception isa WorkerError) && throw(_Timeout(what, Float64(seconds)))
        rethrow()
    finally
        close(timer)
    end
end

function _handshake(socket, token, process, log)
    w = WorkerClient(socket, process, log, 0, _VERSION, Dict{Symbol,WorkerOperation}(), ReentrantLock(), true, 0,
                     IOBuffer(), Vector{UInt8}(undef, _CHUNK_BYTES))
    try
        _put_head(w.head, _HELLO, 0x00, 0, "",
                  (token = String(token), min_version = _MIN_VERSION, max_version = _VERSION), ())
        write(socket, take!(w.head))
        flush(socket)
        frame = _read_frame(socket)
        if frame.kind == _ERROR
            throw(WorkerError(frame.name, string(get(frame.metadata, "message", "")), true))
        end
        frame.kind == _READY || throw(ArgumentError("the worker answered HELLO with frame kind $(frame.kind)"))
        _MIN_VERSION <= frame.version <= _VERSION || throw(ArgumentError("the worker chose protocol version $(frame.version)"))
        w.version = frame.version
        w.world = Int(frame.metadata["world"])
        for (key, value) in frame.metadata
            m = match(r"^op\.(.+)\.inputs$", key)
            m === nothing && continue
            name = m.captures[1]
            w.operations[Symbol(name)] = WorkerOperation(_parse_arrays(value),
                                                         _parse_arrays(frame.metadata["op.$name.outputs"]))
        end
    catch
        isopen(socket) && close(socket)
        rethrow()
    end
    return w
end

"""
    launch_worker(command::Cmd; host = gethostname(), directory = pwd(), name = "worker", timeout = 180,
                  environment = ()) -> WorkerClient

Starts the worker `command` (its output to a log file in `directory`) and connects to it. The worker learns its launch
from the environment: `BRIDGE_WORKER_TOKEN` (a fresh secret), `BRIDGE_WORKER_PORT_FILE` (where it reports the free port it
binds) and `BRIDGE_WORKER_PORT` (0), plus `environment` (pairs); `distributed_bridge.worker.environment()` reads them
in Python. A worker that exits or never answers within `timeout` seconds is stopped, and the launch throws.
"""
function launch_worker(command::Cmd; host::AbstractString = gethostname(), directory::AbstractString = pwd(),
                       name::AbstractString = "worker", timeout::Real = 180, environment = ())
    mkpath(directory)
    token = bytes2hex(read("/dev/urandom", 16))
    launch = "$name-$(gethostname())-$(getpid())-$(time_ns())"
    port_file = joinpath(abspath(directory), "$launch.port")
    log = open(joinpath(directory, "$launch.log"), "w")
    cmd = addenv(command, "BRIDGE_WORKER_TOKEN" => token, "BRIDGE_WORKER_PORT_FILE" => port_file,
                 "BRIDGE_WORKER_PORT" => "0", environment...)
    process = run(pipeline(cmd; stdout = log, stderr = log); wait = false)
    try
        return connect_worker(host, 0; token, timeout, port_file, process, log)
    catch
        _stop(process, 10.0)
        close(log)
        rethrow()
    end
end

# ---- requests ----

"""
    execute!(outputs, worker, operation, inputs; metadata = (;), inputs_name = nothing, reuse_inputs = false,
             timeout = nothing) -> NamedTuple of Bools

Runs `operation` (a Symbol) on the worker: sends `inputs` (a NamedTuple of arrays, by the names the worker announced)
and `metadata` (a NamedTuple of Bool, integer, float or string values, sent in binary), and receives the outputs into
`outputs` (a NamedTuple of arrays of the right sizes, any element type: converted as they arrive). Returns, for each name
of `outputs`, whether the worker returned it (an optional output may be absent; that array is left as it was).

Each input is sent as the element type the worker announced, from its own memory when it already is a dense array of
that type, else converted a chunk at a time; nothing of the array's size is allocated. `inputs_name` keeps the reusable
inputs on the worker under that name; with `reuse_inputs = true` they are left out of `inputs` and the worker uses those
it kept (the same objects, so the operation can tell).

A refused request throws a [`WorkerError`](@ref) and the worker keeps serving; a fatal one closes the client. With
`timeout` (seconds), a request not answered in time closes the connection (which ends the worker) and throws.
"""
function execute!(outputs::NamedTuple, w::WorkerClient, operation::Symbol, inputs::NamedTuple;
                  metadata::NamedTuple = NamedTuple(), inputs_name::Union{Nothing,AbstractString} = nothing,
                  reuse_inputs::Bool = false, timeout::Union{Nothing,Real} = nothing)
    lock(w.lock) do
        w.open || throw(ArgumentError("the worker client is closed"))
        op = get(w.operations, operation, nothing)
        op === nothing && throw(ArgumentError(
            "the worker has no operation $operation; it has $(join(sort!(collect(keys(w.operations))), ", "))"))
        reuse_inputs && inputs_name === nothing && throw(ArgumentError("reuse_inputs needs inputs_name"))
        sent = _sent_inputs(op, inputs, reuse_inputs)
        # the payloads are copied by linear index from 1: arrays with other indices are refused before anything is sent
        for (_, x) in sent
            Base.require_one_based_indexing(x)
        end
        for (name, o) in pairs(outputs)
            o isa AbstractArray || throw(ArgumentError("the output $name must be an array, not $(summary(o))"))
            Base.require_one_based_indexing(o)
        end
        full = inputs_name === nothing ? metadata : merge(metadata, (inputs = String(inputs_name),))
        w.next_id += 1
        fired = Ref(false)
        timer = timeout === nothing ? nothing : Timer(_ -> (fired[] = true; _sever(w.socket)), timeout)
        received, problem = try
            _put_head(w.head, _REQUEST, reuse_inputs ? _REUSE_INPUTS : 0x00, w.next_id, String(operation), full,
                      ((a.name, a.eltype, size(x)) for (a, x) in sent))
            GC.@preserve w unsafe_write(w.socket, pointer(w.head.data), position(w.head))
            for (a, x) in sent
                _write_payload(w, x, a.eltype)
            end
            flush(w.socket)
            _receive!(outputs, w, op, String(operation))
        catch exception
            if fired[] && !(exception isa WorkerError)
                _fail!(w)
                error("the worker did not answer $operation within $timeout s; the connection is closed")
            end
            exception isa WorkerError || _fail!(w)
            rethrow()
        finally
            timer === nothing || close(timer)
        end
        # a reply read to its end, whose arrays did not fit the outputs: the stream is in step, the client stays open
        problem === nothing || throw(problem)
        return received
    end
end

# the inputs to send, in the operation's order, checked against what the worker announced
function _sent_inputs(op::WorkerOperation, inputs::NamedTuple, reuse::Bool)
    expected = [a for a in op.inputs if !(reuse && a.reusable)]
    for name in keys(inputs)
        any(a -> a.name === name, expected) || throw(ArgumentError(
            "unexpected input $name; the operation takes $(join([a.name for a in expected], ", "))"))
    end
    return [(a, _input(inputs, a)) for a in expected]
end

function _input(inputs::NamedTuple, a::WorkerArray)
    haskey(inputs, a.name) || throw(ArgumentError("the input $(a.name) is missing"))
    x = inputs[a.name]
    x isa AbstractArray && ndims(x) == a.ndims ||
        throw(ArgumentError("the input $(a.name) must be an array of $(a.ndims) dimensions, not $(summary(x))"))
    return x
end

function _receive!(outputs::NamedTuple, w::WorkerClient, op::WorkerOperation, name::String)
    frame = _read_frame(w.socket)
    if frame.kind == _ERROR
        fatal = (frame.flags & _FATAL) != 0
        fatal && _fail!(w)
        throw(WorkerError(frame.name, string(get(frame.metadata, "message", "")), fatal))
    end
    frame.kind == _RESPONSE && frame.id == w.next_id && frame.name == name ||
        throw(ArgumentError("the worker answered request $(w.next_id) ($name) with frame kind $(frame.kind), " *
                            "request $(frame.id) ($(frame.name))"))
    problem = nothing
    got = Symbol[]
    for (array, T, dims) in frame.arrays
        n = prod(dims; init = 1)
        destination = haskey(outputs, array) ? outputs[array] : nothing
        if destination === nothing || size(destination) != Tuple(dims)
            problem === nothing && (problem = destination === nothing ?
                ArgumentError("the worker returned $array, for which no output array was given") :
                DimensionMismatch("the worker returned $array of size $(Tuple(dims)), the output array is $(size(destination))"))
            _skip_payload(w, n * sizeof(T))         # the stream stays in step
            continue
        end
        _read_payload!(w, destination, T, n)
        push!(got, array)
    end
    for a in op.outputs
        problem === nothing && !a.optional && haskey(outputs, a.name) && !(a.name in got) &&
            (problem = ArgumentError("the worker did not return the output $(a.name)"))
    end
    return NamedTuple{keys(outputs)}(map(k -> k in got, keys(outputs))), problem
end

_fail!(w::WorkerClient) = (w.open = false; _sever(w.socket); nothing)

"""
    worker_memory(worker) -> Vector of NamedTuples

Every worker rank's memory: `(host, local_rank, peak, current, total)` in bytes (on a GPU rank: peak allocated since
the last call, reserved, the device's total; on a CPU rank: the process's peak and current resident memory and the
node's).
"""
function worker_memory(w::WorkerClient)
    lock(w.lock) do
        w.open || throw(ArgumentError("the worker client is closed"))
        w.next_id += 1
        columns = Dict{Symbol,Vector{Int64}}()
        frame = try
            _put_head(w.head, _REQUEST, 0x00, w.next_id, "bridge.memory", NamedTuple(), ())
            write(w.socket, take!(w.head)); flush(w.socket)
            frame = _read_frame(w.socket)
            frame.kind == _ERROR && throw(WorkerError(frame.name, string(get(frame.metadata, "message", "")),
                                                      (frame.flags & _FATAL) != 0))
            for (array, T, dims) in frame.arrays
                columns[array] = _read_payload!(w, Vector{Int64}(undef, prod(dims)), T, prod(dims))
            end
            frame
        catch exception
            # a refusal leaves the worker serving; anything else (a fatal error, a broken connection) ends the client
            exception isa WorkerError && !exception.fatal || _fail!(w)
            rethrow()
        end
        hosts = split(frame.metadata["hosts"], ',')
        [(host = String(hosts[i]), local_rank = Int(columns[:local_rank][i]), peak = Int(columns[:peak][i]),
          current = Int(columns[:current][i]), total = Int(columns[:total][i])) for i in eachindex(hosts)]
    end
end

"""
    close(worker; timeout = 60) -> Vector{String}

Asks the worker to stop (SHUTDOWN, answered BYE), closes the connection, and waits for the worker's process (if this
client started it); `timeout` seconds bound both the answer and the wait, after which the process is terminated, and
killed 10 s later. A request still running in another task when `close` is called is given until the same deadline to
finish; then it is cancelled (the connection is closed, and that request throws), and the worker is stopped. Returns the problems met
(empty when the worker stopped as asked); never throws. Safe to call more than once.
"""
function Base.close(w::WorkerClient; timeout::Real = 60)
    problems = String[]
    deadline = time() + timeout
    if !_lock_before(w.lock, deadline)
        # another task's request holds the client: cancel it, which makes it fail at once and release the lock
        push!(problems, "a request was still running after $timeout s and was cancelled")
        w.open = false
        _sever(w.socket)                # also when that request is blocked writing to a worker that stopped reading
        lock(w.lock)
    end
    try
        if w.open
            w.open = false
            try
                # what is left of close's deadline (waiting for another task's request may have used some of it)
                _within(w.socket, max(deadline - time(), 0.0), "the worker's answer to the shutdown") do
                    _put_head(w.head, _SHUTDOWN, 0x00, 0, "", NamedTuple(), ())
                    write(w.socket, take!(w.head)); flush(w.socket)
                    frame = _read_frame(w.socket)
                    frame.kind == _BYE || push!(problems, "the worker answered the shutdown with frame kind $(frame.kind)")
                end
            catch exception
                push!(problems, "the shutdown request failed: " * sprint(showerror, exception))
            end
        end
        isopen(w.socket) && close(w.socket)
        if w.process !== nothing
            problem = _stop(w.process, max(deadline - time(), 0.0))
            problem === nothing || push!(problems, problem)
        end
        if w.log !== nothing
            close(w.log); w.log = nothing
        end
    finally
        unlock(w.lock)
    end
    return problems
end

# takes `l` if it is free before `deadline` (time()), polling; false if it is still held then
function _lock_before(l::ReentrantLock, deadline::Float64)
    while !trylock(l)
        time() >= deadline && return false
        sleep(0.05)
    end
    return true
end

# waits for the process, then terminates it, then kills it; a message when it had to be stopped
function _stop(process::Base.Process, timeout::Float64)
    deadline = time() + timeout
    while process_running(process) && time() < deadline
        sleep(0.1)
    end
    process_running(process) || return nothing
    kill(process)
    deadline = time() + 10
    while process_running(process) && time() < deadline
        sleep(0.1)
    end
    process_running(process) && kill(process, Base.SIGKILL)
    wait(process)
    return "the worker did not stop within $timeout s and was terminated"
end
