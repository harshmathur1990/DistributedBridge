# Work that runs on the root alone while the other ranks wait for its verdict, outside MPI: they wait in a socket read
# (not spinning in an MPI collective, which would take a core each from the work the root starts, for example a
# worker on the same nodes), and every rank learns whether the root's work succeeded.

# Bytes of the agreement after the root's status: a peer acknowledges the status; the root lets every peer proceed to
# the final barrier once all have acknowledged, and cancels the call on every peer otherwise.
const _STATUS_ACK = 0x01
const _STATUS_PROCEED = 0x02
const _STATUS_CANCEL = 0x03
# (functions of their own, so that the MPI tests can make one of them fail)
_acknowledge_status(control) = (write(control, _STATUS_ACK); flush(control); nothing)
_let_peer_proceed(socket) = (write(socket, _STATUS_PROCEED); flush(socket); nothing)
_listen() = Sockets.listen(Sockets.ip"0.0.0.0", 0)
_send_rank(control, r) = (write(control, Int32(r)); flush(control); nothing)
_receive_rank(socket) = Int(read(socket, Int32))
_receive_status(control) = Serialization.deserialize(control)
_local_address() = string(Sockets.getipaddr())
_lookup(host) = Sockets.getaddrinfo(host)

"""How long a peer waits for the root's PROCEED or CANCEL after acknowledging its status [s; 0: no limit]. The root sends
one as soon as every acknowledgement has arrived or its wait for them (`connect_timeout`) has ended; with no connect
timeout that wait ends when every peer has acknowledged or, at its status timeout, closed its connection. Twice that
bound leaves room for a slow root."""
_decision_timeout(connect_timeout, status_timeout) = connect_timeout > 0 ? 2connect_timeout :
    status_timeout > 0 ? 2status_timeout : 0.0

"""The root's PROCEED or CANCEL byte, within `timeout` seconds (0: no limit). The read is not interrupted on expiry: the
caller aborts the job, since other ranks may wait in the final barrier already."""
function _read_decision(control, timeout)
    timeout > 0 || return read(control, UInt8)
    reply = @async read(control, UInt8)
    timedwait(() -> istaskdone(reply), timeout; pollint = 0.01) === :ok ||
        error("no PROCEED or CANCEL from the root within $timeout s of acknowledging its status")
    fetch(reply)
end

"""Runs `f()`, closing every socket of `peers` if it has not returned after `seconds` (0: no limit). Returns "" if it
returned, otherwise what went wrong."""
function _peer_step_error(f, peers, seconds)
    guard = ReentrantLock(); finished = Ref(false); expired = Ref(false)
    timer = seconds > 0 ? Timer(seconds) do _
        lock(guard) do
            finished[] && return
            expired[] = true
            foreach(_sever, peers)
        end
    end : nothing
    try
        f(); ""
    catch exception
        expired[] ? "timed out after $seconds s" : sprint(showerror, exception)
    finally
        lock(() -> finished[] = true, guard)
        timer === nothing || close(timer)
    end
end

# tells the application's events callback; a callback that throws must not end the call on one rank alone (the others
# would wait for it in a collective), so its failure is a warning
function _note(events, kind, name; data...)
    events === nothing && return nothing
    try
        events(kind, name; data...)
    catch exception
        @warn "root_execute: the events callback failed at $kind $name; the call goes on" exception =
            (exception, catch_backtrace()) maxlog = 10
    end
    return nothing
end

# The root's side of the connections: one from every other rank, each announcing its rank, into `peers`. The connect
# timeout bounds the whole of it: accepting, and reading a connection's rank (a peer that connects and stalls has its
# connection closed at the deadline). Throws on a timeout, a rank that is not one of the others, or a duplicate.
function _accept_peers!(peers, server, context::Context, connect_timeout, events)
    expected = nranks(context) - 1
    ranks = Set{Int}(); pending = Ref{Any}(nothing); guard = ReentrantLock(); timed_out = Ref(false)
    timer = connect_timeout > 0 ? Timer(connect_timeout) do _
        lock(guard) do
            timed_out[] = true
            isopen(server) && close(server)
            socket = pending[]; socket === nothing || _sever(socket)
        end
    end : nothing
    try
        for _ in 1:expected
            socket = Sockets.accept(server)
            lock(guard) do
                pending[] = socket
                timed_out[] && close(socket)          # the deadline passed as it was accepted
            end
            peer = _receive_rank(socket)
            lock(() -> (pending[] = nothing), guard)
            if !(0 <= peer < nranks(context)) || peer == root(context)
                close(socket)
                error("a control connection announced rank $peer, which is not one of the context's other ranks")
            end
            peer in ranks && (close(socket); error("duplicate control connection from rank $peer"))
            push!(ranks, peer); push!(peers, socket)
            _note(events, :event, "control_peer_connected"; peer_rank = peer, connected = length(ranks), expected)
        end
    catch exception
        socket = pending[]; socket === nothing || (isopen(socket) && close(socket))
        timed_out[] && error("timed out after $connect_timeout s accepting the control connections; " *
                             "connected=$(length(ranks))/$expected")
        rethrow()
    finally
        timer === nothing || close(timer)
        isopen(server) && close(server)
    end
    return peers
end

# The address of `host` (an IP address as it is; a name resolved within `deadline`, an absolute time: the resolver runs
# in a task of its own, left behind if it outlasts the deadline)
function _resolve(host::AbstractString, deadline::Float64)
    address = try parse(Sockets.IPAddr, host) catch; nothing end
    address === nothing || return address
    lookup = @async _lookup(host)
    isfinite(deadline) && timedwait(() -> istaskdone(lookup), max(deadline - time(), 0.001); pollint = 0.01) !== :ok &&
        error("resolving $host took longer than the deadline")
    try
        return fetch(lookup)
    catch exception
        exception isa TaskFailedException && throw(exception.task.exception)    # the resolver's own error
        rethrow()
    end
end

_close_quietly(socket) = try close(socket) catch end      # a socket whose connection has not started cannot be closed

# A peer's connection to the root's resolved `address`, retried until `deadline` (an absolute time; Inf: no limit): an
# attempt still pending when it passes (a listener whose backlog is full) has its socket closed, which ends it, and a
# connection made after it is refused.
function _connect_root(address, endpoint, connect_timeout, deadline)
    expired() = error("timed out after $connect_timeout s connecting to the root's control at " *
                      "$(endpoint[1]):$(endpoint[2])")
    attempts = 0
    while true
        attempts += 1
        time() >= deadline && expired()
        socket = Sockets.TCPSocket()
        timer = isfinite(deadline) ? Timer(_ -> _close_quietly(socket), max(deadline - time(), 0.001)) : nothing
        try
            Sockets.connect(socket, address, endpoint[2])
            time() < deadline || (_close_quietly(socket); expired())
            return socket, attempts
        catch exception
            _close_quietly(socket)
            time() >= deadline && error("timed out after $connect_timeout s connecting to the root's control at " *
                                        "$(endpoint[1]):$(endpoint[2]); attempts=$attempts")
            sleep(0.05)
        finally
            timer === nothing || close(timer)
        end
    end
end

"""
    root_execute(f, context; connect_timeout = 30, status_timeout = 0, host = nothing, label = "ROOT_EXECUTE_FAILURE",
                 events = nothing) -> f()'s result on the root, `nothing` elsewhere

Runs `f()` on the context's root alone, while every other rank waits for the root's verdict outside MPI: in a read on a
TCP connection to the root, made for the call, so that no rank spins in an MPI collective while the root works (a
worker the root drives may need those cores). When `f` throws, every rank throws, with the root's error. Collective:
every rank calls it, in the same order as its other collectives. On a serial context it only calls `f()`.

The steps: the ranks agree that the arguments are valid and that the root listens on a free port; the root announces
the port (`host`, default the root's IP address) with an object broadcast; the ranks agree that every other rank
resolved that host; every other rank connects within
`connect_timeout` seconds (0: no limit) and announces its rank, and the ranks agree that every connection is made
(otherwise every rank throws, its connections closed, none left in a collective); the root runs `f`;
it sends each peer its status, which the peer acknowledges (within `status_timeout` seconds of starting to wait; 0: no
limit); once every acknowledgement is in, the root lets each peer proceed; a final barrier. If a peer gives up waiting,
or an acknowledgement is missing, the root cancels the call on every peer instead and every rank throws, without
entering the final barrier, so that no rank is left in it. A failure that leaves it unknown whether some rank is in the
final barrier already (the root's PROCEED written but failing, a peer losing the root after acknowledging, no PROCEED
or CANCEL within twice the connect timeout) aborts the job, with `label` (see [`abort_on_rank_failure`](@ref)).

`events(kind, name; data...)`, if given, is told the steps as they happen, for diagnostics: `kind` is `:phase` (the
step the call is in), `:checkpoint` (a step reached) or `:event`; it must not communicate, and an exception it throws is
a warning, not the call's failure (one rank failing alone would leave the others in a collective). The connect timeout
bounds the connections (a peer that connects but never announces its rank included) and, after the root's work, its
status writes and the acknowledgements together. Each call makes its own
listening socket, one connection per peer, a broadcast, three reductions and a barrier.
"""
function root_execute(f, context::Context; connect_timeout::Real = 30, status_timeout::Real = 0,
                      host::Union{Nothing,AbstractString} = nothing, label::AbstractString = "ROOT_EXECUTE_FAILURE",
                      events = nothing)
    isparallel(context) || return f()
    assert_mpi_thread(context)
    root_rank = isroot(context)
    # What can fail on one rank before the first collective (a timeout refused, no listening socket or no address on the
    # root) is agreed on first, so that every rank throws and none waits in the endpoint's broadcast.
    problem = connect_timeout >= 0 && status_timeout >= 0 ? nothing :
        ArgumentError("the timeouts must be zero (no limit) or positive")
    server = nothing; endpoint = nothing
    if problem === nothing && root_rank
        try
            server = _listen()
            endpoint = (host === nothing ? _local_address() : String(host), Int(Sockets.getsockname(server)[2]))
        catch exception
            problem = ErrorException("the root cannot listen for the control connections: $(sprint(showerror, exception))")
        end
    end
    try
        _agree_or_throw(problem, context; what = "root_execute")
    catch
        server === nothing || close(server)
        rethrow()
    end
    _note(events, :phase, "control_setup")
    _note(events, :checkpoint, "control_setup_start"; connect_timeout_s = connect_timeout, status_timeout_s = status_timeout)
    # the control path exists before the root's work starts, so that no MPI collective stays open while it runs
    endpoint = broadcast_object(endpoint, context)
    # Each peer resolves the root's host (within the connect timeout), and the ranks agree that every peer could: a
    # resolution that fails on one peer fails the call on every rank before the root waits in accept, whatever the
    # timeout. This reduction also keeps the root in MPI until every peer has consumed the endpoint, which some MPI
    # transports need before the root blocks in accept (a peer could otherwise remain inside the broadcast).
    deadline = connect_timeout > 0 ? time() + connect_timeout : Inf
    address = nothing; resolution = nothing
    if !root_rank
        try
            address = _resolve(endpoint[1], deadline)
        catch exception
            resolution = ErrorException(time() >= deadline ?
                "timed out after $connect_timeout s connecting to the root's control at $(endpoint[1]):$(endpoint[2])" :
                "cannot resolve the root's control host $(endpoint[1]): $(sprint(showerror, exception))")
        end
    end
    try
        _agree_or_throw(resolution, context; what = "root_execute's control endpoint")
    catch
        server === nothing || close(server)
        rethrow()
    end
    _note(events, :checkpoint, "control_endpoint_ready"; host = endpoint[1], port = endpoint[2])
    peers = Sockets.TCPSocket[]
    control = nothing
    setup = nothing
    try
        if root_rank
            _accept_peers!(peers, server, context, connect_timeout, events)
        else
            control, attempts = _connect_root(address, endpoint, connect_timeout, deadline)
            _send_rank(control, rank(context))
            _note(events, :checkpoint, "control_connected_to_root"; attempts = attempts)
        end
    catch exception
        setup = ErrorException(sprint(showerror, exception))
        root_rank || control === nothing || (isopen(control) && close(control))     # the root's read then ends
    end
    # In place of a barrier: every rank agrees that every connection is made (a rank that failed reaches this too), or
    # every rank throws with its connections closed. A rank that cannot connect at all is seen by the root at its
    # connect timeout; with no timeout (0) the root waits for it.
    _note(events, :phase, "prelaunch_barrier")
    try
        _agree_or_throw(setup, context; what = "root_execute's control connections")
    catch
        foreach(socket -> isopen(socket) && close(socket), peers)
        control === nothing || (isopen(control) && close(control))
        rethrow()
    end
    _note(events, :checkpoint, "prelaunch_barrier_complete")
    result = nothing; success = true; message = ""
    if root_rank
        _note(events, :phase, "root")
        started = time()
        _note(events, :checkpoint, "root_start")
        try
            result = f()
        catch exception
            success = false; message = sprint(showerror, exception, catch_backtrace())
        end
        _note(events, :checkpoint, "root_returned"; seconds = time() - started, success = success)
        # The connect timeout bounds the status writes and the acknowledgements together. Each write runs on its own: at
        # the deadline, only the connections whose writes have not finished (a peer that stopped reading) are closed;
        # the others stay open, so that the healthy peers, some of which may have acknowledged already, get the
        # cancellation below rather than a reset connection.
        notified = time()
        notification_errors = String[]
        status = (success = success, message = message)
        writes = [@async(try
                             Serialization.serialize(socket, status); flush(socket); ""
                         catch exception
                             sprint(showerror, exception)
                         end) for socket in peers]
        connect_timeout > 0 ? timedwait(() -> all(istaskdone, writes), connect_timeout; pollint = 0.01) :
                              foreach(wait, writes)
        for (index, (socket, write_task)) in enumerate(zip(peers, writes))
            if istaskdone(write_task)
                failure = fetch(write_task)
                isempty(failure) || push!(notification_errors, failure)
            else
                _sever(socket)                              # the stalled write fails, and its task ends
                push!(notification_errors, "the status write to peer $index did not finish within $connect_timeout s")
            end
        end
        foreach(wait, writes)
        # Every rank enters the final barrier, or none does. A write to a peer that has given up waiting can still
        # succeed, so the root waits for every peer's acknowledgement (a peer that gave up has closed its socket)
        # before it lets them proceed. Otherwise it cancels the call on every peer, over connections still open (a
        # late acknowledgement does not close them), and waits until each peer has closed its end (closing first, with
        # an acknowledgement unread, could reset the connection before the cancellation is read); all ranks raise. A
        # peer left without either reply once it has tried to acknowledge (connection lost, or no reply within
        # _decision_timeout) cannot know whether the others proceeded, and aborts the job; so does the root when
        # telling a peer to proceed fails.
        acknowledgement_error = ""
        acknowledgements = Task[]
        if isempty(notification_errors)
            acknowledgements = [@async(read(socket, UInt8)) for socket in peers]
            arrived = connect_timeout > 0 ? timedwait(() -> all(istaskdone, acknowledgements),
                max(connect_timeout - (time() - notified), 0.01); pollint = 0.01) === :ok :
                (foreach(task -> (try wait(task) catch end), acknowledgements); true)
            if !arrived
                acknowledgement_error = "not every acknowledgement arrived within $connect_timeout s"
            else
                for task in acknowledgements
                    reply = try fetch(task) catch exception; sprint(showerror, exception) end
                    reply === _STATUS_ACK && continue
                    acknowledgement_error = reply isa String ? reply : "unexpected control acknowledgement $reply"
                    break
                end
            end
        end
        if isempty(notification_errors) && isempty(acknowledgement_error)
            _note(events, :checkpoint, "status_acknowledged"; peers = length(peers))
            for (index, socket) in enumerate(peers)
                try
                    _let_peer_proceed(socket)
                catch exception
                    # the byte may have reached this peer, and the earlier ones wait in the barrier: none can recover
                    abort_on_rank_failure(ErrorException("root_execute: telling peer $index of $(length(peers)) to " *
                        "proceed to the final barrier failed: $(sprint(showerror, exception))"), catch_backtrace(),
                        context; label = label)
                    rethrow()
                end
            end
            foreach(close, peers)
        else
            for socket in peers
                try
                    write(socket, _STATUS_CANCEL); flush(socket)
                catch
                end
            end
            _peer_step_error(peers, connect_timeout) do     # a peer that does not close in time is closed
                foreach(task -> (try wait(task) catch end), acknowledgements)   # reads still pending on a socket
                foreach(socket -> while !eof(socket) read(socket, UInt8) end, peers)
            end
            foreach(socket -> isopen(socket) && close(socket), peers)
        end
        isempty(notification_errors) || error("failed to notify $(length(notification_errors)) control peers after " *
                                              "the root's work returned: $(join(notification_errors, "; "))")
        isempty(acknowledgement_error) || error("control peers did not acknowledge the root's status (a rank stopped " *
                                                "waiting for it): $acknowledgement_error")
    else
        _note(events, :phase, "status_wait")
        wait_start = time(); timed_out = Ref(false); received = Ref(false); guard = ReentrantLock()
        _note(events, :checkpoint, "status_wait_start"; timeout_s = status_timeout)
        # the status timeout applies until the status is here; then the root decides whether the ranks proceed, within
        # the decision timeout of the acknowledgement
        timeout_timer = status_timeout > 0 ? Timer(status_timeout) do _
            lock(guard) do
                received[] && return
                timed_out[] = true
                isopen(control) && close(control)
            end
        end : nothing
        acknowledged = false; cancelled = false
        status = try
            value = _receive_status(control)
            lock(() -> timed_out[] || (received[] = true), guard)
            received[] || error("the status arrived as the timeout closed the connection")
            acknowledged = true       # from here the root may have the acknowledgement, even if writing it fails
            _acknowledge_status(control)
            reply = _read_decision(control, _decision_timeout(connect_timeout, status_timeout))
            cancelled = reply == _STATUS_CANCEL
            cancelled && error("cancelled")
            reply == _STATUS_PROCEED || error("unexpected control reply $reply")
            value
        catch exception
            if timed_out[]
                _note(events, :checkpoint, "status_timeout"; seconds = time() - wait_start, timeout_s = status_timeout)
                error("timed out after $status_timeout s waiting for the root's status")
            end
            cancelled && error("the root cancelled the call after its work returned, because another rank did not " *
                               "acknowledge its status")
            if acknowledged     # the other ranks may wait in the final barrier already
                abort_on_rank_failure(ErrorException("root_execute: lost the root after acknowledging its status, " *
                    "before it said whether to proceed: $(sprint(showerror, exception))"), catch_backtrace(), context;
                    label = label)
                rethrow()
            end
            error("lost the root's control connection: $(sprint(showerror, exception))")
        finally
            timeout_timer === nothing || close(timeout_timer)
            isopen(control) && close(control)
        end
        success = status.success; message = status.message
        _note(events, :checkpoint, "status_received"; seconds = time() - wait_start, success = success)
    end
    _note(events, :phase, "postlaunch_barrier")
    barrier(context)
    _note(events, :checkpoint, "postlaunch_barrier_complete")
    success || error("the root's work failed:\n$message")
    _note(events, :phase, "complete")
    return result
end
