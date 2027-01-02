# root_execute on every rank of COMM_WORLD, with the root at rank 0 and at the last rank: the root's result (nothing
# elsewhere), the root's work failing on every rank, the events reported; and, on more than one rank, the agreement
# after the root's status: the peers' status timeout (every rank throws, none is left in a collective, the next call
# works), a timeout on rank 1 only (the root's write to it may succeed: it must not let the others into the final
# barrier, and every rank throws), and an acknowledgement that arrives after the root's deadline (the root cancels the
# call on every peer); failures while the connections are made (a peer withholding its rank, failing as it connects or
# announcing another rank, the root unable to listen, a timeout refused on one rank), each failing the call on every
# rank; and an events callback that throws on one rank, which only warns. ARGS[1]: the rank count.
using DistributedBridge

function exercise(context)
    r, n, root = rank(context), nranks(context), DistributedBridge.root(context)
    check(condition, what) = condition || error("rank $r (root $root): $what")
    throws_everywhere(f) = global_sum(try f(); 0 catch; 1 end, context) == n

    # the result on the root, nothing elsewhere; the events in order, on every rank
    seen = Tuple{Symbol,String}[]
    events(kind, name; data...) = push!(seen, (kind, name))
    value = root_execute(() -> (isroot(context) || error("not the root"); 42), context; connect_timeout = 30, events)
    check(value == (isroot(context) ? 42 : nothing), "the result")
    check(first(seen) == (:phase, "control_setup") && last(seen) == (:phase, "complete"), "the events")
    check((:checkpoint, isroot(context) ? "root_returned" : "status_received") in seen, "the event of this rank's role")

    # the root's work fails: every rank throws, with the root's message
    message = try root_execute(() -> error("the root's work failed on purpose"), context); "" catch e; sprint(showerror, e) end
    check(occursin("failed on purpose", message), "the root's failure, everywhere: $message")
    check(root_execute(() -> 7, context) == (isroot(context) ? 7 : nothing), "a call after a failure")

    if n > 1
        # the peers' status timeout: every peer throws "timed out", the root throws as its peers are gone; the next works
        message = try root_execute(() -> (sleep(1.0); :late), context; connect_timeout = 5, status_timeout = 0.3); ""
        catch e; sprint(showerror, e) end
        check(!isempty(message), "a status timeout that did not throw")
        check(isroot(context) || occursin("timed out after 0.3 s waiting", message), "the peers' timeout: $message")
        check(root_execute(() -> 8, context) == (isroot(context) ? 8 : nothing), "a call after a status timeout")

        # only one peer gives up: the root must not let the others into the final barrier; every rank throws
        quitter = root == 0 ? 1 : 0
        message = try root_execute(() -> (sleep(1.0); :late), context; connect_timeout = 5,
                                   status_timeout = r == quitter ? 0.3 : 0); ""
        catch e; sprint(showerror, e) end
        expected = isroot(context) ? r"failed to notify 1 control peers|did not acknowledge" :
                   r == quitter ? r"timed out after 0.3 s waiting" : r"the root cancelled the call"
        check(occursin(expected, message), "a timeout on one peer: $message")
        check(root_execute(() -> 9, context) == (isroot(context) ? 9 : nothing), "a call after a one-peer timeout")

        # that peer acknowledges only after the root's deadline (5 s), its connection open: cancelled everywhere
        r == quitter && @eval DistributedBridge _acknowledge_status(control) = (sleep(7.0); write(control, _STATUS_ACK);
                                                                                flush(control); nothing)
        # (through invokelatest: the redefinition is newer than this function's world)
        message = try Base.invokelatest(root_execute, () -> :sent, context; connect_timeout = 5); ""
        catch e; sprint(showerror, e) end
        r == quitter && @eval DistributedBridge _acknowledge_status(control) = (write(control, _STATUS_ACK);
                                                                                flush(control); nothing)
        expected = isroot(context) ? r"did not acknowledge the root's status.*not every acknowledgement arrived" :
                   r"the root cancelled the call"
        check(occursin(expected, message), "a late acknowledgement: $(repr(message))")
        check(root_execute(() -> 10, context) == (isroot(context) ? 10 : nothing), "a call after a late acknowledgement")

        # failures while the connections are made: every rank throws together (none left in a collective), each with
        # its connections closed, and the next call works. `on` redefines one of the library's steps on one rank.
        function failing(setup, on; kwargs...)
            r == on && setup()
            message = try Base.invokelatest(root_execute, () -> :done, context; merge((connect_timeout = 2,), kwargs)...); ""
            catch e; sprint(showerror, e) end
            r == on && @eval DistributedBridge begin          # the library's definitions again
                _listen() = Sockets.listen(Sockets.ip"0.0.0.0", 0)
                _send_rank(control, r) = (write(control, Int32(r)); flush(control); nothing)
                _local_address() = string(Sockets.getipaddr())
                _receive_status(control) = Serialization.deserialize(control)
                _lookup(host) = Sockets.getaddrinfo(host)
            end
            check(!isempty(message), "a setup failure that did not throw")
            check(Base.invokelatest(root_execute, () -> 11, context) == (isroot(context) ? 11 : nothing),
                  "a call after a setup failure")
            return message
        end
        # a peer that connects and never announces its rank (until long after the deadline): the root's deadline covers
        # the read too
        message = failing(() -> @eval(DistributedBridge, _send_rank(control, r) = (sleep(5); write(control, Int32(r));
                                                                               flush(control); nothing)), quitter)
        isroot(context) && check(occursin("timed out after 2 s accepting", message), "a withheld rank: $message")
        # a peer failing as it connects
        message = failing(() -> @eval(DistributedBridge, _send_rank(control, r) = error("injected connection failure")),
                          quitter)
        r == quitter && check(occursin("injected connection failure", message), "a peer's setup failure: $message")
        # a peer announcing a rank that is not one of the others
        message = failing(() -> @eval(DistributedBridge, _send_rank(control, r) = (write(control, Int32(99));
                                                                               flush(control); nothing)), quitter)
        isroot(context) && check(occursin("announced rank 99", message), "an invalid rank: $message")
        # the root cannot listen
        message = failing(() -> @eval(DistributedBridge, _listen() = error("no port here")), root)
        isroot(context) && check(occursin("no port here", message), "a listener failure: $message")
        # a timeout refused on one rank only
        message = failing(() -> nothing, quitter; status_timeout = r == quitter ? -1 : 0)
        r == quitter && check(occursin("zero (no limit) or positive", message), "an invalid timeout: $message")
        # the root has no address to announce (getlocalip refused): agreed on before the broadcast
        message = failing(() -> @eval(DistributedBridge,
                                      _local_address() = throw(Base.IOError("getlocalip: operation not permitted", -1))), root)
        isroot(context) && check(occursin("operation not permitted", message), "no address on the root: $message")
        # the root announced by name, and one peer's resolver takes longer than the connect timeout: the resolution is
        # bounded too, and the call fails on every rank well before the resolver returns
        started = time()
        message = failing(() -> @eval(DistributedBridge, _lookup(host) = (sleep(5); Sockets.getaddrinfo(host))), quitter;
                          host = gethostname(), connect_timeout = 1)
        check(time() - started < 4.5, "a resolution that outlived its deadline ($(time() - started) s)")
        r == quitter && check(occursin("timed out after 1 s connecting", message), "a slow resolver: $message")
        # a peer that cannot resolve the root's host at all, with no connect timeout: agreed on before the root waits in
        # accept (which would otherwise never end)
        message = failing(() -> @eval(DistributedBridge, _lookup(host) = error("no such host")), quitter;
                          host = gethostname(), connect_timeout = 0)
        r == quitter && check(occursin("cannot resolve the root's control host", message), "no resolution: $message")
        # the peers' connection attempts go to an address that never answers: each attempt ends at the deadline
        started = time()
        message = failing(() -> @eval(DistributedBridge, _local_address() = "10.255.255.1"), root)
        check(time() - started < 30, "connection attempts that outlived their deadline ($(time() - started) s)")
        if n > 2
            # one peer stops reading the root's status (a large one: the root's work failed with a long message): at the
            # deadline only its connection is closed; the healthy peers, which may have acknowledged already, get the
            # cancellation (not a reset connection, which would abort the job), and every rank throws
            stalled = n - 1 == root ? n - 2 : n - 1
            r == stalled && @eval DistributedBridge _receive_status(control) = (sleep(8); Serialization.deserialize(control))
            huge = repeat("x", 64 * 2^20)
            message = try Base.invokelatest(root_execute, () -> error(huge), context; connect_timeout = 2); ""
            catch e; sprint(showerror, e) end
            r == stalled && @eval DistributedBridge _receive_status(control) = Serialization.deserialize(control)
            expected = isroot(context) ? r"status write to peer \d+ did not finish within 2" :
                       r == stalled ? r"lost the root's control connection" : r"the root cancelled the call"
            check(occursin(expected, message), "a peer that stopped reading: $(first(message, 300))")
            check(Base.invokelatest(root_execute, () -> 13, context) == (isroot(context) ? 13 : nothing),
                  "a call after a stalled status write")
        end

        # an events callback that throws on one rank, at every step (after PROCEED too): a warning, the call succeeds
        broken(kind, name; data...) = r == quitter && error("the diagnostics broke at $name")
        check(root_execute(() -> 12, context; events = broken) == (isroot(context) ? 12 : nothing),
              "a call whose events callback throws")
    end
    check(throws_everywhere(() -> root_execute(() -> 1, context; connect_timeout = -1)), "a negative timeout")
    r == 0 && (println("ROOT_EXECUTE_OK ranks=$n root=$root"); flush(stdout))
end

world = initialize_parallel()                      # the root at rank 0; this context initialized MPI
last_root = initialize_parallel(root = nranks(world) - 1)
exercise(world)
exercise(last_root)
finalize_parallel!(last_root)
finalize_parallel!(world)
# a serial context calls the function
@assert root_execute(() -> :alone, serial_context()) === :alone
