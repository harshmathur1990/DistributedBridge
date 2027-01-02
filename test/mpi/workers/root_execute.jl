# root_execute on every rank of COMM_WORLD, with the root at rank 0 and at the last rank: the root's result (nothing
# elsewhere), the root's work failing on every rank, the events reported; and, on more than one rank, the agreement
# after the root's status: the peers' status timeout (every rank throws, none is left in a collective, the next call
# works), a timeout on rank 1 only (the root's write to it may succeed: it must not let the others into the final
# barrier, and every rank throws), and an acknowledgement that arrives after the root's deadline (the root cancels the
# call on every peer). ARGS[1]: the rank count.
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
