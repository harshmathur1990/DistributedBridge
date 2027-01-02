# Failures after every peer acknowledged the root's status, which leave it unknown whether some rank waits in the final
# barrier already: the job must be aborted (the harness sees a failure with the label, not a timeout). ARGS[2]:
#   proceed-first: the root writes PROCEED to its first peer, and the write then raises
#   ack-then-close: rank 1 acknowledges and closes its connection before the root's reply
#   ack-then-raise: rank 1's acknowledgement is written, and writing it then raises
#   decision-stall: the root has every acknowledgement and stalls before its PROCEED (the peers' decision wait expires)
using DistributedBridge

mode = ARGS[2]
context = initialize_parallel()
if mode == "proceed-first" && isroot(context)
    @eval DistributedBridge _let_peer_proceed(socket) = (write(socket, _STATUS_PROCEED); flush(socket);
                                                         error("injected failure after writing PROCEED"))
elseif mode == "ack-then-close" && rank(context) == 1
    @eval DistributedBridge _acknowledge_status(control) = (write(control, _STATUS_ACK); flush(control); close(control))
elseif mode == "ack-then-raise" && rank(context) == 1
    @eval DistributedBridge _acknowledge_status(control) = (write(control, _STATUS_ACK); flush(control);
                                                            error("injected failure after writing the acknowledgement"))
elseif mode == "decision-stall" && isroot(context)
    # longer than the peers' decision wait (2 x 5 s) and than the harness's timeout
    @eval DistributedBridge _let_peer_proceed(socket) = (sleep(600); write(socket, _STATUS_PROCEED); flush(socket))
end
root_execute(() -> :sent, context; connect_timeout = 5)
barrier(context)
println("ROOT_EXECUTE_NOT_ABORTED rank=$(rank(context))"); flush(stdout)
finalize_parallel!(context)
