# A call that breaks a piece plan while the other ranks wait for it: the failing rank (the last) must abort the job (the
# harness reports a failure, not a timeout). ARGS[2] = "piece" (a gathered piece shorter than its length) or "order" (a
# step of the segment reduction out of order).
using DistributedBridge

context = initialize_parallel()
r, n = rank(context), nranks(context)
bad = r == n - 1
if ARGS[2] == "piece"
    plan = PieceTransferPlan(context, Float64, fill(4, n), [q:q for q in 0:n-1]; direction = :gather)
    for p in 1:n
        if isroot(context)
            p == 1 || receive_piece!(plan, p)
        elseif p == r + 1
            send_piece!(plan, p, zeros(bad ? 3 : 4))
        end
    end
else
    plan = SegmentReducePlan(context, Float64, fill(4, n), [q:q for q in 0:n-1])
    for s in reduce_segments(plan)
        r in (s-1):(s-1) && segment_accumulator!(plan, s)
        ordered_segment_reduce!(plan, bad ? s + 1 : s)
    end
end
# the other ranks may be done before the abort reaches them: they wait here, which only the abort ends
barrier(context)
println("INVALID_NOT_ABORTED rank=$r"); flush(stdout)
finalize_parallel!(context)
