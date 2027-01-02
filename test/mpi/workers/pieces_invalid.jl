# A call that breaks a piece plan while the other ranks wait for it: the failing rank must abort the job (the harness
# reports a failure, not a timeout). ARGS[2]: on the last rank, "piece" (a gathered piece shorter than its length),
# "order" (a step of the segment reduction out of order), "reorder", "repeat" or "skip" (the pieces of a scatter, three of
# one length, received 2, 1, 3, or 1 then 1 again, or 1 then 3: equal lengths and one tag would let them land in each
# other's place); on the root, "missing" (send_pieces! without a buffer for every piece).
using DistributedBridge

context = initialize_parallel()
r, n = rank(context), nranks(context)
bad = r == n - 1
op = ARGS[2]
if op == "piece"
    plan = PieceTransferPlan(context, Float64, fill(4, n), [q:q for q in 0:n-1]; direction = :gather)
    for p in 1:n
        if isroot(context)
            p == 1 || receive_piece!(plan, p)
        elseif p == r + 1
            send_piece!(plan, p, zeros(bad ? 3 : 4))
        end
    end
elseif op == "order"
    plan = SegmentReducePlan(context, Float64, fill(4, n), [q:q for q in 0:n-1])
    for s in reduce_segments(plan)
        r in (s-1):(s-1) && segment_accumulator!(plan, s)
        ordered_segment_reduce!(plan, bad ? s + 1 : s)
    end
else
    plan = PieceTransferPlan(context, Float64, fill(4, 3), fill((n-1):(n-1), 3))
    if isroot(context)
        op == "missing" ? send_pieces!(plan, [zeros(4)]) : foreach(p -> send_piece!(plan, p, fill(Float64(p), 4)), 1:3)
    elseif bad
        order = Dict("reorder" => [2, 1, 3], "repeat" => [1, 1, 2], "skip" => [1, 3, 2], "missing" => [1, 2, 3])[op]
        for p in order
            receive_piece!(plan, p) == fill(Float64(p), 4) || error("piece $p received in another's place")
        end
    end
end
# the other ranks may be done before the abort reaches them: they wait here, which only the abort ends
barrier(context)
println("INVALID_NOT_ABORTED rank=$r"); flush(stdout)
finalize_parallel!(context)
