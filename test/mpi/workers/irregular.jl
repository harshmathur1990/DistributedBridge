# IrregularExchangePlan, PieceTransferPlan and SegmentReducePlan on every rank of COMM_WORLD, with the root at rank 0
# and at the last rank. Exchanges: random sparse counts (zeros, the rank itself, ranks that only send or only receive),
# Float64 and Int32, every received value against what its sender wrote, the adjoint against the transpose and the
# dot-product identity <exchange(x), y> = <x, adjoint(y)>. Pieces: work units split into lanes and the lanes dealt to
# the ranks in order (a unit shared by several ranks, ranks without lanes), the units scattered to their owners (all at
# once and one at a time, into the plan's buffer, a shared one and a destination) and the lanes gathered to the root;
# the units' lanes summed along their owners, bitwise against the serial sum in rank and lane order. No allocation in an
# execution after a warm-up; creations refused on every rank together (counts that do not match between two ranks, an
# argument refused on one rank, owner ranges that move back, another kind of plan on rank 0); a plan created after them
# works.
using DistributedBridge
using Random

world = initialize_parallel()
n = nranks(world)
n == parse(Int, ARGS[1]) || error("started on $n ranks, not $(ARGS[1])")
cases = 0
allocations(f) = (f(); @allocated f())     # after a warm-up; a barrier, so the call inside is specialized

function exercise(context)
    r = rank(context); top = root(context)
    check(condition, what) = condition || error("rank $r (root $top): $what")

    # --- IrregularExchangePlan ---
    for (T, seed) in ((Float64, 1), (Int32, 2), (Float64, 3))
        rng = MersenneTwister(seed)                          # the same counts on every rank
        counts = [rand(rng) < 0.35 ? 0 : rand(rng, 1:7) for _ in 1:n, _ in 1:n]   # counts[s, d]: s - 1 sends to d - 1
        seed == 3 && (counts[:, 1] .= 0)                     # nobody sends rank 0 anything
        plan = IrregularExchangePlan(context, T, counts[r+1, :], counts[:, r+1])
        value(s, d, k) = T(1000s + 100d + k)
        for q in 0:n-1
            b = send_buffer(plan, q); check(length(b) == counts[r+1, q+1], "send buffer length")
            b .= value.(r, q, 1:length(b))
        end
        exchange!(plan)
        for q in 0:n-1
            check(receive_buffer(plan, q) == value.(q, r, 1:counts[q+1, r+1]), "received from $q ($T, seed $seed)")
        end
        # the adjoint: what each rank writes in its receive buffer from q lands in q's send buffer to it
        for q in 0:n-1
            receive_buffer(plan, q) .= T(-1) .* value.(r, q, 1:counts[q+1, r+1])
        end
        exchange_adjoint!(plan)
        for q in 0:n-1
            check(send_buffer(plan, q) == T(-1) .* value.(q, r, 1:counts[r+1, q+1]), "adjoint from $q ($T)")
        end
        # the dot-product identity on random values
        if T === Float64
            x = [rand(counts[r+1, q+1]) for q in 0:n-1]; y = [rand(counts[q+1, r+1]) for q in 0:n-1]
            foreach(q -> send_buffer(plan, q) .= x[q+1], 0:n-1); exchange!(plan)
            left = sum(sum(receive_buffer(plan, q) .* y[q+1]) for q in 0:n-1 if q != r; init = 0.0) +
                   sum(receive_buffer(plan, r) .* y[r+1])
            foreach(q -> q == r || (receive_buffer(plan, q) .= y[q+1]), 0:n-1)
            receive_buffer(plan, r) .= y[r+1]               # the rank's own: the send buffer's memory
            exchange_adjoint!(plan)
            right = sum(sum(send_buffer(plan, q) .* x[q+1]) for q in 0:n-1)
            l, rr = global_sum(left, context), global_sum(right, context)
            check(isapprox(l, rr; rtol = 1e-13), "dot-product identity $l vs $rr")
        end
        check(allocations(() -> exchange!(plan)) == 0 && allocations(() -> exchange_adjoint!(plan)) == 0, "exchange allocates")
        global cases += 1
    end

    # --- pieces: units of 1-3 lanes, the lanes dealt to the ranks in order ---
    for (units, seed) in ((11, 4), (2, 5), (17, 6))
        rng = MersenneTwister(seed)
        lanes_of = rand(rng, 1:3, units); lanes = sum(lanes_of)
        lane_unit = reduce(vcat, [fill(u, lanes_of[u]) for u in 1:units])
        cut = [round(Int, lanes * k / n) for k in 0:n]       # rank q holds lanes cut[q+1]+1 : cut[q+2]
        lane_rank = [searchsortedlast(cut, l - 1) - 1 for l in 1:lanes]
        unit_owners = [minimum(lane_rank[lane_unit .== u]):maximum(lane_rank[lane_unit .== u]) for u in 1:units]
        unit_length = rand(rng, 0:9, units); lane_length = unit_length[lane_unit]
        unit_value(u) = Float64.(10_000u .+ (1:unit_length[u]))

        # the units, to every owner: all at once into the plan's buffer, one at a time into a destination
        shared = Float64[]                                   # lent to both scatter plans, grown to the larger need
        big = maximum(unit_length; init = 0); resize!(shared, big)
        all_at_once = PieceTransferPlan(context, Float64, unit_length, unit_owners; buffer = shared)
        one_by_one = PieceTransferPlan(context, Float64, unit_length, unit_owners; buffer = shared)
        check(local_pieces(all_at_once) == [u for u in 1:units if r in unit_owners[u]], "local pieces")
        sources = [unit_value(u) for u in 1:units]
        function scatter_all(plan, got)
            r == top && send_pieces!(plan, sources)
            for u in local_pieces(plan)
                r == top && continue
                copyto!(got[u], receive_piece!(plan, u))
            end
        end
        function scatter_each(plan, got)
            for u in 1:units
                if r == top
                    unit_owners[u] == top:top || send_piece!(plan, u, sources[u])   # the root's own units do not move
                elseif r in unit_owners[u]
                    receive_piece!(got[u], plan, u)
                end
            end
        end
        for (plan, run) in ((all_at_once, scatter_all), (one_by_one, scatter_each))
            got = [zeros(unit_length[u]) for u in 1:units]
            run(plan, got)
            for u in local_pieces(plan)
                r == top || check(got[u] == unit_value(u), "unit $u scattered")
            end
            check(allocations(() -> run(plan, got)) == 0, "scatter allocates")
        end

        # the lanes, gathered to the root from their one owner each
        gather = PieceTransferPlan(context, Float64, lane_length, [q:q for q in lane_rank]; direction = :gather)
        lane_value(l) = Float64.(-100l .- (1:lane_length[l]))
        mine = [lane_value(l) for l in 1:lanes]
        out = [zeros(lane_length[l]) for l in 1:lanes]
        function gather_lanes()
            for l in 1:lanes
                if r == top
                    lane_rank[l] == top ? copyto!(out[l], mine[l]) : copyto!(out[l], receive_piece!(gather, l))
                elseif lane_rank[l] == r
                    send_piece!(gather, l, mine[l])
                end
            end
        end
        gather_lanes()
        r == top && check(all(out[l] == lane_value(l) for l in 1:lanes), "lanes gathered")
        check(allocations(gather_lanes) == 0, "gather allocates")

        # the units' lanes summed along their owners: bitwise the serial sum in rank and lane order
        segments = SegmentReducePlan(context, Float64, unit_length, unit_owners; buffer = shared)
        contribution = [randn(MersenneTwister(100seed + l), lane_length[l]) .* 10.0^rand(MersenneTwister(l), -8:8)
                        for l in 1:lanes]
        totals = [zeros(unit_length[u]) for u in 1:units]
        function reduce_units()
            for u in reduce_segments(segments)
                if r in unit_owners[u]
                    acc = segment_accumulator!(segments, u)
                    for l in 1:lanes
                        lane_unit[l] == u && lane_rank[l] == r && (acc .+= contribution[l])
                    end
                end
                total = ordered_segment_reduce!(segments, u)
                r == top ? copyto!(totals[u], total) : check(isempty(total), "a total off the root")
            end
        end
        reduce_units()
        if r == top
            for u in 1:units
                expected = zeros(unit_length[u])
                for l in 1:lanes                              # lanes in order: by rank, then lane
                    lane_unit[l] == u && (expected .+= contribution[l])
                end
                check(totals[u] == expected, "unit $u summed (bitwise)")
            end
        end
        check(reduce_segments(segments) == (r == top ? collect(1:units) : [u for u in 1:units if r in unit_owners[u]]),
              "the segments this rank walks")
        check(allocations(reduce_units) == 0, "segment reduce allocates")
        check(local_pieces(segments) == [u for u in 1:units if r in unit_owners[u]] &&
              allocations(() -> local_pieces(segments)) == 0, "the segments this rank owns")
        global cases += 1
    end

    # --- refusals on every rank together ---
    refused(make, kind) = try
        make(); false
    catch exception
        exception isa kind || rethrow(); true
    end
    last_ = r == n - 1
    self = [q == r ? 2 : 0 for q in 0:n-1]
    if n > 1
        sends = [q == (r + 1) % n ? 3 : 0 for q in 0:n-1]; receives = [q == (r + n - 1) % n ? (last_ ? 4 : 3) : 0 for q in 0:n-1]
        check(refused(() -> IrregularExchangePlan(context, Float64, sends, receives), DimensionMismatch),
              "counts that do not match")
    end
    for (label, make, kind) in (
            ("a count vector of the wrong length", () -> IrregularExchangePlan(context, Float64, last_ ? [self; 0] : self, self), DimensionMismatch),
            ("a negative count", () -> IrregularExchangePlan(context, Float64, self, last_ ? -self : self), ArgumentError),
            ("another count to itself", () -> IrregularExchangePlan(context, Float64, self, last_ ? 2self : self), DimensionMismatch),
            ("an owner past the last rank", () -> PieceTransferPlan(context, Float64, [1, 2], [0:0, last_ ? (0:n) : (0:0)]), ArgumentError),
            ("two owners of a gathered piece", () -> PieceTransferPlan(context, Float64, [1], [last_ ? (0:n-1) : (0:0)]; direction = :gather), ArgumentError),
            ("an unknown direction", () -> PieceTransferPlan(context, Float64, [1], [0:0]; direction = last_ ? :both : :scatter), ArgumentError),
            ("owners that move back", () -> SegmentReducePlan(context, Float64, [1, 1], last_ ? [0:n-1, 0:0] : [0:0, 0:0]), ArgumentError),
            ("a type without zero", () -> SegmentReducePlan(context, last_ ? Tuple{Int,Int} : Float64, [1], [0:0]), ArgumentError),
            ("a missing direction", () -> PieceTransferPlan(context, Float64, [1], [0:0]; direction = last_ ? missing : :scatter), ArgumentError))
        # on one rank, a range of every rank is one owner, and cannot move back
        n == 1 && label in ("two owners of a gathered piece", "owners that move back") && continue
        check(refused(make, kind), "$label on the last rank")
    end
    if n > 1    # other lengths on rank 0: the digests differ
        check(refused(() -> PieceTransferPlan(context, Float64, r == 0 ? [1, 3] : [1, 2], [0:0, 0:n-1]), ArgumentError),
              "other lengths on rank 0")
        # another kind of plan on rank 0: every creation compares the plan's digest before any collective of its own (the
        # exchange plan's all-to-all of the counts), so the ranks fail together instead of waiting in different collectives
        layout = CartesianLayout(context, (2n, 3))
        others = (("a piece plan", () -> PieceTransferPlan(context, Float64, [1, 2], [0:0, 0:n-1])),
                  ("a segment plan", () -> SegmentReducePlan(context, Float64, [1, 2], [0:0, 0:n-1])),
                  ("a transfer plan", () -> TransferPlan(context, layout, Float64, (2, 2n, 3))),
                  ("a halo plan", () -> HaloExchangePlan(context, layout, Float64, (2, 2n, 3))))
        for (label, make) in others
            check(refused(r == 0 ? () -> IrregularExchangePlan(context, Float64, self, self) : make, ArgumentError),
                  "an exchange plan on rank 0 against $label elsewhere")
            check(refused(r == 0 ? make : () -> IrregularExchangePlan(context, Float64, self, self), ArgumentError),
                  "$label on rank 0 against exchange plans elsewhere")
        end
    end
    # the refused creations took no tag: a plan created now works
    plan = IrregularExchangePlan(context, Int, self, self)
    send_buffer(plan, r) .= [r, -r]; exchange!(plan)
    check(receive_buffer(plan, r) == [r, -r], "a plan created after the refused ones")
end

exercise(world)
other = initialize_parallel(root = n - 1)       # the root at the last rank
exercise(other)
finalize_parallel!(other)
finalize_parallel!(world)
rank(world) == 0 && (println("IRREGULAR_OK ranks=$n cases=$cases"); flush(stdout))
