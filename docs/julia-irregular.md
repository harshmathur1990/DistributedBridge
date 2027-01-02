# Julia: irregular exchanges and pieces

Three plans for data that does not follow a Cartesian layout, built once and executed many times without allocating:

- `IrregularExchangePlan`: every rank sends a buffer of its own length to each rank it names (a sparse all-to-all of
  variable counts), with its adjoint.
- `PieceTransferPlan`: pieces of variable length, each held by a range of ranks, moved between the root and their owners
  one piece at a time.
- `SegmentReducePlan`: each segment summed over the ranks that hold contributions to it, in rank order, and delivered to
  the root, bitwise the same on every run.

The application packs and unpacks its own data: a plan moves buffers, so it never calls back into application code,
and the caller can pack a piece straight from its own arrays (with logarithms, flips or several fields) as it moves.

## Irregular exchange

```julia
plan = IrregularExchangePlan(context, Float64, send_counts, receive_counts)   # one count per rank
for q in 0:nranks(context)-1
    pack!(send_buffer(plan, q), q)            # what goes to rank q
end
exchange!(plan)
for q in 0:nranks(context)-1
    unpack!(receive_buffer(plan, q), q)       # what came from rank q
end
```

`send_counts[q + 1]` elements go to rank `q` and `receive_counts[q + 1]` come from it. When the plan is created, the
ranks exchange their send counts (one all-to-all of the counts), so a rank that expects another count than its partner
sends fails the creation on every rank. A rank sends itself nothing: its `receive_buffer` from itself is its
`send_buffer` to itself, and its two counts for itself must be equal.

An execution posts every receive, then every send, and waits for them all. Each pair of ranks exchanges at most one
message per direction, and none when the count is zero. `exchange_adjoint!(plan)` is the transpose: each receive buffer
goes back to the rank it came from, where it overwrites the send buffer. Summed over the ranks,
`⟨exchange(x), y⟩ = ⟨x, exchange_adjoint(y)⟩`, with `x` the send buffers and `y` the receive buffers.

## Pieces between the root and their owners

```julia
plan = PieceTransferPlan(context, Float64, lengths, owners; direction = :scatter, buffer = shared)
if isroot(context)
    send_pieces!(plan, packed)                 # a Vector{Vector{T}}: packed[p] for every piece with another owner
else
    for p in local_pieces(plan)
        unpack!(receive_piece!(plan, p), p)    # into the plan's (or the shared) buffer
    end
end
```

Piece `p` has `lengths[p]` elements and is held by the ranks `owners[p]`, a nonempty range. In a scatter
(`direction = :scatter`), the root sends each piece to every owner but itself. It can send all of them at once
(`send_pieces!`, non-blocking, then it waits) or one piece at a time (`send_piece!(plan, p, values)`, blocking, to
the piece's owners in rank order). The other owners receive with `receive_piece!(plan, p)`, into the plan's buffer, or
with `receive_piece!(destination, plan, p)`. In a gather (`direction = :gather`), each piece has one owner, which sends
it to the root with `send_piece!`; the root receives it with `receive_piece!`. Pieces the root owns never move.

Every rank walks its pieces in increasing order, and the root walks every piece that moves; a piece only the root owns
is neither sent nor received. The plan checks that order before any message: a piece skipped, repeated or out of order
aborts the job, because pieces of equal length share the plan's tag and would otherwise arrive in each other's place.
`send_pieces!` sends a whole round, so the root calls it only between rounds of `send_piece!`. Its buffers come in a
`Vector{Vector{T}}`, which holds them alive until the sends complete, and every buffer it will read is checked (assigned,
long enough) before the first message. The plan's buffer holds the largest piece this rank receives. `buffer` lends a `Vector{T}` that several plans can share, so that one piece-sized
buffer serves them all, as FFNOML's spherical views had one.

## Ordered segment reduction

```julia
plan = SegmentReducePlan(context, Float64, lengths, owners; buffer = shared)
for s in reduce_segments(plan)                 # this rank's segments; every segment on the root
    if rank(context) in owners[s]
        acc = segment_accumulator!(plan, s)    # zeros, or the earlier owners' sum
        for piece in my_pieces_of(s)
            acc .+= piece                      # in this rank's own order
        end
    end
    total = ordered_segment_reduce!(plan, s)   # passes the sum on
    isroot(context) && fold!(total, s)         # the segment's total, on the root
end
```

Segment `s` (`lengths[s]` elements) is summed over its owners `owners[s]` in rank order. The first owner starts from
zeros. Each later owner receives the sum so far from the previous rank and adds its own contributions. The last owner
sends the total to the root. The order of additions is fixed, so the result is bitwise the same on every run, with any
number of threads and any timing.

The owner ranges must move forward: from one segment to the next, neither their first nor their last rank decreases.
Each rank then owns consecutive segments, and the segments it shares with the next rank come last. Every step is
blocking, and because every rank walks the segments in the same order, the chain cannot deadlock. On the root,
`ordered_segment_reduce!` returns each segment's total. When the root is the last owner, the total is its own
accumulator; otherwise it is received into `buffer` (shared, or the plan's own). Other ranks get an empty view. The
element type needs a `zero`, which the first owner starts from: one without is refused when the plan is created.

## Creation, failures and tags

Creating any of these plans is collective, as for a [`TransferPlan`](julia-transfers.md). Every rank creates the same
plans in the same order, and each plan reserves its own MPI tag once every check has passed. The ranks compare a digest
of the plan (its kind, element type, lengths, owners, root and direction) before any collective of the plan's own, so
ranks that create different kinds of plan fail together instead of waiting in incompatible collectives. Irregular
counts differ between ranks, so those are compared pairwise afterwards, with one all-to-all.
An argument refused on one rank, or a plan that differs between ranks, fails the creation on every rank. The exception
is `DimensionMismatch` if some rank's problem is one, else `ArgumentError`, and the failed creation takes no tag.

A message holds at most `typemax(Cint)` elements, so a larger count, piece or segment is refused when it would be sent.
A call that breaks a piece or segment plan aborts the job when more than one rank runs, because its partners are
already waiting. Such a call is a piece out of range, a rank without that role, a buffer too short or a step out of
order. A plan on a serial context sends nothing and creates no MPI datatype.

## Tests

The serial suite covers:

- exchanges to the rank itself;
- pieces and segments on one rank;
- argument errors and protocol errors;
- tags and allocations.

`test/mpi/workers/irregular.jl` runs on 1–4 ranks, with the root at rank 0 and at the last rank, and checks:

- **Exchanges:** random sparse counts (zeros, ranks that only send or only receive), Float64 and Int32. Every received
  value is checked against its sender, the adjoint against the transpose, and the dot-product identity is tested.
- **Pieces:** work units split into lanes, with the lanes dealt to the ranks in order (units shared by several ranks,
  ranks without lanes). The units are scattered all at once and one at a time, into the plan's buffer, a shared
  buffer and a destination; the lanes are gathered to the root.
- **Segment reduction:** each unit's lanes are summed along their owners, bitwise against the serial sum in rank and
  lane order.
- **Allocations:** no allocation after a warm-up.
- **Refusals:** mismatched counts, arguments refused on the last rank, owner ranges that move back, other lengths on
  rank 0, and an exchange plan on rank 0 against each other kind of plan elsewhere (and the reverse).

`pieces_invalid.jl` aborts the job from the last rank for a gathered piece that is too short, a segment step out of
order, and scattered pieces of equal length received out of order, repeated or skipped; and from the root for a batched
scatter without a buffer for every piece. The abort must end the job, not leave it to the timeout.
