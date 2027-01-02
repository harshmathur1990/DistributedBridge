# Changelog

Versions follow [Semantic Versioning](https://semver.org); before 1.0 a minor version may change the API. The Julia
and Python packages are released together with the same version number.

## Unreleased

- Julia: `root_execute(f, context)` runs `f()` on the root while every other rank waits for its verdict in a read on a
  TCP connection made for the call, not in an MPI collective; every rank throws when `f` throws. After the status, an
  agreement (acknowledge, then proceed or cancel) makes every rank enter the final barrier or none; a failure that
  leaves it unknown aborts the job. Before the root's work, the ranks agree on the arguments, on the root's listening
  socket and address and on every connection (the connect timeout covers accepting, reading a peer's rank, resolving
  the root's host, which the ranks also agree on, and each connection attempt, and later the status writes with the acknowledgements), so that a setup failure on any rank fails
  the call everywhere; a peer that stops reading its status has its connection severed at the deadline while the
  healthy peers get the cancellation. A connection closed at a deadline is severed first (shutdown), since `close`
  waits for a pending write; the worker client's deadlines and its cancellation of a running request do the same. Connect and status
  timeouts, the control host, the abort label and an `events` callback for diagnostics (whose exceptions only warn)
  are keywords. Tested on 1, 2 and 4 ranks with the root at rank 0 and at the last rank
  (timeouts, a timeout on one rank, a late acknowledgement, the root's failure, setup failures: a peer withholding its
  rank, failing as it connects or announcing another rank, the root unable to listen, a timeout refused on one rank; an
  events callback that throws) and, on 4 ranks, the four failures that abort the job.
- Julia client and Python worker: a worker registers operations by name (`Operation`, `ArraySpec` with dtype, number
  of dimensions, the axis its ranks split along, reusable inputs, optional outputs) and serves them over one socket
  (`Server`); the Julia client starts it (`launch_worker`, a fresh token and a port file: no port found free first) or
  connects to it (`connect_worker`) and sends requests (`execute!`). A new protocol of self-describing frames
  (`docs/design/worker-protocol.md`): binary metadata, every array with its dtype and dimensions, the operations and
  their arrays announced at the handshake with version negotiation, error frames for refused requests (the worker keeps
  serving) and fatal ones, reused inputs handed back as the same objects, optional request timeouts, shutdown with
  terminate and kill. Arrays move between the socket and their own memory, or a chunk at a time when converted. A
  worker of several ranks (`TorchRanks`) broadcasts each request on a gloo group, scatters the inputs and gathers the
  outputs along their axes; a fatal error ends the failing rank at once (only a coordinated end waits for every rank).
  Reused inputs are kept with their dtype, global shape and axis, and a reuse that declares them otherwise is refused.
  The client's deadlines bound the connection, the handshake and the shutdown; a close cancels a request still running
  in another task at its deadline; arrays must be indexed from 1. Tested on one process and on three gloo
  ranks from Julia (the regression's new `integration` part, with workers that never answer) and from Python.
- Documentation: the published pages describe the library on its own terms, without reference to the application it
  was extracted from; the design notes (the extraction audit and the roadmap) stay in `docs/design/` but are no longer
  part of the site. A new page, "How the pieces fit", follows one example application (an ocean model fitted to
  acoustic tomography, with a neural network on GPUs) through every available operation.
- Julia: plans for data outside a Cartesian layout, with the same collective creation, digests, refusals and one MPI tag
  per plan as the other plans, and no allocation per execution:
  - `IrregularExchangePlan`: a sparse all-to-all of per-rank counts through the plan's send and receive buffers
    (`send_buffer`, `receive_buffer`, `exchange!`), with its adjoint `exchange_adjoint!`. Counts are checked pairwise
    at creation, and a rank's own buffer is read where it was written.
  - `PieceTransferPlan`: pieces of variable length held by ranges of ranks, scattered from the root (`send_pieces!` all
    at once, or `send_piece!` one at a time) or gathered to it (`send_piece!`, `receive_piece!`), one piece per call, into
    a buffer several plans can share.
  - `SegmentReducePlan` (`reduce_segments`, `segment_accumulator!`, `ordered_segment_reduce!`): each segment summed
    along its contiguous owners in rank order and delivered to the root, bitwise reproducible.

  Every plan compares its digest (kind first) before any collective of its own, and takes its tag only after every
  check, so ranks creating different kinds of plan fail together. Piece transfers check each rank's order (a piece
  skipped, repeated or out of order aborts the job, as equal lengths would swap silently) and every buffer of a batched
  scatter before the first message; its buffers come in a `Vector{Vector{T}}`. A segment plan's element type needs a `zero`
  (checked at creation), and a piece plan's direction is compared by identity, so neither fails on one rank alone. A call that breaks a piece or segment
  plan aborts the job. Tested on 1-4 ranks, with the root at rank 0 and at the
  last rank: received values against their senders, the adjoint against the transpose, the dot-product identity, and
  the sums bitwise against the serial order.
- Julia: `HaloExchangePlan` with `exchange_halos!` and its adjoint `exchange_halos_adjoint!`: each rank's block of a
  `CartesianLayout` padded by `width = (wx, wy)` (0 for a halo along one dimension) from its neighbours, the x stage then
  the y stage across the padded x extent (corners through the y stage), the adjoint in reverse; open edges `:replicate`
  or `:zero`, periodic axes from the layout (a rank its own neighbour copies without MPI); one blocking send-receive per
  direction, one MPI tag per plan, the same collective creation, digest and refusals as a `TransferPlan`; no
  allocation per execution. Tested on 1-4 ranks against the serial reference and the serial transpose, with the
  dot-product identity.
- Julia: threaded packing (`threads = true`) uses one task per 2²⁰ values copied (rounded down; tasks take whole runs, so
  2²⁰ per task on average), at most one per thread and per contiguous run: copies below 2·2²⁰ values and single runs
  allocate nothing, and a batched execution copies every rank's block in one split loop, so its tasks no longer grow
  with the number of ranks. The MPI tests check allocations with threads on.
- Julia: `TransferPlan` with `scatter!` and `gather!` between the root and the blocks of a `CartesianLayout`, for any two
  decomposed dimensions of an array; batched or sequential root schedule, one message per rank in rank order; packing
  buffers shareable between plans; each plan reserves its own MPI tag, and the ranks compare a digest of every plan
  (element type, dims, axes, layout, root, schedule, tag), so plans created in another order or with other arguments
  fail on every rank; argument errors on one rank (also arguments of the wrong type) fail the creation on every rank,
  with the same kind of exception; blocks beyond an MPI message's Cint
  count are refused; a wrong array or a shrunk buffer found inside an execution aborts the job; no allocation per
  execution. Tested on 1-4 ranks against the serial reference, with the dot-product identity.
- Julia: `Context` (`initialize_parallel` on `COMM_WORLD` or a given communicator, which it duplicates and frees; MPI
  finalized only by the context that initialized it; `serial_context`; `with_rank_failure_abort`), the collectives
  `barrier`, `broadcast_object`, `broadcast_buffer!`, `global_sum/max/min(!)`, `any_rank`, `all_ranks`,
  `gather_object`, and `CartesianLayout` (a near-square grid, x slabs or a given grid, uneven splits, owner and
  index maps, neighbours at open and periodic edges). MPI is finalized when the last open context closes, if a context
  initialized it (`finalize_mpi!` completes it when the last context closed off the initializing thread); a context is
  created, used and finalized only on its own thread (below thread level serialized, the one that initialized MPI); a
  rank failure aborts the whole job through `COMM_WORLD`, from the context's thread. Tested serially and on 1-4 MPI
  ranks: split communicators, failing ranks (also stalled outside MPI, and on a one-rank context of a larger job),
  contexts closed in either order, and calls from the wrong thread.
- Python: `partition_range` and `partition_sizes`; `distributed_bridge.torch` with `start_process_group`, `scatter_slabs`
  and `gather_slabs` (moved from FFNOML's FFNO service, with its all-peer point-to-point schedule), tested on 1-4 gloo
  ranks and 1-3 NCCL ranks (with empty slabs), with the schedule recorded from the real calls. Rank 0's slab is a copy,
  never a view of its input array; a failed `start_process_group` leaves the P2P batch setting unchanged.
- Julia package `DistributedBridge` and Python package `distributed-bridge`.
- Test harnesses that run MPI programs and multi-process PyTorch workers with a hard timeout, reporting a deadlock or
  a dead rank as a failure.
- `run_regression.sh` (parts julia, mpi, python), continuous integration, documentation site.
- Design documents: the architectural audit of FFNOML (`docs/design/phase0-audit.md`) and the roadmap
  (`docs/design/roadmap.md`).
