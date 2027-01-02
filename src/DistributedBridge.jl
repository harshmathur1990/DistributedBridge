"""
    DistributedBridge

Distributed array communication for Julia applications, and the Julia side of the coupling to Python workers.

Available: the communication [`Context`](@ref), collectives on it, [`CartesianLayout`](@ref) decompositions, and
[`TransferPlan`](@ref) scatter and gather between the root and the ranks, [`HaloExchangePlan`](@ref) halo exchanges
with their adjoints, [`IrregularExchangePlan`](@ref) exchanges between any pairs of ranks, and pieces held by ranges of
ranks: [`PieceTransferPlan`](@ref) between the root and their owners, [`SegmentReducePlan`](@ref) summed in rank
order; the client of a Python worker ([`launch_worker`](@ref), [`execute!`](@ref)); and work on the root alone while
the other ranks wait for its verdict outside MPI ([`root_execute`](@ref)).
"""
module DistributedBridge

import MPI
import Serialization
import Sockets

export Context, initialize_parallel, serial_context, finalize_parallel!, finalize_mpi!, isparallel, rank, nranks, root,
    isroot, communicator, assert_mpi_thread, abort_on_rank_failure, with_rank_failure_abort
export barrier, broadcast_object, broadcast_buffer!, global_sum, global_max, global_min, global_sum!, global_max!,
    global_min!, any_rank, all_ranks, gather_object
export CartesianLayout, global_size, process_grid, coordinates, rank_at, local_ranges, local_size, owner, global_index,
    local_index, neighbour
export TransferPlan, local_dims, buffer_length, scatter!, gather!
export HaloExchangePlan, padded_dims, exchange_halos!, exchange_halos_adjoint!
export IrregularExchangePlan, send_buffer, receive_buffer, exchange!, exchange_adjoint!
export PieceTransferPlan, local_pieces, send_pieces!, send_piece!, receive_piece!
export SegmentReducePlan, reduce_segments, segment_accumulator!, ordered_segment_reduce!
export WorkerClient, WorkerError, WorkerArray, WorkerOperation, connect_worker, launch_worker, execute!, worker_memory,
    worker_ranks, worker_operations
export root_execute

include("Runtime.jl")
include("Collectives.jl")
include("Layouts.jl")
include("Transfers.jl")
include("HaloExchange.jl")
include("IrregularExchange.jl")
include("Pieces.jl")
include("Workers.jl")
include("RootExecute.jl")

end
