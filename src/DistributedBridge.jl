"""
    DistributedBridge

Distributed array communication for Julia applications, and the Julia side of the coupling to Python workers.

The package is being extracted from FFNOML; see `docs/design/phase0-audit.md` for the planned API. Available: the
communication [`Context`](@ref), collectives on it, and [`CartesianLayout`](@ref) decompositions.
"""
module DistributedBridge

import MPI

export Context, initialize_parallel, serial_context, finalize_parallel!, finalize_mpi!, isparallel, rank, nranks, root,
    isroot, communicator, assert_mpi_thread, abort_on_rank_failure, with_rank_failure_abort
export barrier, broadcast_object, broadcast_buffer!, global_sum, global_max, global_min, global_sum!, global_max!,
    global_min!, any_rank, all_ranks, gather_object
export CartesianLayout, global_size, process_grid, coordinates, rank_at, local_ranges, local_size, owner, global_index,
    local_index, neighbour

include("Runtime.jl")
include("Collectives.jl")
include("Layouts.jl")

end
