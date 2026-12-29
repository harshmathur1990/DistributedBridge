# A rank that dies: the last rank throws while the others wait in a barrier. MPI.Abort must end every rank, and the
# harness must report a failure rather than a timeout.
import MPI

MPI.Init()
comm = MPI.COMM_WORLD
try
    MPI.Comm_rank(comm) == MPI.Comm_size(comm) - 1 && error("injected failure")
    MPI.Barrier(comm)
catch exception
    println(stderr, "rank ", MPI.Comm_rank(comm), ": ", sprint(showerror, exception))
    MPI.Abort(comm, 1)
end
MPI.Finalize()
