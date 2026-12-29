# A deadlock: rank 0 waits for a message that rank 1 never sends. The harness must kill it and report a timeout.
import MPI

MPI.Init()
if MPI.Comm_rank(MPI.COMM_WORLD) == 0
    MPI.Recv!([0], MPI.COMM_WORLD; source = 1, tag = 1)
else
    sleep(3600)
end
MPI.Finalize()
