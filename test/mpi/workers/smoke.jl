# Every rank: a sum over ranks and a ring of point-to-point messages on a duplicate of COMM_WORLD, checked against the
# values each rank can compute alone.
import MPI

MPI.Init()
comm = MPI.Comm_dup(MPI.COMM_WORLD)
rank, ranks = MPI.Comm_rank(comm), MPI.Comm_size(comm)
MPI.Allreduce(rank, +, comm) == ranks * (ranks - 1) ÷ 2 || error("rank $rank: wrong sum over ranks")
received = [-1]
request = MPI.Irecv!(received, comm; source = mod(rank - 1, ranks), tag = 1)
MPI.Send([rank], comm; dest = mod(rank + 1, ranks), tag = 1)
MPI.Wait(request)
received[1] == mod(rank - 1, ranks) || error("rank $rank: received $(received[1]) from the ring")
MPI.free(comm)
MPI.Finalize()
