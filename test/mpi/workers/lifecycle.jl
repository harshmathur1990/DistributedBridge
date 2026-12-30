# Two open contexts, the first of which initialized MPI: finalizing either first leaves the other working, and MPI is
# finalized only when the last of them is (the second argument: "owner-first" or "owner-last").
using DistributedBridge
import MPI

order = ARGS[2]
a = initialize_parallel()                                   # initializes MPI
b = initialize_parallel()                                   # MPI already initialized
n = nranks(a)
check(condition, what) = condition || error("rank $(rank(a)): $what")
first_, second = order == "owner-first" ? (a, b) : (b, a)
finalize_parallel!(first_)
check(MPI.Initialized() && !MPI.Finalized(), "MPI was finalized while a context was still open ($order)")
check(global_sum(1, second) == n, "the open context no longer works ($order)")
barrier(second)
c = initialize_parallel()                                   # a context opened after one was closed counts too
finalize_parallel!(second)
check(!MPI.Finalized(), "MPI was finalized while a third context was open ($order)")
check(global_sum(2, c) == 2n, "the third context no longer works ($order)")
r = rank(c)
finalize_parallel!(c)
check(MPI.Finalized(), "MPI was not finalized after the last context ($order)")
finalize_parallel!(first_)                                   # closing again does nothing
r == 0 && (println("LIFECYCLE_OK ranks=$n order=$order"); flush(stdout))
