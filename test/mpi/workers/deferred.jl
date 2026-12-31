# The last context closed on a thread other than the one that initialized MPI (thread level multiple, 2 Julia threads):
# context A, which initializes MPI, belongs to thread 1 and context B to thread 2; A is closed first, then B on thread 2.
# B's close must succeed and leave MPI's finalization pending: "explicit" (the second argument) completes it with
# finalize_mpi! on thread 1 (after a refused attempt on thread 2); "exit" leaves it to the normal end of the process.
using DistributedBridge
import MPI

mode = ARGS[2]
Threads.nthreads() >= 2 || error("deferred.jl needs 2 Julia threads")
a = initialize_parallel(threadlevel = :multiple)          # initializes MPI on thread 1
r, n = rank(a), nranks(a)
check(condition, what) = condition || error("rank $r: $what")
function on_thread_2(f)                                    # f() on Julia thread 2, its result here
    result = Ref{Any}()
    Threads.@threads :static for i in 1:2
        Threads.threadid() == 2 && (result[] = f())
    end
    return result[]
end
b = on_thread_2(() -> initialize_parallel(threadlevel = :multiple))
check(b.thread == 2 && on_thread_2(() -> global_sum(1, b)) == n, "context B does not work on thread 2")
finalize_parallel!(a)
check(MPI.Initialized() && !MPI.Finalized(), "MPI was finalized while B was open")
on_thread_2(() -> finalize_parallel!(b))                   # the last context, closed off the initializing thread
check(MPI.Initialized() && !MPI.Finalized(), "MPI was finalized off the thread that initialized it")
if mode == "explicit"
    refused = on_thread_2(() -> try finalize_mpi!(); false catch exception; exception isa ArgumentError end)
    check(refused && !MPI.Finalized(), "finalize_mpi! on thread 2 was not refused, or finalized MPI")
    check(finalize_mpi!() && MPI.Finalized(), "finalize_mpi! on thread 1 did not finalize MPI")
    check(!finalize_mpi!(), "a second finalize_mpi! claimed to finalize")
end
r == 0 && (println("DEFERRED_OK ranks=$n mode=$mode"); flush(stdout))   # "exit": MPI.jl finalizes MPI at exit
