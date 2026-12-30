# The thread rules, on 2 Julia threads: a context is used and finalized only on the thread that created it, and at
# thread level funneled it is created only on the thread that initialized MPI (here the worker initializes MPI itself).
# On another thread the failure wrapper is refused, and abort_on_rank_failure only prints (it may not call MPI there:
# if it aborted, the job would end before THREADS_OK).
using DistributedBridge
import MPI

Threads.nthreads() >= 2 || error("threads.jl needs 2 Julia threads")
MPI.Init(threadlevel = :funneled)
context = initialize_parallel()
r, n = rank(context), nranks(context)
failures = Channel{String}(8)
# on another thread: a collective, a finalization and a new context must each be refused, without calling MPI
Threads.@threads :static for i in 1:2
    Threads.threadid() == 1 && continue
    for (what, f) in (("collective", () -> global_sum(1, context)), ("finalize", () -> finalize_parallel!(context)),
                      ("new context", () -> initialize_parallel()),
                      ("failure wrapper", () -> with_rank_failure_abort(() -> 1, context)))
        try
            f(); put!(failures, "$what was allowed on thread $(Threads.threadid())")
        catch exception
            exception isa ArgumentError || put!(failures, "$what: $(sprint(showerror, exception))")
        end
    end
end
Threads.@threads :static for i in 1:2
    Threads.threadid() == 1 && continue
    abort_on_rank_failure(ErrorException("injected on a worker thread"), backtrace(), context;
                          label = "WORKER_THREAD_FAILURE")
end
close(failures)
problems = collect(failures)
isempty(problems) || error("rank $r: " * join(problems, "; "))
global_sum(1, context) == n || error("rank $r: the context no longer works on its own thread")
finalize_parallel!(context)
!MPI.Finalized() || error("rank $r: the context finalized MPI the worker initialized")
MPI.Barrier(MPI.COMM_WORLD)
r == 0 && (println("THREADS_OK ranks=$n threads=$(Threads.nthreads())"); flush(stdout))
MPI.Finalize()
