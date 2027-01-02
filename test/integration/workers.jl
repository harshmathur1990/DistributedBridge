# The Julia client against a real Python worker (tests/worker_fixture.py), launched as one process and, with torchrun,
# as several ranks on gloo: the handshake and the announced operations; round trips of every dtype, with inputs sent
# from their own memory and converted a chunk at a time (an array larger than the chunk), outputs received into other
# element types, binary metadata; refusals that leave the worker serving (the operation's validation, a split length
# below the ranks, an output array of the wrong size), client-side refusals that send nothing; reused inputs passed as
# the same objects, an optional output absent; the memory request; a request timeout; a worker rank that dies, an
# operation that fails, a token the worker rejects; allocations independent of the array size; shutdown.
#
# julia --project=. test/integration/workers.jl PYTHON [RANKS]      (RANKS > 1: torchrun --standalone, gloo)
# Prints WORKERS_OK ranks=RANKS at the end; any failure throws.
using DistributedBridge
using Test

python = ARGS[1]
ranks = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 1
repository = dirname(dirname(@__DIR__))
fixture = joinpath(repository, "tests", "worker_fixture.py")
directory = mktempdir()
environment = ("PYTHONPATH" => joinpath(repository, "python"), "OMP_NUM_THREADS" => "1")
command = ranks == 1 ? `$python $fixture` :
    `$python -m torch.distributed.run --standalone --nproc_per_node=$ranks $fixture`
launch(; env = environment) = launch_worker(command; host = "127.0.0.1", directory, name = "fixture", timeout = 120,
                                            environment = env)

# an array indexed from 0 along every dimension (only its axes matter: the client refuses it before reading it)
struct ZeroBased{T,N} <: AbstractArray{T,N}
    a::Array{T,N}
end
Base.size(z::ZeroBased) = size(z.a)
Base.axes(z::ZeroBased) = map(n -> Base.IdentityUnitRange(0:n-1), size(z.a))
Base.getindex(z::ZeroBased{T,N}, i::Vararg{Int,N}) where {T,N} = z.a[(i .+ 1)...]

@testset "worker integration, $ranks rank(s)" begin
    w = launch()
    @test worker_ranks(w) == ranks && isopen(w)
    ops = worker_operations(w)
    @test sort!(collect(keys(ops))) == [:die, :fail, :product, :scale, :types, :wait]
    @test [(a.name, a.eltype, a.ndims, a.axis, a.reusable) for a in ops[:product].inputs] ==
          [(:a, Float32, 2, 2, true), (:b, Float32, 2, 2, false)]
    @test [a.optional for a in ops[:product].outputs] == [false, true, false, false]

    # round trips: Float64 from its own memory; Float32 converted on the way (a chunk is 16 MiB: 2^22 Float64 values)
    x = reshape(collect(1.0:60.0), 3, 5, 4)
    y = zeros(3, 5, 4)
    @test execute!((y = y,), w, :scale, (x = x,); metadata = (factor = 2.5,)) == (y = true,)
    @test y == 2.5 .* x
    big = rand(Float32, 2, 3 * 2^20 + 7, 1)              # 6.3 M values: several chunks each way
    out = zeros(Float32, size(big))                        # received as Float64 on the wire, converted into Float32
    execute!((y = out,), w, :scale, (x = big,); metadata = (factor = 1.0,))
    @test out == big
    tiny = Float64(Float32(1e-7))                          # binary metadata: no text formatting of the value
    execute!((y = y,), w, :scale, (x = x,); metadata = (factor = tiny,))
    @test y == tiny .* x
    if ranks == 1                                          # inputs without an axis stay on rank 0
        i = Int32[1, 2, 3]; u = UInt8[7, 8, 9]; io = zeros(Int64, 3); uo = zeros(UInt8, 3)
        execute!((i = io, u = uo), w, :types, (i = i, u = u))
        @test io == [2, 3, 4] && uo == [9, 8, 7]
    end

    # refusals: the worker keeps serving
    e = try execute!((y = y,), w, :scale, (x = x,); metadata = (factor = -1.0,)); nothing catch err; err end
    @test e isa WorkerError && e.kind == "refused" && !e.fatal && occursin("negative", e.message) && isopen(w)
    if ranks > 1
        thin = ones(3, ranks - 1, 2)                      # split length below the ranks
        e = try execute!((y = zeros(3, ranks - 1, 2),), w, :scale, (x = thin,); metadata = (factor = 1.0,)); nothing
        catch err; err end
        @test e isa WorkerError && e.kind == "arguments" && isopen(w)
    end
    e = try execute!((y = zeros(3, 5),), w, :scale, (x = x,); metadata = (factor = 1.0,)); nothing catch err; err end
    @test e isa DimensionMismatch && isopen(w)             # the wrong output array: the payload is read and dropped
    @test_throws ArgumentError execute!((y = y,), w, :nothing, (x = x,))
    @test_throws ArgumentError execute!((y = y,), w, :scale, (x = ones(3, 5),); metadata = (factor = 1.0,))
    @test_throws ArgumentError execute!((y = y,), w, :scale, (x = x, z = x); metadata = (factor = 1.0,))
    execute!((y = y,), w, :scale, (x = x,); metadata = (factor = 3.0,))
    @test y == 3 .* x                                      # still in step

    # reused inputs: the operation sees the same object again
    a = Float32.(reshape(1:2*4ranks, 2, 4ranks)); b = fill(2.0f0, size(a))
    c = zeros(Float32, size(a)); d = zeros(Float32, size(a)); same = zeros(Int64, 1); rows = zeros(Int32, 1, 4ranks)
    got = execute!((c = c, d = d, same = same, rank_rows = rows), w, :product, (a = a, b = b); inputs_name = "h")
    @test got == (c = true, d = true, same = true, rank_rows = true) && c == a .* b && d == a .+ b && same == [0]
    @test rows == reshape(repeat(0:ranks-1; inner = 4), 1, :)        # each rank's slab along the split axis
    fill!(d, -1)
    got = execute!((c = c, d = d, same = same, rank_rows = rows), w, :product, (b = 3b,); inputs_name = "h",
                   reuse_inputs = true, metadata = (both = false,))
    @test got.d == false && all(==(-1), d)                 # an optional output not returned: untouched
    @test c == 3 .* a .* b && same == [1]
    e = try execute!((c = c, same = same, rank_rows = rows), w, :product, (b = b,); inputs_name = "other",
                     reuse_inputs = true); nothing catch err; err end
    @test e isa WorkerError && e.kind == "reuse"

    # memory: one entry per rank
    memory = worker_memory(w)
    @test length(memory) == ranks && all(m -> m.total > 0, memory)

    # allocations do not grow with the array: a request of 8 times more values allocates about as much
    small = rand(2, 64, 8); large = rand(2, 64, 64); ys = similar(small); yl = similar(large)
    request(o, i) = @allocated execute!((y = o,), w, :scale, (x = i,); metadata = (factor = 1.0,))
    request(ys, small); request(yl, large)
    as, al = request(ys, small), request(yl, large)
    @test al < 2as + 4096 && al < 64 * 1024

    @test isempty(close(w)) && !isopen(w) && !process_running(w.process)
    @test isempty(close(w))                                # a second close does nothing

    # arrays with other indices than 1:n are refused before anything is sent (their elements are copied by linear index)
    w = launch()
    @test_throws ArgumentError execute!((y = y,), w, :scale, (x = ZeroBased(x),); metadata = (factor = 1.0,))
    @test_throws ArgumentError execute!((y = ZeroBased(y),), w, :scale, (x = x,); metadata = (factor = 1.0,))
    strided = reshape(view(vec(x), 1:60), 3, 5, 4)               # not dense, indexed from 1: sent through the chunk
    execute!((y = y,), w, :scale, (x = strided,); metadata = (factor = 2.0,))
    @test y == 2 .* x && isopen(w)
    # a close while another task's request runs without a timeout: the request is cancelled at close's deadline
    running = @async try execute!(NamedTuple(), w, :wait, NamedTuple(); metadata = (seconds = 60.0,)); nothing
    catch err; err end
    sleep(2)
    started = time()
    problems = close(w; timeout = 3)
    @test any(p -> occursin("cancelled", p), problems) && time() - started < 25 && !process_running(w.process)
    @test fetch(running) !== nothing && !isopen(w)

    # a request not answered in time closes the connection; the worker is then stopped
    w = launch()
    @test_throws ErrorException execute!(NamedTuple(), w, :wait, NamedTuple(); metadata = (seconds = 60.0,), timeout = 2)
    @test !isopen(w)
    close(w; timeout = 5)
    @test !process_running(w.process)

    # an operation that fails: a fatal error, the client is closed; on several ranks it fails on the last one only, the
    # others going on to the gather: the failing rank exits at once (no final barrier), and the launcher ends the others
    w = launch()
    z = zeros(Int32, 1, 4ranks)
    started = time()
    e = try execute!((z = z,), w, :fail, (x = z,); metadata = (rank = ranks - 1,), timeout = 300); nothing
    catch err; err end
    @test e !== nothing && !isopen(w) && time() - started < 120
    ranks == 1 && @test e isa WorkerError && e.fatal && e.kind == "ValueError"
    close(w; timeout = 60)
    @test !process_running(w.process)

    # a worker rank that dies (the last one): the client reports it instead of waiting
    w = launch()
    e = try execute!(NamedTuple(), w, :die, NamedTuple(); metadata = (rank = ranks - 1,), timeout = 120); nothing
    catch err; err end
    @test e !== nothing && !isopen(w)
    close(w; timeout = 20)
    @test !process_running(w.process)

    # a worker that accepts the connection but never answers the handshake: the launch gives up at its deadline and
    # stops it; one that never answers the shutdown: close gives up at its deadline, then terminates it
    if ranks == 1
        hang = joinpath(repository, "tests", "worker_hang.py")
        started = time()
        e = try launch_worker(`$python $hang handshake`; host = "127.0.0.1", directory, name = "hang", timeout = 5,
                              environment); nothing catch err; err end
        @test e isa ErrorException && occursin("handshake", sprint(showerror, e)) && time() - started < 30
        w = launch_worker(`$python $hang shutdown`; host = "127.0.0.1", directory, name = "hang", timeout = 30,
                          environment)
        started = time()
        problems = close(w; timeout = 3)
        @test length(problems) == 2 && occursin("shutdown", problems[1]) && !process_running(w.process)
        @test time() - started < 20
        # a close that first waits for another task's request keeps its one deadline for the shutdown's answer too:
        # 4 s of the request, then the rest of 5 s for the BYE that never comes (not another 5 s)
        w = launch_worker(`$python $hang shutdown`; host = "127.0.0.1", directory, name = "hang", timeout = 30,
                          environment)
        running = @async execute!(NamedTuple(), w, :wait, NamedTuple(); metadata = (seconds = 4.0,))
        sleep(0.5)
        started = time()
        problems = close(w; timeout = 5)
        @test fetch(running) == NamedTuple() && any(p -> occursin("shutdown", p), problems)
        @test time() - started < 7.5 && !process_running(w.process)
        # a close while another task's request is blocked writing a large input the worker never reads: cancelled at
        # close's deadline (the connection is severed: a plain close would wait for the write)
        w = launch_worker(`$python $hang shutdown`; host = "127.0.0.1", directory, name = "hang", timeout = 30,
                          environment)
        running = @async try execute!(NamedTuple(), w, :sink, (x = zeros(1 << 24),)); nothing catch err; err end
        sleep(1)
        started = time()
        problems = close(w; timeout = 1)
        @test any(p -> occursin("cancelled", p), problems) && time() - started < 15 && !process_running(w.process)
        @test fetch(running) !== nothing
    end

    # a token the worker rejects: the launch fails with the worker's message, and the worker is stopped
    e = try launch(env = (environment..., "BRIDGE_WORKER_TOKEN" => "someone-else")); nothing catch err; err end
    @test e isa WorkerError && e.fatal && occursin("token", e.message)
end
println("WORKERS_OK ranks=$ranks")
