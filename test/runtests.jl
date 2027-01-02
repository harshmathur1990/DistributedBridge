# The serial Julia suite (Pkg.test()). The multi-rank tests are in test/mpi/run.jl, which run_regression.sh runs as its
# own part.
using Test
using TOML
using DistributedBridge

# packages the library may depend on: MPI.jl and the standard library, never an application
const ALLOWED_DEPENDENCIES = Set(["MPI", "Sockets", "Serialization", "LinearAlgebra"])

@testset "DistributedBridge" begin
    @testset "dependencies are generic" begin
        project = TOML.parsefile(joinpath(pkgdir(DistributedBridge), "Project.toml"))
        @test issubset(keys(get(project, "deps", Dict())), ALLOWED_DEPENDENCIES)
        @test !haskey(project, "sources")                       # nothing pinned to a developer's checkout
    end

    @testset "serial context" begin
        context = serial_context()
        @test !isparallel(context) && rank(context) == 0 && nranks(context) == 1 && root(context) == 0 && isroot(context)
        @test_throws ArgumentError communicator(context)
        assert_mpi_thread(context)
        # every collective returns its input, as on one rank; arrays are not aliased by the returning reductions
        @test barrier(context) === nothing
        @test broadcast_object((a = 1, b = "x"), context) == (a = 1, b = "x")
        buffer = [1.0, 2.0]; @test broadcast_buffer!(buffer, context) === buffer && buffer == [1.0, 2.0]
        @test global_sum(3, context) == 3 && global_max(-2.5, context) == -2.5 && global_min(7, context) == 7
        values = [1, 2, 3]; summed = global_sum(values, context)
        @test summed == values && summed !== values
        @test global_sum!(values, context) === values && global_max!(values, context) == [1, 2, 3]
        @test any_rank(true, context) && !any_rank(false, context) && all_ranks(true, context) && !all_ranks(false, context)
        @test gather_object(:me, context) == [:me]
        # a failure on a serial context is printed with its label and left to the caller
        @test_throws ErrorException with_rank_failure_abort(() -> error("injected"), context; label = "TEST_FAILURE")
        @test with_rank_failure_abort(() -> 42, context) == 42
        finalize_parallel!(context); finalize_parallel!(context)    # nothing to free; safe twice
    end

    @testset "CartesianLayout" begin
        # the near-square grid: blocks closest to square, the smaller px on a tie
        @test process_grid(CartesianLayout(4, (252, 252))) == (2, 2)
        @test process_grid(CartesianLayout(8, (252, 252))) == (2, 4)          # (2, 4) and (4, 2) tie
        @test process_grid(CartesianLayout(6, (100, 50))) == (3, 2)
        @test process_grid(CartesianLayout(3, (5, 7))) == (1, 3)
        @test process_grid(CartesianLayout(5, (2, 9))) == (1, 5)              # px = 5 > nx is excluded
        @test process_grid(CartesianLayout(1, (1, 1))) == (1, 1)
        @test_throws ArgumentError CartesianLayout(7, (2, 3))                  # more ranks than indices
        @test_throws ArgumentError CartesianLayout(7, (3, 3))                  # 7 = 1 x 7 or 7 x 1, neither fits
        @test_throws ArgumentError CartesianLayout(0, (4, 4))
        @test_throws ArgumentError CartesianLayout(2, (0, 4))
        # x slabs: whole y rows, at least min_columns x indices each
        @test process_grid(CartesianLayout(4, (10, 3); grid = :x_slabs)) == (4, 1)
        @test process_grid(CartesianLayout(4, (8, 3); grid = :x_slabs, min_columns = 2)) == (4, 1)
        @test_throws ArgumentError CartesianLayout(4, (7, 3); grid = :x_slabs, min_columns = 2)
        @test_throws ArgumentError CartesianLayout(4, (10, 3); grid = :x_slabs, min_columns = 0)
        # an explicit grid
        @test process_grid(CartesianLayout(6, (9, 4); grid = (3, 2))) == (3, 2)
        @test_throws ArgumentError CartesianLayout(6, (9, 4); grid = (2, 2))
        @test_throws ArgumentError CartesianLayout(6, (2, 9); grid = (3, 2))
        @test_throws ArgumentError CartesianLayout(6, (9, 4); grid = :rows)
        # uneven splits: the first n % p blocks are one longer; ranks in x-fastest order
        layout = CartesianLayout(6, (11, 5); grid = (3, 2))
        @test [local_ranges(layout, r) for r in 0:5] ==
              [(1:4, 1:3), (5:8, 1:3), (9:11, 1:3), (1:4, 4:5), (5:8, 4:5), (9:11, 4:5)]
        @test coordinates(layout, 4) == (1, 1) && rank_at(layout, (2, 0)) == 2 && local_size(layout, 5) == (3, 2)
        @test_throws ArgumentError coordinates(layout, 6)
        @test_throws ArgumentError rank_at(layout, (3, 0))
        # every index has exactly one owner, and the index maps agree with each other, on many shapes and grids
        for (ranks, shape, grid) in ((1, (3, 4), :auto), (2, (5, 5), :auto), (3, (7, 2), :auto), (4, (9, 6), :auto),
                                     (6, (13, 7), :auto), (12, (20, 9), :auto), (4, (9, 6), :x_slabs), (6, (13, 7), (2, 3)),
                                     (5, (5, 5), (5, 1)), (5, (5, 5), (1, 5)))
            l = CartesianLayout(ranks, shape; grid = grid)
            count = zeros(Int, shape)
            for r in 0:ranks-1
                xs, ys = local_ranges(l, r)
                @test !isempty(xs) && !isempty(ys)
                count[xs, ys] .+= 1
                for lj in eachindex(ys), li in eachindex(xs)
                    g = global_index(l, r, (li, lj))
                    @test owner(l, g) == r && local_index(l, g) == (r, (li, lj))
                end
            end
            @test all(==(1), count)
            # along each axis the blocks differ by at most one index, longer first
            px, py = process_grid(l)
            for (axis, p) in ((1, px), (2, py))
                lengths = [local_size(l, rank_at(l, axis == 1 ? (c, 0) : (0, c)))[axis] for c in 0:p-1]
                @test issorted(lengths; rev = true) && maximum(lengths) - minimum(lengths) <= 1
            end
        end
        @test_throws BoundsError owner(layout, (12, 1))
        @test_throws BoundsError global_index(layout, 2, (4, 1))
        # neighbours: nothing past an open edge, the far side across a periodic one
        open_ = CartesianLayout(6, (9, 4); grid = (3, 2))
        @test neighbour(open_, 0, 1, -1) === nothing && neighbour(open_, 0, 1, 1) == 1 && neighbour(open_, 2, 1, 1) === nothing
        @test neighbour(open_, 1, 2, 1) == 4 && neighbour(open_, 4, 2, 1) === nothing && neighbour(open_, 4, 2, -1) == 1
        ring = CartesianLayout(6, (9, 4); grid = (3, 2), periodic = (true, true))
        @test neighbour(ring, 0, 1, -1) == 2 && neighbour(ring, 2, 1, 1) == 0 && neighbour(ring, 4, 2, 1) == 1
        @test neighbour(CartesianLayout(3, (6, 1); grid = (3, 1), periodic = (false, true)), 1, 2, 1) == 1
        @test_throws ArgumentError neighbour(open_, 0, 3, 1)
        @test_throws ArgumentError neighbour(open_, 0, 1, 2)
        # a layout from a context has the context's rank count
        @test process_grid(CartesianLayout(serial_context(), (4, 4))) == (1, 1)
    end

    @testset "TransferPlan on a serial context" begin
        context = serial_context()
        for (dims, axes) in (((3, 7, 5), (2, 3)), ((7, 5), (1, 2)), ((2, 9, 6, 4), (2, 3)), ((4, 6, 3, 5), (2, 4)))
            plan = TransferPlan(context, CartesianLayout(context, (dims[axes[1]], dims[axes[2]])), Float64, dims; axes = axes)
            @test local_dims(plan) == dims && local_dims(plan, 0) == dims && buffer_length(plan) == 0
            g = rand(dims...); x = zeros(dims)
            @test scatter!(x, g, plan) === x && x == g
            y = rand(dims...); h = zeros(dims)
            @test gather!(h, y, plan) === h && h == y
            @test scatter!(x, g, plan) == g && (@allocated scatter!(x, g, plan)) == 0
        end
        layout = CartesianLayout(context, (5, 4))
        @test_throws ArgumentError TransferPlan(context, layout, Float64, (3, 5, 4); axes = (3, 2))
        @test_throws DimensionMismatch TransferPlan(context, layout, Float64, (3, 4, 5))
        @test_throws ArgumentError TransferPlan(context, layout, Float64, (3, 5, 4); schedule = :fast)
        @test_throws ArgumentError TransferPlan(context, CartesianLayout(2, (5, 4)), Float64, (3, 5, 4))
        plan = TransferPlan(context, layout, Float64, (3, 5, 4))
        @test_throws DimensionMismatch scatter!(zeros(3, 4, 5), rand(3, 5, 4), plan)
        @test_throws DimensionMismatch scatter!(zeros(3, 5, 4), rand(3, 4, 5), plan)
        @test_throws ArgumentError scatter!(zeros(3, 5, 4), rand(Float32, 3, 5, 4), plan)
        @test_throws ArgumentError scatter!(zeros(Float32, 3, 5, 4), rand(3, 5, 4), plan)
        @test_throws ArgumentError gather!(rand(3, 5, 4), zeros(Float32, 3, 5, 4), plan)
        # arguments of the wrong type are refused by the constructor itself (ArgumentError), not by dispatch
        @test_throws ArgumentError TransferPlan(context, layout, Float64, (3, 5, 4); buffer = zeros(Float32, 60))
        @test_throws ArgumentError TransferPlan(context, layout, Float64, [3, 5, 4])
        @test_throws ArgumentError TransferPlan(context, layout, Float64, (3, 5, 4); axes = (2.0, 3.0))
        @test_throws ArgumentError TransferPlan(context, layout, Float64, (3, 5, 4); schedule = "batched")
        @test_throws ArgumentError TransferPlan(context, layout, Float64, (3, 5, 4); threads = 1)
        @test_throws ArgumentError TransferPlan(context, (5, 4), Float64, (3, 5, 4))
        @test local_dims(TransferPlan(context, layout, Float64, (Int32(3), 5, 4); axes = (Int32(2), 3))) == (3, 5, 4)
        # an array beyond an Int is refused; on one rank there are no messages, so no Cint limit
        @test_throws ArgumentError TransferPlan(context, layout, Float64, (2^60, 5, 4))
        @test local_dims(TransferPlan(context, layout, Float64, (2^31, 5, 4))) == (2^31, 5, 4)
        # the digest the ranks compare: deterministic and order-sensitive
        @test DistributedBridge._digest("Float64", 3, 5) == DistributedBridge._digest("Float64", 3, 5)
        @test DistributedBridge._digest(12, 3) != DistributedBridge._digest(1, 23)
        @test DistributedBridge._digest(6, 12) != DistributedBridge._digest(12, 6)
        # each plan reserves its own tag
        a = TransferPlan(context, layout, Float64, (3, 5, 4)); b = TransferPlan(context, layout, Float64, (3, 5, 4))
        @test b.tag == a.tag + 1
    end

    @testset "HaloExchangePlan on a serial context" begin
        context = serial_context()
        g = reshape(collect(1.0:40.0), 2, 5, 4)
        # the padded index i of extent n + 2w reads index f(i - w): clamped (replicate), wrapped (periodic), or zero
        pad(g, w, f) = [let (a, b) = (f(i - w, 5), f(j - w, 4)); a == 0 || b == 0 ? 0.0 : g[k, a, b] end
                        for k in 1:2, i in 1:5+2w, j in 1:4+2w]
        for (periodic, boundary, f) in (((false, false), :replicate, (i, n) -> clamp(i, 1, n)),
                                        ((false, false), :zero, (i, n) -> 1 <= i <= n ? i : 0),
                                        ((true, true), :replicate, (i, n) -> mod1(i, n))), w in (1, 2)
            layout = CartesianLayout(context, (5, 4); periodic = periodic)
            plan = HaloExchangePlan(context, layout, Float64, (2, 5, 4); width = w, boundary = boundary)
            @test local_dims(plan) == (2, 5, 4) && padded_dims(plan) == (2, 5 + 2w, 4 + 2w)
            p = fill(-1.0, padded_dims(plan))
            @test exchange_halos!(p, g, plan) === p && p == pad(g, w, f)
            # the adjoint: the dot-product identity, and each value's cotangent the sum over the padded indices that read it
            y = rand(padded_dims(plan)...); x = zeros(2, 5, 4)
            @test exchange_halos_adjoint!(x, copy(y), plan) === x
            @test sum(p .* y) ≈ sum(g .* x)
            e = zeros(2, 5, 4); e[2, 1, 1] = 1.0
            @test x[2, 1, 1] ≈ sum(pad(e, w, f) .* y)
            q = copy(y)
            @test (@allocated exchange_halos!(p, g, plan)) == 0 && (@allocated exchange_halos_adjoint!(x, q, plan)) == 0
        end
        # a halo along one axis only
        plan = HaloExchangePlan(context, CartesianLayout(context, (5, 4)), Float64, (2, 5, 4); width = (2, 0))
        p = zeros(padded_dims(plan)); exchange_halos!(p, g, plan)
        @test padded_dims(plan) == (2, 9, 4) && p[:, 1, :] == g[:, 1, :] && p[:, 9, :] == g[:, 5, :] && p[:, 3:7, :] == g
        layout = CartesianLayout(context, (5, 4))
        @test_throws ArgumentError HaloExchangePlan(context, layout, Float64, (2, 5, 4); width = 5)
        @test_throws ArgumentError HaloExchangePlan(context, layout, Float64, (2, 5, 4); width = -1)
        @test_throws ArgumentError HaloExchangePlan(context, layout, Float64, (2, 5, 4); boundary = :periodic)
        @test_throws ArgumentError HaloExchangePlan(context, layout, Float64, (2, 5, 4); width = 1.0)
        @test_throws ArgumentError HaloExchangePlan(context, layout, Float64, (2, 5, 4); boundary = "zero")
        @test_throws DimensionMismatch HaloExchangePlan(context, layout, Float64, (2, 4, 5))
        @test_throws ArgumentError HaloExchangePlan(context, (5, 4), Float64, (2, 5, 4))
        plan = HaloExchangePlan(context, layout, Float64, (2, 5, 4))
        @test_throws DimensionMismatch exchange_halos!(zeros(2, 7, 5), g, plan)
        @test_throws DimensionMismatch exchange_halos_adjoint!(zeros(2, 5, 3), zeros(2, 7, 6), plan)
        @test_throws ArgumentError exchange_halos!(zeros(Float32, 2, 7, 6), g, plan)
        # one rank without periodic axes sends nothing: no buffers, and no Cint limit
        @test isempty(plan.send) && local_dims(HaloExchangePlan(context, layout, Float64, (2^31, 5, 4))) == (2^31, 5, 4)
        @test HaloExchangePlan(context, layout, Float64, (2, 5, 4)).tag == plan.tag + 2
        # a serial plan creates no MPI datatype (MPI may not be initialized; Float16 has none until it is), also when it
        # copies to itself along periodic axes, and takes one tag
        for periodic in ((false, false), (true, true))
            h = HaloExchangePlan(context, CartesianLayout(context, (4, 4); periodic = periodic), Float16, (4, 4))
            @test h.datatype == DistributedBridge.MPI.DATATYPE_NULL
            p = zeros(Float16, padded_dims(h)); v = Float16.(reshape(1:16, 4, 4))
            @test exchange_halos!(p, v, h)[2:5, 2:5] == v && p[1, 2:5] == (periodic[1] ? v[4, :] : v[1, :])
        end
    end

    @testset "IrregularExchangePlan, PieceTransferPlan and SegmentReducePlan on a serial context" begin
        context = serial_context()
        # vectors of integers digest element by element, apart from the values around them
        @test DistributedBridge._digest([1, 2], 3) != DistributedBridge._digest([1], 2, 3)
        @test DistributedBridge._digest(12, 3) == DistributedBridge._digest(12, 3)
        plan = IrregularExchangePlan(context, Float64, [3], [3])
        @test plan.datatype == DistributedBridge.MPI.DATATYPE_NULL       # no messages: no MPI needed
        send_buffer(plan, 0) .= [1.0, 2.0, 3.0]
        @test exchange!(plan) === plan && receive_buffer(plan, 0) == [1.0, 2.0, 3.0]
        receive_buffer(plan, 0) .= [4.0, 5.0, 6.0]
        @test exchange_adjoint!(plan) === plan && send_buffer(plan, 0) == [4.0, 5.0, 6.0]
        @test (@allocated exchange!(plan)) == 0
        @test_throws ArgumentError send_buffer(plan, 1)
        @test_throws DimensionMismatch IrregularExchangePlan(context, Float64, [3], [2])
        @test_throws DimensionMismatch IrregularExchangePlan(context, Float64, [3, 1], [3, 1])
        @test_throws ArgumentError IrregularExchangePlan(context, Float64, [-1], [-1])
        @test_throws ArgumentError IrregularExchangePlan(context, Float64, (3,), (3,))
        @test_throws ArgumentError IrregularExchangePlan(context, Vector{Float64}, [3], [3])
        # pieces on one rank: the root owns them all, nothing moves
        pieces = PieceTransferPlan(context, Float16, [2, 0, 5], [0:0, 0:0, 0:0])
        @test local_pieces(pieces) == [1, 2, 3] && isempty(pieces.buffer) && pieces.datatype == DistributedBridge.MPI.DATATYPE_NULL
        @test send_pieces!(pieces, [Float16[1, 2], Float16[], Float16[1, 2, 3, 4, 5]]) === nothing
        @test_throws ArgumentError receive_piece!(pieces, 1)              # the root of a scatter receives nothing
        @test_throws ArgumentError send_piece!(pieces, 1, Float16[1, 2])  # nor sends a piece it alone owns
        @test_throws ArgumentError send_pieces!(pieces, Any[Float16[1, 2]])   # buffers in a Vector{Vector{T}}
        @test_throws ArgumentError PieceTransferPlan(context, Float64, [1], [0:1])
        @test_throws ArgumentError PieceTransferPlan(context, Float64, [1], [0:0]; direction = :both)
        @test_throws DimensionMismatch PieceTransferPlan(context, Float64, [1, 2], [0:0])
        @test_throws ArgumentError PieceTransferPlan(context, Float64, [1], [0:0]; buffer = zeros(Float32, 4))
        # the segments summed on one rank: the contributions in the caller's order
        segments = SegmentReducePlan(context, Float64, [2, 3], [0:0, 0:0])
        @test reduce_segments(segments) == [1, 2] && local_pieces(segments) == [1, 2]
        @test (@allocated local_pieces(segments)) == 0
        for round in 1:2, s in reduce_segments(segments)
            a = segment_accumulator!(segments, s)
            @test a == zeros(length(a))
            a .+= s; a .+= 0.5
            @test ordered_segment_reduce!(segments, s) == fill(s + 0.5, length(a))
        end
        @test_throws ArgumentError ordered_segment_reduce!(segments, 1)    # the accumulator comes first
        @test_throws ArgumentError segment_accumulator!(segments, 2)       # out of order
        @test_throws ArgumentError SegmentReducePlan(context, Float64, [1, 1], [0:0, 0:-1])
        # a bits type without zero, and a direction that == cannot compare, are refused as arguments
        @test_throws ArgumentError SegmentReducePlan(context, Tuple{Int,Int}, [1], [0:0])
        @test_throws ArgumentError PieceTransferPlan(context, Float64, [1], [0:0]; direction = missing)
        # the tags: one per plan
        a = IrregularExchangePlan(context, Float64, [1], [1]); b = PieceTransferPlan(context, Float64, [1], [0:0])
        c = SegmentReducePlan(context, Float64, [1], [0:0])
        @test b.tag == a.tag + 1 && c.tag == b.tag + 1
    end

    @testset "worker protocol frames" begin
        D = DistributedBridge
        io = IOBuffer()
        D._put_head(io, D._REQUEST, D._REUSE_INPUTS, 42, "scale",
                    (factor = Float64(Float32(1e-7)), n = -3, flag = true, name = "é"),
                    ((:x, Float32, (2, 3)), (:empty, Int64, (0, 4))))
        write(io, Float32[1 2 3; 4 5 6])                   # the payload, column-major
        seekstart(io)
        frame = D._read_frame(io)
        @test (frame.kind, frame.flags, frame.id, frame.name, frame.version) == (D._REQUEST, D._REUSE_INPUTS, 42, "scale", 1)
        @test frame.metadata == Dict("factor" => Float64(Float32(1e-7)), "n" => -3, "flag" => true, "name" => "é")
        @test frame.arrays == [(:x, Float32, [2, 3]), (:empty, Int64, [0, 4])]
        @test reinterpret(Float32, read(io, 24)) == Float32[1, 4, 2, 5, 3, 6]
        # the announced contracts
        arrays = D._parse_arrays("a:float32:2:axis=2:reusable,d:int64:1:optional")
        @test [(a.name, a.eltype, a.ndims, a.axis, a.reusable, a.optional) for a in arrays] ==
              [(:a, Float32, 2, 2, true, false), (:d, Int64, 1, 0, false, true)]
        @test isempty(D._parse_arrays(""))
        @test_throws ArgumentError D._parse_arrays("a:complex64:1")
        @test_throws ArgumentError D._parse_arrays("a:float32:1:sideways")
        # not a frame, a byte length that disagrees with the dimensions, metadata of another type
        @test_throws ArgumentError D._read_frame(IOBuffer(vcat(Vector{UInt8}("XXXX"), zeros(UInt8, 20))))
        bad = take!(D._put_head(IOBuffer(), D._REQUEST, 0x00, 1, "x", NamedTuple(), ((:v, Float64, (2,)),)))
        bad[end-7:end] .= reinterpret(UInt8, [htol(UInt64(15))])
        @test_throws ArgumentError D._read_frame(IOBuffer(bad))
        @test_throws ArgumentError D._put_head(IOBuffer(), D._REQUEST, 0x00, 1, "x", (v = [1],), ())
        @test sprint(showerror, WorkerError("refused", "no", false)) == "worker refused the request (refused): no"
        # no worker to connect to: the client gives up after its timeout
        @test_throws ErrorException connect_worker("127.0.0.1", 0; token = "t", timeout = 0.5,
                                                   port_file = tempname())
    end

    @testset "root_execute on a serial context" begin
        # no other rank: the function runs, its result and its exception pass through, no event is reported
        seen = Symbol[]
        @test root_execute(() -> 5, serial_context(); events = (kind, name; data...) -> push!(seen, kind)) == 5
        @test isempty(seen)
        @test_throws ErrorException root_execute(() -> error("failed"), serial_context())
        # an IP address (v4 or v6) is used as it is, without the resolver (made to fail here); a name goes to it
        @eval DistributedBridge _lookup(host) = error("the resolver was called for $host")
        resolve(host) = Base.invokelatest(DistributedBridge._resolve, host, Inf)
        @test resolve("127.0.0.1") == DistributedBridge.Sockets.ip"127.0.0.1"
        @test resolve("::1") == DistributedBridge.Sockets.ip"::1"
        @test_throws ErrorException resolve("localhost")
        @eval DistributedBridge _lookup(host) = Sockets.getaddrinfo(host)       # the library's definition again
    end

    @testset "MPI test harness" begin
        include("mpi/harness.jl")
        # a command that ends, one that fails and one that never ends; the last must be killed and reported
        @test first(run_bounded(`$(Base.julia_cmd()) --startup-file=no -e 'print("done")'`; timeout = 120)) == :ok
        @test first(run_bounded(`$(Base.julia_cmd()) --startup-file=no -e 'exit(3)'`; timeout = 120)) == :failed
        started = time()
        status, output = run_bounded(`$(Base.julia_cmd()) --startup-file=no -e 'sleep(3600)'`; timeout = 5)
        @test status == :timeout
        @test time() - started < 60
        # a command that ignores SIGTERM and prints a failure marker still times out (SIGKILL ends it)
        status, output = run_bounded(`sh -c 'trap "" TERM; echo FAILURE_INJECTED; sleep 3600'`; timeout = 3)
        @test status == :timeout
        # exit statuses 124 and 137 (those of GNU timeout), and a SIGKILL, before the limit: failures, not timeouts (a
        # deadlock case must not pass because its worker was killed by something else)
        for script in ("kill -9 \$\$", "exit 137", "exit 124")
            @test first(run_bounded(`sh -c $script`; timeout = 60)) == :failed
        end
        # an external SIGTERM before the limit, to the command or to its whole group, is a failure, even after the
        # command printed what a deadlock case expects
        for target in ("\$\$", "0")         # the command's own process, its whole group
            script = "echo STALL_REACHED; sleep 0.1; kill -TERM $target; sleep 30"
            @test first(run_bounded(`sh -c $script`; timeout = 60)) == :failed
        end
        # a timeout is recognised whatever the command printed last (here a line without its newline)
        @test first(run_bounded(`sh -c 'printf partial; sleep 30'`; timeout = 1)) == :timeout
        # a command that ends shortly before the limit is not a timeout, however late the supervisor looks: the wrapper
        # run directly, its end observed only well after the limit
        for script in ("sleep 0.2", "sleep 0.2; exit 1")
            expiry = tempname()
            lifetime = Pipe()
            Base.link_pipe!(lifetime; reader_supports_async = false, writer_supports_async = true)
            wrapper = run(pipeline(Cmd(`bash -c $_WATCHDOG _ $expiry 0.5 sh -c $script`; detach = true);
                                   stdin = lifetime.out, stdout = devnull, stderr = devnull); wait = false)
            group = getpid(wrapper)
            close(lifetime.out)
            sleep(1.5)
            @test process_exited(wrapper) && wrapper.exitcode == (endswith(script, "exit 1") ? 1 : 0)
            @test !isfile(expiry)
            run(pipeline(ignorestatus(`kill -s KILL -- -$group`); stderr = devnull)); close(lifetime.in)
            rm(expiry * ".claim"; force = true, recursive = true)
        end
        # a fractional limit is kept, and is reported as a timeout
        started = time()
        @test first(run_bounded(`sleep 30`; timeout = 1.5)) == :timeout
        @test time() - started < 20
        # a command that waits for all of its child processes (waitpid(-1) until none is left) is not kept waiting by
        # the harness's own processes
        if Sys.which("python3") !== nothing
            drain = "import os, subprocess\nsubprocess.Popen(['sleep', '1'])\nwhile True:\n    try:\n        os.wait()\n" *
                    "    except ChildProcessError:\n        break\n"
            started = time()
            @test first(run_bounded(`python3 -c $drain`; timeout = 60)) == :ok
            @test time() - started < 20
        end
        # a launcher that exits while a child it left behind keeps the output open must not block the harness
        started = time()
        status, output = run_bounded(`sh -c 'sleep 3600 & echo launched'`; timeout = 120)
        @test status == :ok
        @test time() - started < 60
        if Sys.which("python3") !== nothing
            # a supervisor killed outright (as by a part timeout): its case's processes are gone within a bounded time
            mktempdir() do directory
                pidfile = joinpath(directory, "worker.pid")
                script = joinpath(directory, "supervisor.jl")
                write(script, """
                    include($(repr(joinpath(@__DIR__, "mpi", "harness.jl"))))
                    run_bounded(`sh -c "echo \\\$\\\$ > $pidfile; exec sleep 3600"`; timeout = 600)
                    """)
                # the supervisor's parent never reaps it, so once killed it stays a zombie, which a check of its pid
                # would take for alive
                parent_pid = joinpath(directory, "supervisor.pid")
                keeper = "import subprocess, sys, time\np = subprocess.Popen(sys.argv[2:])\n" *
                         "open(sys.argv[1], 'w').write(str(p.pid))\ntime.sleep(600)\n"
                parent = run(`python3 -c $keeper $parent_pid $(Base.julia_cmd()) --startup-file=no $script`; wait = false)
                @test timedwait(() -> isfile(pidfile) && !isempty(strip(read(pidfile, String))), 120) === :ok
                worker = parse(Int, strip(read(pidfile, String)))
                supervisor = parse(Int, strip(read(parent_pid, String)))
                run(`kill -9 $supervisor`)
                gone() = !success(pipeline(`kill -0 $worker`; stderr = devnull))
                @test timedwait(gone, 30) === :ok
                kill(parent, Base.SIGKILL); wait(parent)
            end
        end
    end
end
