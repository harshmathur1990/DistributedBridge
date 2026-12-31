# HaloExchangePlan on every rank of COMM_WORLD: the padded block against the serial reference (each padded index read
# from the global array, clamped at a :replicate edge, wrapped along a periodic axis, zero at a :zero edge), for widths
# 0-3 along each axis, the decomposed axes at the end and inside the array, uneven blocks, grids with one rank along an
# axis (a rank its own neighbour when that axis is periodic) and two (the same neighbour on both sides), Float64 and
# Int32; the adjoint against the serial transpose (every rank's padded cotangent summed onto the global indices it was
# read from) and the dot-product identity <exchange(x), y> = <x, adjoint(y)>; no allocation in an execution after a
# warm-up; and creations refused on every rank together: a width beyond the smallest block, an argument refused on one
# rank, another width or boundary on one rank.
using DistributedBridge
using Random

context = initialize_parallel()
r, n = rank(context), nranks(context)
n == parse(Int, ARGS[1]) || error("started on $n ranks, not $(ARGS[1])")
check(condition, what) = condition || error("rank $r: $what")
all_objects(x) = broadcast_object(gather_object(x, context), context)   # every rank's x, on every rank
forward_allocations(p, x, plan) = @allocated exchange_halos!(p, x, plan)
adjoint_allocations(x, p, plan) = @allocated exchange_halos_adjoint!(x, p, plan)

# the global index a padded index i (1-based, of extent l + 2w around the block starting at global index s) reads
# along an axis of n indices, or 0 for a zero
function source_index(i, s, w, n, periodic, boundary)
    g = s + i - 1 - w
    1 <= g <= n && return g
    periodic && return mod1(g, n)
    return boundary === :replicate ? clamp(g, 1, n) : 0
end

# for each padded index of rank q, the global (i, j) it reads (0 for a zero)
function sources(plan, q)
    xs, ys = local_ranges(plan.layout, q); wx, wy = plan.width
    nx, ny = global_size(plan.layout); px, py = plan.layout.periodic
    ix = [source_index(i, first(xs), wx, nx, px, plan.boundary) for i in 1:length(xs)+2wx]
    iy = [source_index(j, first(ys), wy, ny, py, plan.boundary) for j in 1:length(ys)+2wy]
    return ix, iy
end

function padded_reference(g, plan, q)
    ix, iy = sources(plan, q); ax, ay = plan.axes
    out = zeros(eltype(g), ntuple(d -> d == ax ? length(ix) : d == ay ? length(iy) : size(g, d), ndims(g)))
    for (j, gj) in enumerate(iy), (i, gi) in enumerate(ix)
        (gi == 0 || gj == 0) && continue
        out[ntuple(d -> d == ax ? (i:i) : d == ay ? (j:j) : Colon(), ndims(g))...] .=
            g[ntuple(d -> d == ax ? (gi:gi) : d == ay ? (gj:gj) : Colon(), ndims(g))...]
    end
    return out
end

# the transpose: every rank's padded cotangent added onto the global indices it was read from, then rank q's block
function adjoint_reference(padded_bars, plan, dims, q)
    ax, ay = plan.axes
    total = zeros(Float64, dims)
    for (p, ybar) in enumerate(padded_bars)
        ix, iy = sources(plan, p - 1)
        for (j, gj) in enumerate(iy), (i, gi) in enumerate(ix)
            (gi == 0 || gj == 0) && continue
            total[ntuple(d -> d == ax ? (gi:gi) : d == ay ? (gj:gj) : Colon(), length(dims))...] .+=
                ybar[ntuple(d -> d == ax ? (i:i) : d == ay ? (j:j) : Colon(), length(dims))...]
        end
    end
    xs, ys = local_ranges(plan.layout, q)
    return total[ntuple(d -> d == ax ? xs : d == ay ? ys : Colon(), length(dims))...]
end

cases = 0
grids = n == 1 ? [:auto] : n == 4 ? [:auto, (4, 1), (1, 4)] : [:auto, (1, n)]
for (dims, axes) in (((3, 9, 8), (2, 3)), ((9, 8), (1, 2)), ((2, 9, 3, 8), (2, 4)), ((9, 2, 8, 2), (1, 3))),
        grid in grids, periodic in ((false, false), (true, false), (true, true)),
        width in (1, 2, (3, 0), (0, 2), (2, 3)), boundary in (:replicate, :zero), T in (Float64, Int32)
    T === Int32 && (boundary === :zero || width != 1) && continue        # Int32: one case per layout is enough
    layout = CartesianLayout(context, (dims[axes[1]], dims[axes[2]]); grid = grid, periodic = periodic)
    w = width isa Integer ? (width, width) : width
    minimum(minimum(local_size(layout, q)[k] for q in 0:n-1) - w[k] for k in 1:2) < 0 && continue
    plan = HaloExchangePlan(context, layout, T, dims; axes = axes, width = width, boundary = boundary)
    label = "dims $dims axes $axes grid $(process_grid(layout)) periodic $periodic width $width $boundary $T"
    g = T <: Integer ? T.(rand(MersenneTwister(1), -1000:1000, dims)) : rand(MersenneTwister(1), T, dims)
    xs, ys = local_ranges(layout, r)
    x = g[ntuple(d -> d == axes[1] ? xs : d == axes[2] ? ys : Colon(), length(dims))...]
    p = fill(T(-7), padded_dims(plan))
    exchange_halos!(p, x, plan)
    check(p == padded_reference(g, plan, r), "forward: wrong padded block ($label)")
    # the adjoint, against the serial transpose and in the dot-product identity
    ybar = T <: Integer ? T.(rand(MersenneTwister(100 + r), -1000:1000, padded_dims(plan))) :
                          rand(MersenneTwister(100 + r), T, padded_dims(plan))
    xbar = zeros(T, local_dims(plan))
    work = copy(ybar)
    exchange_halos_adjoint!(xbar, work, plan)
    reference = adjoint_reference(all_objects(ybar), plan, dims, r)
    check(isapprox(Float64.(xbar), reference; rtol = 1e-12), "adjoint: wrong cotangent ($label)")
    lhs = global_sum(sum(Float64.(p) .* Float64.(ybar)), context)
    rhs = global_sum(sum(Float64.(x) .* Float64.(xbar)), context)
    check(isapprox(lhs, rhs; rtol = 1e-12), "dot-product identity: $lhs vs $rhs ($label)")
    # no allocation once warmed up
    work .= ybar
    a = forward_allocations(p, x, plan); b = adjoint_allocations(xbar, work, plan)
    check(a == 0 && b == 0, "an execution allocated $a (forward) and $b (adjoint) bytes ($label)")
    global cases += 1
end

# every rank refuses together, and none is left waiting in a later collective of the constructor
function refused(f, kind)
    try
        f(); return false
    catch exception
        exception isa kind || rethrow()
        return true
    end
end
layout = CartesianLayout(context, (9, 8))
smallest = minimum(minimum(local_size(layout, q)) for q in 0:n-1)
check(refused(() -> HaloExchangePlan(context, layout, Float64, (3, 9, 8); width = smallest + 1), ArgumentError),
      "a width beyond the smallest block")
last_ = r == n - 1
for (label, make) in (("dims as a Vector", () -> HaloExchangePlan(context, layout, Float64, last_ ? [3, 9, 8] : (3, 9, 8))),
                      ("a width of floats", () -> HaloExchangePlan(context, layout, Float64, (3, 9, 8); width = last_ ? 1.0 : 1)),
                      ("a String boundary", () -> HaloExchangePlan(context, layout, Float64, (3, 9, 8); boundary = last_ ? "zero" : :zero)),
                      ("an unknown boundary", () -> HaloExchangePlan(context, layout, Float64, (3, 9, 8); boundary = last_ ? :mirror : :zero)),
                      ("a negative width", () -> HaloExchangePlan(context, layout, Float64, (3, 9, 8); width = last_ ? (1, -1) : 1)),
                      ("a layout of another size", () -> HaloExchangePlan(context, layout, Float64, last_ ? (3, 8, 9) : (3, 9, 8))))
    check(refused(make, label == "a layout of another size" ? DimensionMismatch : ArgumentError), "$label on the last rank")
end
# the same arguments but another width or boundary on rank 0: the digests differ, every creation fails
check(refused(() -> HaloExchangePlan(context, layout, Float64, (3, 9, 8); width = r == 0 ? 2 : 1), ArgumentError) == (n > 1),
      "another width on rank 0")
check(refused(() -> HaloExchangePlan(context, layout, Float64, (3, 9, 8); boundary = r == 0 ? :zero : :replicate),
              ArgumentError) == (n > 1), "another boundary on rank 0")
# the failed creations took no tag: a plan created now works, next to a TransferPlan of the same context
halo = HaloExchangePlan(context, layout, Float64, (3, 9, 8))
transfer = TransferPlan(context, layout, Float64, (3, 9, 8))
g = reshape(collect(1.0:216.0), 3, 9, 8)
x = zeros(local_dims(halo)); scatter!(x, isroot(context) ? g : nothing, transfer)
p = zeros(padded_dims(halo)); exchange_halos!(p, x, halo)
check(p == padded_reference(g, halo, r), "a plan created after the refused ones")
# strips beyond an MPI message's Cint count are refused on more than one rank (on one, without neighbours, the plan
# needs no buffers)
check(refused(() -> HaloExchangePlan(context, layout, Float64, (2^31, 9, 8)), ArgumentError) == (n > 1), "a strip beyond Cint")
# a halo along an axis without neighbours (y of an (n, 1) grid, open) and no halo along the one with neighbours: no
# stage sends, so no buffers, no datatype and no Cint limit, however large the strips; the exchange only replicates
let open_y = CartesianLayout(context, (2n, 8); grid = (n, 1))
    big = HaloExchangePlan(context, open_y, Float64, (2^31, 2n, 8); width = (0, 2))
    check(isempty(big.send) && all(isempty, big.receive), "buffers for stages that send nothing")
    small = HaloExchangePlan(context, open_y, Float64, (3, 2n, 8); width = (0, 2))
    check(isempty(small.send) && small.datatype == DistributedBridge.MPI.DATATYPE_NULL, "a datatype without messages")
    v = rand(local_dims(small)...); p = zeros(padded_dims(small))
    exchange_halos!(p, v, small)
    check(p[:, :, 3:10] == v && p[:, :, 1] == v[:, :, 1] && p[:, :, 12] == v[:, :, 8], "a halo without neighbours")
end
finalize_parallel!(context)
r == 0 && (println("HALOS_OK ranks=$n cases=$cases"); flush(stdout))
