# Two-dimensional Cartesian decompositions of an (nx, ny) index space over the ranks of a context, and the maps between
# global indices, ranks and local indices.

"""
    CartesianLayout(context, (nx, ny); grid = :auto, min_columns = 1, periodic = (false, false))
    CartesianLayout(nranks, (nx, ny); ...)

An (nx, ny) index space split over a `px × py` grid of ranks. Rank `r` has grid coordinates `(r % px, r ÷ px)` (x
fastest) and owns a contiguous block of x and of y indices. Each axis is split as evenly as possible: of `n` indices over
`p` ranks, the first `n % p` get one more than the others, and every rank owns at least one index along each axis.

`grid`:
- `:auto` — among the grids with `px * py = nranks`, `px ≤ nx` and `py ≤ ny`, the one whose blocks are closest to
  square (smallest `|log((nx/px) / (ny/py))|`; on a tie, the smaller `px`).
- `:x_slabs` — `(nranks, 1)`: every rank owns whole y rows of a contiguous x range, and at least `min_columns` x
  indices (`nx ÷ nranks ≥ min_columns`).
- `(px, py)` — that grid; `px * py` must equal the number of ranks.

`periodic` says, per axis, whether the first and last ranks along it are neighbours (see [`neighbour`](@ref)). It does
not change the split.

A layout describes indices only; it holds no communicator and no data, so every rank can ask about every other rank.
"""
struct CartesianLayout
    shape::NTuple{2,Int}
    grid::NTuple{2,Int}
    periodic::NTuple{2,Bool}
end

function CartesianLayout(nranks::Integer, shape::NTuple{2,Integer}; grid = :auto, min_columns::Integer = 1,
                         periodic::NTuple{2,Bool} = (false, false))
    nranks > 0 || throw(ArgumentError("the number of ranks must be positive"))
    nx, ny = Int.(shape)
    nx > 0 && ny > 0 || throw(ArgumentError("the index space ($nx, $ny) must be non-empty"))
    chosen = if grid === :auto
        _square_grid(Int(nranks), nx, ny)
    elseif grid === :x_slabs
        min_columns >= 1 || throw(ArgumentError("min_columns must be positive"))
        nx ÷ nranks >= min_columns || throw(ArgumentError(
            "x_slabs: $nx x indices over $nranks ranks leave fewer than $min_columns on some rank"))
        (Int(nranks), 1)
    elseif grid isa NTuple{2,Integer}
        px, py = Int.(grid)
        px > 0 && py > 0 && px * py == nranks ||
            throw(ArgumentError("grid ($px, $py) does not have $nranks ranks"))
        px <= nx && py <= ny || throw(ArgumentError("grid ($px, $py) leaves a rank without indices of ($nx, $ny)"))
        (px, py)
    else
        throw(ArgumentError("grid must be :auto, :x_slabs or (px, py)"))
    end
    return CartesianLayout((nx, ny), chosen, periodic)
end

CartesianLayout(context::Context, shape::NTuple{2,Integer}; kwargs...) = CartesianLayout(nranks(context), shape; kwargs...)

function _square_grid(nranks::Int, nx::Int, ny::Int)
    nx * ny >= nranks || throw(ArgumentError("more ranks ($nranks) than indices ($nx × $ny)"))
    candidates = NTuple{2,Int}[]
    for px in 1:nranks
        nranks % px == 0 || continue
        py = nranks ÷ px
        px <= nx && py <= ny && push!(candidates, (px, py))
    end
    isempty(candidates) && throw(ArgumentError("no grid of $nranks ranks gives every rank indices of ($nx, $ny)"))
    return argmin(g -> abs(log((nx / g[1]) / (ny / g[2]))), candidates)
end

# the block of `index` (0-based) of `parts` blocks of 1:n
function _block(n::Int, index::Int, parts::Int)
    q, r = divrem(n, parts)
    first = index * q + min(index, r) + 1
    return first:(first + q + (index < r) - 1)
end

# the block (0-based) that holds i of 1:n split into `parts`
function _block_of(n::Int, i::Int, parts::Int)
    q, r = divrem(n, parts)
    return i <= r * (q + 1) ? (i - 1) ÷ (q + 1) : r + (i - 1 - r * (q + 1)) ÷ q
end

"""The global (nx, ny)."""
global_size(layout::CartesianLayout) = layout.shape
"""The grid of ranks (px, py)."""
process_grid(layout::CartesianLayout) = layout.grid
"""The number of ranks."""
nranks(layout::CartesianLayout) = prod(layout.grid)

_check_rank(layout::CartesianLayout, r) = 0 <= r < nranks(layout) ||
    throw(ArgumentError("rank $r is outside the layout's $(nranks(layout)) ranks"))

"""
    coordinates(layout, rank) -> (cx, cy)

The grid coordinates (0-based) of `rank`: `(rank % px, rank ÷ px)`.
"""
coordinates(layout::CartesianLayout, r::Integer) = (_check_rank(layout, r); (r % layout.grid[1], r ÷ layout.grid[1]))

"""
    rank_at(layout, (cx, cy)) -> rank

The rank at grid coordinates `(cx, cy)` (0-based).
"""
function rank_at(layout::CartesianLayout, coords::NTuple{2,Integer})
    cx, cy = coords
    0 <= cx < layout.grid[1] && 0 <= cy < layout.grid[2] ||
        throw(ArgumentError("coordinates ($cx, $cy) are outside the grid $(layout.grid)"))
    return cx + layout.grid[1] * cy
end

"""
    local_ranges(layout, rank) -> (xrange, yrange)

The global x and y indices `rank` owns.
"""
function local_ranges(layout::CartesianLayout, r::Integer)
    cx, cy = coordinates(layout, r)
    return (_block(layout.shape[1], cx, layout.grid[1]), _block(layout.shape[2], cy, layout.grid[2]))
end

"""
    local_size(layout, rank) -> (lx, ly)

The number of x and y indices `rank` owns.
"""
local_size(layout::CartesianLayout, r::Integer) = length.(local_ranges(layout, r))

"""
    owner(layout, (i, j)) -> rank

The rank that owns global index `(i, j)`.
"""
function owner(layout::CartesianLayout, index::NTuple{2,Integer})
    i, j = index
    1 <= i <= layout.shape[1] && 1 <= j <= layout.shape[2] ||
        throw(BoundsError("global index ($i, $j) is outside $(layout.shape)"))
    return rank_at(layout, (_block_of(layout.shape[1], Int(i), layout.grid[1]),
                            _block_of(layout.shape[2], Int(j), layout.grid[2])))
end

"""
    global_index(layout, rank, (li, lj)) -> (i, j)

The global index of local index `(li, lj)` (1-based) of `rank`.
"""
function global_index(layout::CartesianLayout, r::Integer, index::NTuple{2,Integer})
    xs, ys = local_ranges(layout, r)
    li, lj = index
    1 <= li <= length(xs) && 1 <= lj <= length(ys) ||
        throw(BoundsError("local index ($li, $lj) is outside rank $r's $(length(xs)) × $(length(ys))"))
    return (xs[li], ys[lj])
end

"""
    local_index(layout, (i, j)) -> (rank, (li, lj))

The rank that owns global index `(i, j)` and the local index (1-based) there.
"""
function local_index(layout::CartesianLayout, index::NTuple{2,Integer})
    r = owner(layout, index)
    xs, ys = local_ranges(layout, r)
    return r, (index[1] - first(xs) + 1, index[2] - first(ys) + 1)
end

"""
    neighbour(layout, rank, axis, step) -> rank or nothing

The rank `step` (±1) grid positions from `rank` along `axis` (1: x, 2: y): across the edge of the grid when that axis is
periodic, `nothing` past an open edge.
"""
function neighbour(layout::CartesianLayout, r::Integer, axis::Integer, step::Integer)
    axis in (1, 2) || throw(ArgumentError("axis must be 1 (x) or 2 (y)"))
    step in (-1, 1) || throw(ArgumentError("step must be -1 or 1"))
    c = collect(coordinates(layout, r))
    p = layout.grid[axis]
    c[axis] += step
    if !(0 <= c[axis] < p)
        layout.periodic[axis] || return nothing
        c[axis] = mod(c[axis], p)
    end
    return rank_at(layout, (c[1], c[2]))
end
