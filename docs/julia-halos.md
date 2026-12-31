# Julia: halo exchange plans

A `HaloExchangePlan` pads each rank's block of a `CartesianLayout` with its neighbours' edge values (`exchange_halos!`)
and sums the cotangent of a padded block back onto the ranks the values came from (`exchange_halos_adjoint!`), for
stencils and convolutions across rank boundaries and their transposes. It is built once and executed many times
without allocating.

```julia
layout = CartesianLayout(context, (nx, ny))
halo = HaloExchangePlan(context, layout, Float64, (n, nx, ny); axes = (2, 3), width = 2)
padded = zeros(padded_dims(halo))                    # (n, lx + 4, ly + 4) on this rank
exchange_halos!(padded, values, halo)                # values: (n, lx, ly), this rank's block
exchange_halos_adjoint!(values_bar, padded_bar, halo)   # padded_bar is used as workspace
```

## The array

`dims` and `axes = (ax, ay)` are those of a [`TransferPlan`](julia-transfers.md): the global size and the two
dimensions the layout decomposes (by default the last two). Rank `r`'s block has size `local_dims(plan, r)`; its padded
block, `padded_dims(plan)`, has `2wx` more indices along `ax` and `2wy` along `ay`, for `width = (wx, wy)` (one integer:
both). A width of 0 leaves that dimension unpadded, a halo along one dimension only. Every rank must own at least `wx`
x and `wy` y indices: a halo's values come from the next rank only.

## Forward

Two stages, as FFNOML's halos had them. The x stage fills the `wx` columns on each side of the block's own rows from the
x neighbours; the y stage then fills the `wy` rows on each side across the whole padded x extent, x halos included, so
the corners come from the diagonal neighbours through the y stage. A neighbour is `neighbour(layout, r, axis, ±1)`:
across the edge of the grid along an axis the layout makes periodic (with one rank along that axis, the rank is its own
neighbour and copies without MPI; with two, the same rank is the neighbour on both sides), none past an open edge, where
`boundary` fills the halo:

| `boundary` | An open-edge halo | Its adjoint |
|---|---|---|
| `:replicate` (default) | every column (row) a copy of the block's edge column (row) | the halo's sum added to the edge |
| `:zero` | zeros | dropped |

## Adjoint

`exchange_halos_adjoint!(values_bar, padded_bar, plan)` is the transpose, in reverse order: the y stage first, then the
x stage. Each halo's cotangent goes back to the rank its values came from and is added to the columns (rows) they were
copied from; at an open edge the boundary's adjoint applies. `padded_bar` is workspace: the halos' cotangents are summed
into its centre, which is then copied to `values_bar`. Summed over the ranks, `⟨exchange_halos(x), y⟩` equals
`⟨x, exchange_halos_adjoint(y)⟩`; the tests check this identity, and the cotangent against the serial transpose.

## Messages

Each stage is two blocking send-receives per rank, one per direction: a rank sends its edge strip to one neighbour and
receives the other neighbour's, then the other way. A strip sent to another rank is one MPI message, so it may hold at
most `typemax(Cint)` elements; larger strips are refused at creation (a strip a rank copies to itself, or a stage
without halo or neighbours, has no such limit). The plan holds one send and two receive buffers of the largest strip
among the stages that have a halo and a neighbour (none when no stage has both), and an MPI datatype only when it
sends to other ranks: a plan on a serial context needs no MPI at all.

Creating a plan is collective, as for a `TransferPlan`: every rank creates the same plans with the same arguments in the
same order; each reserves its own MPI tag, and the ranks compare a digest of the plan (element type, `dims`, `axes`,
`width`, `boundary`, the layout's size, grid and periodicity). An argument refused on one rank, also one of the wrong
type, or a plan that differs between ranks fails the creation on every rank, with the same kind of exception
(`DimensionMismatch` if some rank's problem is one, else `ArgumentError`), and takes no tag. An execution with an
array of the wrong size or element type aborts the job (on more than one rank; on one it throws).

## Tests

The serial suite checks the padded block against a direct reference (clamped, zero, periodic), the adjoint by the
dot-product identity and one value's cotangent, a halo along one axis only, the argument errors, zero allocations, and
that a rank without neighbours holds no buffers. `test/mpi/workers/halos.jl` runs on 1–4 ranks: the padded block
against the serial reference for widths 0–3 along each axis, `:replicate` and `:zero`, open and periodic axes, grids
with one or two ranks along an axis, the decomposed axes at the end and inside the array, uneven blocks, Float64 and
Int32; the adjoint against the serial transpose (every rank's padded cotangent summed onto the global indices it read)
and the dot-product identity; no allocation after a warm-up; creations refused on every rank together (a width beyond
the smallest block, arguments refused on the last rank only, another width or boundary on rank 0, a strip beyond a
`Cint`), after which the context still creates working plans. `halos_invalid.jl` passes a wrong-sized padded block on
the last rank to a forward and to an adjoint exchange; its abort must end the job, not leave it to the timeout.
