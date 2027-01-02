# How the pieces fit: an example application

This page follows one application from start to finish and shows which DistributedBridge call does which job. The
application is made up, but its communication is typical of simulation codes that run on many nodes, are fitted to
observations with gradients, and hand part of the work to a neural network on GPUs.

## The application

A regional ocean model is calibrated against **acoustic tomography**: moorings send sound pulses to each other, and the
travel time of each pulse depends on the water temperature along its path. The aim is the temperature field that best
explains the measured travel times.

- **The grid.** Temperature `T` on `nz` depth levels over `nx × ny` horizontal columns, too large for one node. Each
  rank owns a rectangular block of columns, every depth level included.
- **The model.** A time step updates each column from its neighbours (a finite-difference stencil), so a rank needs a
  strip of its neighbours' columns.
- **The observations.** Each sound ray crosses hundreds of columns, anywhere in the domain. Rays are grouped into work
  units (rays that cross the same columns), and units are spread over the ranks to balance the work. The rank that
  traces a unit rarely owns the columns it crosses.
- **The fit.** The misfit between modelled and measured travel times is minimized with gradients: the same steps are
  run backwards (their adjoints) to get the misfit's derivative with respect to every value of `T`.
- **The neural network.** A PyTorch model on a few GPUs replaces the vertical-mixing part of the time step. It runs as a
  separate Python job with its own processes and its own decomposition.

```mermaid
flowchart LR
    F[(input file)] -->|scatter| B[blocks of columns<br/>one per rank]
    B -->|halo exchange| S[time step<br/>stencil]
    S --> B
    B -->|irregular exchange| U[columns of each<br/>work unit]
    U --> R[rays traced]
    R -->|gather pieces| M[travel times on the root:<br/>misfit]
    B -->|gather| O[(output file)]
    B <-->|slabs| N[neural network<br/>on GPUs, Python]
```

## 1. Start and decompose

Every rank creates the same context and the same layout: the `(nx, ny)` columns split into near-square blocks, one per
rank.

```julia
using DistributedBridge

context = initialize_parallel()                           # on MPI.COMM_WORLD
layout = CartesianLayout(context, (nx, ny))               # which columns each rank owns
settings = broadcast_object(isroot(context) ? read_settings(path) : nothing, context)
```

## 2. Read the input on one rank, spread it

The root reads the initial temperature from a file and sends each rank its block. At the end, the same plan brings the
blocks back for writing.

```julia
fields = TransferPlan(context, layout, Float64, (nz, nx, ny))   # depth whole, columns decomposed
T = zeros(local_dims(fields))                                     # (nz, lx, ly) on this rank
scatter!(T, isroot(context) ? read_temperature(path) : nothing, fields)
# ... the whole run ...
gather!(isroot(context) ? T_out : nothing, T, fields)             # T_out on the root, for the output file
```

## 3. Time steps need the neighbours' edges

The stencil reads one column beyond the block on each side. A halo exchange pads the block with those columns from the
neighbouring ranks (or replicates the edge at the domain boundary).

```julia
halo = HaloExchangePlan(context, layout, Float64, (nz, nx, ny); width = 1)
padded = zeros(padded_dims(halo))                                 # (nz, lx + 2, ly + 2)
for step in 1:nsteps
    exchange_halos!(padded, T, halo)
    time_step!(T, padded, dt)                                     # the application's own stencil
end
```

## 4. Rays need columns owned by other ranks

Each rank knows which of its columns the rays of every other rank's units cross, and which columns its own units need
from whom. That gives the counts of a sparse exchange between any pairs of ranks: `nz` values per column.

```julia
columns = IrregularExchangePlan(context, Float64, nz .* columns_to, nz .* columns_from)   # one count per rank
for q in 0:nranks(context)-1
    pack_columns!(send_buffer(columns, q), T, wanted_by[q])     # my columns that rank q's rays cross
end
exchange!(columns)
for q in 0:nranks(context)-1
    unpack_columns!(unit_columns, receive_buffer(columns, q), sent_by[q])
end
trace_rays!(my_times, unit_columns)                             # the application's ray tracing
```

## 5. Collect the travel times

Each unit's rays are split into pieces, and each piece belongs to one rank. The root collects every piece's travel times
in piece order and compares them with the measurements.

```julia
times = PieceTransferPlan(context, Float64, rays_in_piece, piece_owner; direction = :gather)
for p in eachindex(rays_in_piece)
    if isroot(context)
        first(piece_owner[p]) == root(context) ? store!(all_times, p, my_times[p]) :
                                                 store!(all_times, p, receive_piece!(times, p))
    elseif rank(context) in piece_owner[p]
        send_piece!(times, p, my_times[p])
    end
end
misfit = broadcast_object(isroot(context) ? sum(abs2, all_times .- measured) : nothing, context)
```

## 6. The gradient: every step backwards

The same communication runs in reverse, with the adjoint of each step:

- The root sends each piece's residuals back to its rank: a `PieceTransferPlan` with `direction = :scatter`.
- Each rank back-propagates through its rays, giving a cotangent for each column its units cross.
- When a unit's rays are split over several ranks, their cotangents must be added up. `SegmentReducePlan` adds them in
  a fixed rank order, so the gradient is identical bit for bit on every run and with any number of threads. This
  matters to an optimizer that compares trial steps, where a difference in the last bit can change the decision.
- The column cotangents go back to the ranks that own the columns: `exchange_adjoint!(columns)` is the transpose of
  step 4.
- The time steps run backwards: `exchange_halos_adjoint!` adds each halo's cotangent back onto the rank its values came
  from.

```julia
sums = SegmentReducePlan(context, Float64, unit_length, unit_owners)
for u in reduce_segments(sums)
    if rank(context) in unit_owners[u]
        acc = segment_accumulator!(sums, u)          # zeros, or the earlier ranks' sum
        add_my_pieces!(acc, u)                       # this rank's contributions, in its own order
    end
    total = ordered_segment_reduce!(sums, u)         # the unit's total, on the root
    isroot(context) && add_to_gradient!(gradient, u, total)
end
```

Every transfer plan comes with its adjoint and a test of the identity `⟨A x, y⟩ = ⟨x, Aᵀ y⟩`, so a gradient built from
them is consistent with the forward model.

## 7. The neural network on GPUs

The mixing network runs in a Python job with its own processes, one per GPU: a worker. It registers an operation
`mix` with the arrays it takes and returns, and the Julia root starts it once and sends it the field on every time step.
The worker's rank 0 receives the field, splits it along one axis over the GPUs, runs the network on every rank and
gathers the result back.

```julia
worker = launch_worker(`torchrun --nproc_per_node=4 mixing_worker.py`)      # once, on the Julia root
# on every time step, after gathering the field to the root:
execute!((mixed = mixed,), worker, :mix, (field = field,); metadata = (dt = dt,))
close(worker)
```

```python
def mix(metadata, inputs):
    return {"mixed": network(inputs["field"], metadata["dt"])}            # this GPU's slab

operations = {"mix": Operation([ArraySpec("field", "float32", 3, axis=2)],
                               [ArraySpec("mixed", "float32", 3, axis=2)], mix)}
Server(token, operations, TorchRanks(device)).serve(listener)
```

A request the worker refuses (a shape its network cannot take) comes back as an error and the worker keeps serving; a
failure on a GPU stops the worker and the Julia root reports it instead of waiting. The other Julia ranks wait for the
root's request inside `root_execute`, outside MPI, so that they do not take cores from the worker, and all of them
learn whether it succeeded.

## 8. Decisions every rank must agree on

A rank that finds a problem alone (a non-finite value in its block, a failed convergence test) must not branch away
from the others, or they wait forever in the next exchange. The ranks agree first, then all take the same branch.

```julia
if any_rank(!all(isfinite, T), context)          # true on every rank if it is true on one
    reject_step!()                               # every rank does the same
end
with_rank_failure_abort(context) do              # an exception on one rank ends the whole job, with its message
    run_calibration!()
end
```

## Where each need is met

| The application needs to | Call | Page |
|---|---|---|
| decide which rank owns which columns | `CartesianLayout` | [Context, collectives and layouts](julia-context.md) |
| share settings, sum a misfit, agree on a branch | `broadcast_object`, `global_sum`, `any_rank` | [Context, collectives and layouts](julia-context.md) |
| read on one rank and spread, collect for output | `TransferPlan`: `scatter!`, `gather!` | [Scatter and gather plans](julia-transfers.md) |
| give a stencil its neighbours' edges, and the adjoint | `HaloExchangePlan`: `exchange_halos!`, `exchange_halos_adjoint!` | [Halo exchange plans](julia-halos.md) |
| move data between any ranks (columns to work units), and back | `IrregularExchangePlan`: `exchange!`, `exchange_adjoint!` | [Irregular exchanges and pieces](julia-irregular.md) |
| collect or hand out pieces of variable length | `PieceTransferPlan` | [Irregular exchanges and pieces](julia-irregular.md) |
| add contributions from several ranks reproducibly | `SegmentReducePlan` | [Irregular exchanges and pieces](julia-irregular.md) |
| spread a field over GPU processes and back | `scatter_slabs`, `gather_slabs` | [Slab scatter and gather](python-slabs.md) |
| run Python operations from the Julia job | `launch_worker`, `execute!`; `Server`, `Operation` | [Julia client and Python worker](workers.md) |
| run work on the root while the other ranks wait, all learning the outcome | `root_execute` | [Julia client and Python worker](workers.md) |

## What the plans have in common

- **Built once, run many times.** A plan is created with the array's shape and decomposition before the time loop or
  the optimizer, and each execution then allocates nothing.
- **Collective.** Every rank creates the same plans in the same order. A mistake on one rank (a wrong shape, a plan
  created in another order) fails on every rank with the same error, instead of leaving the others waiting.
- **The library owns the messages.** It picks the message order, the MPI tags and the buffers. The application only
  describes its arrays and packs or unpacks its own data.
- **Failures end the job.** A wrong array passed inside an execution, once the other ranks may already be waiting for
  it, aborts the whole job with a message, rather than hanging it.
