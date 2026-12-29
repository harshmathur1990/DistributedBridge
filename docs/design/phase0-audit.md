# DistributedBridge — Phase 0: architectural audit and API proposal

FFNOML baseline: `main` at `c11f13b` (contains PR #146, merge `8b9a317`, and PR #145). Read-only audit; nothing was
run. Function-level inventories with file:line for every row are in the appendices (`phase0/`):

- [`A_julia_mpi.md`](phase0/A_julia_mpi.md) — Parallel.jl, DistributedForward.jl, RankMeshDerivatives.jl and every raw MPI call site; tag map.
- [`B_transport.md`](phase0/B_transport.md) — Julia↔Python socket protocol, both ends; PR #146 preservation list.
- [`C_python.md`](phase0/C_python.md) — torch.distributed code (distributed_inference, fsdp_runtime, batched_backend/derivatives, passes).
- [`D_infrastructure.md`](phase0/D_infrastructure.md) — launch/Slurm scripts, MPI and GPU regression workers, env vars, timeouts, test gaps.

Categories: **A** generic communication infrastructure, **B** generic distributed numerical operation (both →
DistributedBridge), **C** application-specific orchestration, **D** scientific computation (both stay in FFNOML),
**M** mixed (decomposed below).

## 1. Facts that constrain the design

| Fact | Consequence |
|---|---|
| PR #146 is merged; the all-peer P2P batch, `FFNO_SERVICE_P2P_BATCH` (gloo-only k>0), and the NCCL warm-up live in `fsdp_service.py:88-202`, tested by `tests/test_fsdp_service_slabs.py` | Extraction baseline is `c11f13b`; that module and its schedule test move first and verbatim |
| Julia ranks are CPU-only; Julia rank 0 starts the torch service as a nested `srun --overlap` step (or local/ssh/cpu-host gloo); one TCP socket rank0↔rank0; no het jobs, no shared communicator | Independent topologies already hold; the library must keep "two worlds joined at one root socket" as its only transport in v0.1 |
| `ParallelContext` takes `MPI.COMM_WORLD` (Parallel.jl:87,91); MPI Init/Finalize already ownership-aware (`owns_mpi`) | Add an externally supplied communicator; keep ownership rule |
| Root of all scatter/gather == GPU launcher rank (`ParallelContext.root = gpu_launcher_rank`) | Split: context root is generic; "which rank talks to the worker" is a worker property |
| ~60 hand-picked literal MPI tags (201-214 halo, 301-336, 710-722, 1600-1950, 2101-2207 …), two latent collisions (1900+i vs 1901-1904; 1640+l vs 1660+i for >20 levels) | Library owns tags: each context dups its communicator once; each plan reserves tags at construction |
| Two halo implementations (allocating N-D, in-place 3D) plus a hand copy of the adjoint in `ProductionGradients.jl:180-231`; no dot-product test of any halo adjoint | One `HaloExchangePlan` with forward and adjoint; adjoint identity tests before switching FFNOML over |
| Process-group start-up exists three times (pipeline.py, model_builder.py, fsdp_service.py); only fsdp_service's has the NCCL warm-up | One `start_process_group` in the library (the PR #146 one); training paths keep theirs until a later, separate PR |
| Wire protocol v2 is FFNO-shaped: `READY 2 … FFNO_PASSES`, fixed 8-field header, 6 feature channels, slab axis, float32 only, no request ids, no error reply, no timeout | Transport must be split from the FFNO codec (decision D1) |
| HSEMHS (`HSEMHS/src/Parallel.jl`) has its own context (dups the caller's comm, never inits MPI), periodic Cart grid via `Dims_create`, halo, `global_sum/dot`, `collective_status`/`run_collective`, token ring | Second consumer for v0.3; API must admit periodic boundaries and a caller-chosen grid. FFNOML depends on HSEMHS, so DistributedBridge depends on neither |
| No test triggers `MPI.Abort`; `gpu_status_timeout_seconds=0` default waits forever; the Julia socket has no timeout/heartbeat; `run_regression.sh` has no per-part timeout | Bounded-timeout harness is part of Phase 1, not an afterthought |

## 2. Inventory summary

### 2.1 Julia

| Item (source) | Cat | Destination |
|---|---|---|
| `ParallelContext`, `initialize_parallel` (Init/thread/size/rank part, lines 78-95), `finalize_parallel!`, `_assert_mpi_thread`, `abort_on_rank_failure`, `serial_context` | A / M | `Runtime.jl`: `Context`. GPU options, BLAS/FFTW threads, `root = gpu_launcher_rank` stay in FFNOML |
| `barrier`, `mpi_broadcast`, `allreduce_sum/max/min`, provenance `MPI.gather` of rank metadata | A | `Collectives.jl` |
| `Tile2D`, `_axis_partition`, `process_grid` (both), `tile_for_rank`, `local_tile`, `DistributedField` | A | `Layouts.jl`: `CartesianLayout` (FFNO's grid choice is the default to keep identical decompositions) |
| `distribute_field(!)`/`gather_field(!)` (trailing x,y; blocking Send/Recv in rank order) | A | `Transfers.jl`: scatter/gather plan, same message order |
| `distribute_levels!`/`gather_levels!`, `_pack_levels!`, `_level_layout`, `_packed_buffer!` | A | `Transfers.jl`, with the layout cached in the plan |
| `exchange_halos`, `exchange_halos!`, `HaloWork`, `exchange_halos_vjp(!)` | B | `HaloExchange.jl`: `HaloExchangePlan`, forward + adjoint, boundary `:replicate` (FFNO) / `:periodic` (HSEMHS) |
| `_column_exchange` + `_exchange_columns!` (SphericalViews.jl:652-701) | B | `IrregularExchange`: plan from per-peer index lists, pack/unpack by index (no callbacks) |
| ordered owner reduction in `spherical_vjp!` (SphericalViews.jl:993-1014) | B | `ordered_segment_reduce!` (bitwise-reproducible order kept) |
| `_send_units!`, `_gather_spectra!`, `_scatter_spectra!` | A | variable-count scatterv/gatherv in `Transfers.jl` |
| `_launch_gpu_control!` / `launch_gpu!` (Parallel.jl:650-824) | M | generic `root_execute(f, context; timeouts)` (TCP side channel, status fan-out, every rank throws on failure) → `Workers.jl`; `FFNO_GPU_*` env timeouts and GPUControlDiagnostics hooks stay (passed as keywords/callback) |
| `Diagnostics.jl` per-rank event/resource/failure logs | A | `Diagnostics.jl` (generic event names only) |
| `FSDPService.jl` framing (87-121), connect/handshake/retry, SHUTDOWN→SIGTERM→SIGKILL close (381-420), MEMORY | A | `Transport.jl` / `Workers.jl` |
| `predict_populations!`, `population_jvp!`, `population_vjp!`, `_predict_root!`, RankMeshDerivatives state/jvp/vjp, root population JVP/VJP | M | each = gather features (6×nm×x×y, Float32) → root `execute!` → broadcast feasibility → `distribute_levels!`. Gather/execute/scatter → library calls; the `6`, mesh, populations, feasibility meaning stay |
| `distribute_atmosphere`, `gather_atmosphere(!)`, `distribute_observation`, `gather_spectrum`, `_gather_populations` | C | stay; become loops over library scatter/gather plans |
| `_distributed_spatial_vjp` (PG:180-231), regularisation penalty/VJP, PSF observation | M | halo part → `HaloExchangePlan` (single-axis); stencils/convolution stay |
| `local_atmosphere` (Parallel.jl; only used by two tests) | C | stays (breaks the Parallel.jl→Types cycle) |
| `HSEMHS.agree` | A | candidate for `agree` in v0.3 (lives in HSEMHS) |
| everything else (synthesis, populations, EOS, HSE/MHS, LM/CG, objectives, geometry) | D | stays |

### 2.2 Python

| Item (source) | Cat | Destination |
|---|---|---|
| `configure_p2p_batch`, `start_process_group`, `_p2p_groups`, `scatter_h`, `gather_h` (fsdp_service.py:88-202) | A | `distributed_bridge.torch.slabs` — moved verbatim, axis and sizes become arguments |
| command broadcast on the gloo group, `_fits` agreement, shutdown barrier | A | `distributed_bridge.torch.groups` |
| `partition_range`/`partition_sizes` (distributed_inference.py:103-115) | A | `distributed_bridge.partition` (no torch dependency) |
| `_p2p_exchange`, `_P2PAllToAll`, `_all_to_all_tensor_list`, `_linear_collective` (DI:133-251) | B | `distributed_bridge.torch.alltoall`: variable-size, complex-aware, differentiable all-to-all with gloo fallback; tangent handling unchanged |
| `_sum_over_ranks` (fsdp_runtime:107-113), `sum_over_ranks` (batched_backend:494-502) + its hand adjoint | B | `distributed_bridge.torch.reduce` |
| agree-before-branching helpers (`_on_every_rank`, `on_every_rank`, `_chunks`, `_height_layout` MAX) | A | `distributed_bridge.torch.agree` |
| rank-0 state replication (`broadcast_object_list` + per-tensor broadcast, fsdp_runtime:152-226) | A | `replicate` (later; FSDP-adjacent, see D4) |
| `batched_backend.py:49-437` pinned staging, host-field pool, `cudaMemcpy2DAsync`, NUMA `mbind`, cgroup limit, `_GPUPool` | A | deferred (D4): host↔device transfer, not inter-process communication; uses private torch/CUDA APIs |
| `serve` (fsdp_service.py:246-444), `main` | M | generic server loop, framing, op dispatch, error frames, shutdown → library; PREDICT/JVP/VJP decoders, feature/height/population semantics, `ServiceModel` → FFNOML registers them |
| `DistributedSpectralConv2dFull._levels` | M | library: `redistribute(x, split_dim, concat_dim, sizes)` (the two all-to-alls); FFNOML: rfft/fft order, mixing, gate, wavenumbers |
| `DistributedGroupNorm`, `ChunkedHeightSpectralConv`, `ffno_passes`, `ServiceModel`, FSDP wrapping, checkpointing, model JVP/VJP | C/D | stay |

### 2.3 Infrastructure

| Item | Cat | Destination |
|---|---|---|
| `ffno_fsdp_service*.sh`, `nested_gpu_step.sh`, `run_gloo_control.sh`, `ffno_fsdp_cpu_rank.sh` | A/M | generic launcher templates (`examples/slurm/`, `scripts/`); FFNO env names and module entry stay |
| MPIPreferences step in `initialize_environment.sh:55-69` | A | documented recipe + helper script |
| `run_runtime_tests.sh` harness (`timeout`, kill, marker), srun/scontrol stand-ins | A | DistributedBridge `run_regression.sh` |
| tests to re-express synthetically: `parallel_runtime`, `mpi_hybrid_worker` (minus forward parity), `mpi_gpu_status_timeout_worker`, orphaned `mpi_phase4_failure_worker`, `mpi_coordinates_worker` round trip, `runtime_mpi/hybrid_gpu/gpu_collective/gloo_control` probes, framing + dead-service parts of `phase6_fsdp_protocol` + `fake_fsdp_backend`, `test_fsdp_service_slabs`, `test_fsdp_service_launcher`, generic half of `test_fsdp_service_memory` | A | DistributedBridge `test/`, `tests/`, `integration/` |
| camera, equilibrium, rank_mesh, spherical, analytic_lm, phase4/5/6 workers, FSDP/Muspel probes, `test_fsdp_cpu_gloo`, model tests | C/D | stay |

## 3. Dependencies, ownership, ordering, participation

**Dependency graph (target).**

```
            FFNOML (FFNOInversion.jl, ffno/)
              │            │
              │            └──────────► HSEMHS ──(v0.3)──┐
              ▼                                          ▼
   DistributedBridge.jl  ◄──── same repo, same protocol version ────►  distributed_bridge (Python)
     │  MPI.jl, Sockets                                     │ numpy (core), torch (extra: .torch)
     ▼                                                      ▼
   MPI library                                   torch.distributed (NCCL, gloo)
```

DistributedBridge imports nothing from FFNOML or HSEMHS. Within the library: Runtime ← Layouts ← {Transfers,
HaloExchange, IrregularExchange} ; Transport ← Workers ; Workers uses Runtime only for `root_execute`.

**Cycles found in FFNOML that must be cut before extraction** (they work today only because everything is one module):
Parallel.jl ↔ Diagnostics.jl (GPU diagnostics hooks); DistributedForward ↔ ProductionGradients
(`RegularizationWork`/`_halo_work` defined in PG, used in DF); DistributedForward ↔ Equilibrium; DistributedForward ↔
RankMeshDerivatives (`_same_fields` defined twice); Parallel.jl → `local_atmosphere` (FFNO types); Python
`batched_backend` ↔ `batched_derivatives` (lazy imports); `distributed_inference` → `ffno.config` (one debug flag);
`fsdp_runtime` → `train_utils` (FSDP/DCP at import time).

**Buffer ownership (kept).** Julia callers own output arrays; scatter/gather/halo work buffers are allocated once per
plan and reused (today: `HaloWork`, `_packed_buffer!` pool, RankMesh scratch). Python rank 0 holds exactly the other
ranks' slabs on its GPU during one transfer and nothing afterwards (PR #146 invariant, asserted by the slab test).

**Existing per-iteration allocations** (documented in appendix A §8): `_level_layout` + request vectors, serialized
broadcasts, `launch_gpu!` (P−1 TCP accepts + 3 barriers per call), PSF halos, `_distributed_spatial_vjp`, root global
populations in `_predict_root!`, one fresh Float32 feature array per request without `SAME_INPUTS`, 16 MiB read chunks.
The extraction keeps them unless a plan removes one for free with bitwise-identical results; removing them on purpose
is a separate, later PR.

**Ordering and participation (kept, and turned into tested invariants).**
- Scatter/gather: root sends/receives in rank order; every rank of the context participates.
- Halo: x stage then y stage (corners via y); adjoint runs y then x. Neighbours only; `PROC_NULL` at open edges.
- Service: every command broadcast to all Python ranks over gloo; data over NCCL P2P; rank 0 posts one batch to all
  peers, each peer one matching op; NCCL group warmed by an all-reduce before any P2P batch.
- Agreement before branching: a decision that changes which collectives follow is reduced (MIN/MAX) first.
  Appendix C §12 lists five places where this rule is broken today (e.g. a rank with `H_local == 0` skips
  `sum_over_ranks`); they are recorded, not fixed, during extraction.

## 4. Proposed public API (v0.1)

Principles: small; plans built once and executed many times; no MPI.jl or torch types in generic signatures except the
constructors that accept a caller's communicator/group; explicit element type, dimensions, decomposed axes and
ownership; every resource has `close`; nothing calls back into application code from inside communication (so a C core
can replace the Julia backend later).

### 4.1 Julia — `DistributedBridge`

```julia
# runtime
context = initialize_parallel(; comm = nothing, threadlevel = :funneled, root = 0)  # comm = nothing: COMM_WORLD, init if needed
context = serial_context()                       # no MPI at all
rank(context); nranks(context); isroot(context)
finalize_parallel!(context)                      # frees the dup'd comm; finalizes MPI only if it initialized it
with_rank_failure_abort(f, context)              # any exception -> log + MPI.Abort (today's abort_on_rank_failure)

# collectives
barrier(context); broadcast_object(x, context); broadcast!(buffer, context)
global_sum(x, context); global_max(x, context); global_min(x, context)   # scalars and in-place arrays
any_rank(flag, context); all_ranks(flag, context)

# layouts
layout = CartesianLayout(context, (nx, ny); axes = (2, 3), grid = :auto | :x_slabs | (px, py), periodic = (false, false))
local_range(layout, rank); local_size(layout); global_index(layout, i, j)

# redistribution (root <-> distributed, and between layouts)
plan = TransferPlan(source_layout, destination_layout, T, extra_dims)   # root layout <-> Cartesian layout today
transfer!(destination, source, plan)                # y = P x
transfer_adjoint!(source_bar, destination_bar, plan) # x̄ = Pᵀ ȳ
irregular = IrregularExchangePlan(context, send_indices, receive_indices, T)
exchange!(receive, send, irregular); exchange_adjoint!(send_bar, receive_bar, irregular)

# halos
halo = HaloExchangePlan(layout, T, size; width = 1, boundary = :replicate | :periodic | :zero)
exchange_halos!(field, halo)
exchange_halos_adjoint!(field_bar, halo)

# workers (Julia ↔ Python)
worker = connect_worker(context; launcher, environment, timeout, root = root(context))   # root-only socket
register!(worker, :predict; inputs, outputs)       # names + per-array dtype/rank contract, no FFNO knowledge
execute!(outputs, worker, :predict, inputs; metadata = (;), reuse_inputs = false)
close(worker)                                      # SHUTDOWN, then SIGTERM, then SIGKILL
root_execute(f, context; connect_timeout, status_timeout)   # today's launch_gpu!: root runs f, all ranks get the verdict
```

FFNOML keeps `predict_populations!` etc.; they become: gather features with a `TransferPlan`, `root_execute` an
`execute!(…, :predict, …)`, broadcast feasibility, scatter populations with a `TransferPlan`.

### 4.2 Python — `distributed_bridge`

```python
from distributed_bridge import partition_range, partition_sizes          # numpy-free, torch-free
from distributed_bridge.worker import Server, Operation                   # numpy only
from distributed_bridge.torch import start_process_group, command_group, scatter_slabs, gather_slabs
from distributed_bridge.torch import all_to_all, redistribute, sum_over_ranks, agree_min, agree_max

p2p_batch = start_process_group(device, **init)            # PR #146 version: env check, set_device, device_id, warm-up
local = scatter_slabs(global_or_none, axis, sizes, device)  # rank 0 posts one batch to all peers
full  = gather_slabs(local, axis, sizes)                    # rank 0 receives one batch from all peers
y = redistribute(x, split_dim, concat_dim, sizes)           # differentiable, variable-size, gloo fallback

server = Server(token)
server.register("predict", Operation(inputs=[...], outputs=[...], run=my_predict))
server.serve(listen_socket)                                  # framing, dispatch, error frames, shutdown
```

### 4.3 Wire protocol (decision D1)

Generic frame: magic, protocol version, frame kind (HELLO/READY/REQUEST/RESPONSE/ERROR/SHUTDOWN/BYE), request id,
operation name, flags (reuse-inputs), metadata (key=value), then per array: dtype code, ndims, dims (column-major
convention declared), byte length, little-endian payload. HELLO carries the client's protocol range; READY carries the
chosen version, world size and the registered operations with their array contracts. The input-reuse cache returns
the *identical* Python objects (FFNOML's `ServiceModel._run` checks identity to keep a JVP and its VJP on one path).
Synchronous, one outstanding request, as today. No new transport algorithm.

## 5. Decomposition of the mixed functions (sketch)

| Function | Library part | FFNOML part |
|---|---|---|
| `launch_gpu!` / `_launch_gpu_control!` | TCP listener on root, endpoint broadcast, peer connect + rank id, barrier, root runs `f`, `(ok, message)` fan-out, barrier, throw everywhere on failure, connect/status timeouts | `FFNO_GPU_*` timeouts read from env, diagnostics hooks, "GPU" naming |
| `initialize_parallel` | MPI init ownership, thread level, communicator, rank/size | GPU launcher rank, BLAS/FFTW threads, GPU option validation |
| `predict_populations!` / `population_jvp!` / `population_vjp!` | gather with `TransferPlan`, `execute!`, `broadcast_object`, scatter with `TransferPlan`, input-reuse key | feature construction (6 channels), mesh, units, feasibility meaning, Float32 wire type choice |
| `serve` (Python) | accept, HELLO/READY, frame decode/encode, dtype/shape validation, command broadcast to ranks, slab scatter/gather, error frame, shutdown | PREDICT/JVP/VJP operations: which arrays, `nz/nx/ny/levels/dx/dy`, `FIXED_HEIGHTS`, positivity check, `ServiceModel` |
| `DistributedSpectralConv2dFull._levels` | the two `redistribute` calls and the size all-gather | FFT sequence, mixing, gate |
| `_distributed_spatial_vjp`, regularisation, PSF | single-axis `HaloExchangePlan` + adjoint, `global_sum` | stencil/convolution and its transpose |

## 6. Repository layout

```
DistributedBridge/
├── Project.toml, src/                 Julia package at the root (Pkg url+rev works without subdir)
│   DistributedBridge.jl Runtime.jl Collectives.jl Layouts.jl Transfers.jl HaloExchange.jl
│   IrregularExchange.jl Transport.jl Workers.jl Diagnostics.jl
├── test/                              Julia: serial unit tests + MPI drivers (mpiexec -n 1..4) with hard timeouts
├── python/pyproject.toml, python/distributed_bridge/   (core: numpy; extra [torch])
├── tests/                             Python: CPU, gloo multi-process, NCCL (≥3 GPUs when present)
├── integration/                       Julia↔Python: round trips, mismatched shapes/dtypes/version, worker death, timeouts
├── examples/ benchmarks/ docs/ mkdocs.yml .readthedocs.yaml
├── scripts/                           launcher templates (srun nested step, torchrun, cpu-host gloo)
├── run_regression.sh                  parts: julia, mpi, python, gpu, integration, multinode (cluster only)
├── README.md LICENSE (MIT, © 2026 Harsh Mathur) CHANGELOG.md CONTRIBUTING.md AGENTS.md
└── docs/design/                       this audit, C-core roadmap (Julia-first, C17 second), protocol spec
```

Name check (2026-12-29): `DistributedBridge` is not in the Julia General registry; `distributed-bridge`,
`distributedbridge`, `distributed_bridge` are free on PyPI. FFNOML and HSEMHS are MIT © 2026 Harsh Mathur; the
library is MIT with the same notice, and files moved from FFNOML keep it.

C-core readiness (no C in this milestone): plans and contexts are opaque structs with explicit `close`; arrays are
passed with element type, dims and strides; no Julia callbacks inside communication; tests are written against the
public API so a `backend = :c` can be run through the same suite.

## 7. Migration sequence

Each phase is one DistributedBridge PR (code + synthetic tests + docs page) and, where FFNOML changes, one FFNOML PR
(full `run_regression.sh`). No phase mixes extraction with algorithm, precision, memory-strategy or physics changes.

| Phase | DistributedBridge | FFNOML |
|---|---|---|
| 0 | this audit | — |
| 0b | — | small separate fixes found by the audit, if you want them first (D6) |
| 1 | repo skeleton, packaging (Project.toml, pyproject), CI (serial Julia, CPU/gloo Python), `run_regression.sh` with per-test hard timeouts, docs skeleton, AGENTS.md | — |
| 2 | Python: `partition`, `start_process_group`, `scatter_slabs`/`gather_slabs` (PR #146 code verbatim), schedule test (4 gloo ranks, recorded `batch_isend_irecv`), NCCL ≥3-GPU test, memory-lifetime test | `fsdp_service.py` imports them; `tests/test_fsdp_service_slabs.py` moves |
| 3 | Julia: `Context` (external comm, dup, ownership), collectives, `CartesianLayout` (FFNO grid choice, uneven), index maps; MPI tests 1–4 ranks, non-square grids, non-default comm, abort test | `ParallelContext` wraps `Context`; root/GPU-launcher split |
| 4 | `TransferPlan` (scatter/gather/levels), `HaloExchangePlan` + adjoint (widths 1–3, 2-D, replicate/periodic), `IrregularExchangePlan`, `ordered_segment_reduce!`; dot-product tests vs serial references; `@allocated` == 0 after warm-up | call sites switched; duplicate adjoint halo in ProductionGradients removed; literal tags gone from switched code |
| 5 | transport + workers: framing, handshake/version, op registry, error frames, timeouts, shutdown, `root_execute`; Python `Server`; integration tests incl. worker death and timeout | FSDPService.jl and `serve` use it; PREDICT/JVP/VJP registered by FFNOML |
| 6 | differentiable Python ops: `all_to_all`/`redistribute`, `sum_over_ranks` (+ adjoint), agreement helpers | `distributed_inference.py` / `fsdp_runtime.py` / `batched_*` use them |
| 7 | documentation (25 sections), six examples, benchmarks (latency, throughput, host/GPU peak memory) | before/after benchmark of the same inversion |
| 8 | tag `v0.1.0` | pin Julia `[sources]` rev + compat, Python `@v0.1.0`; record revisions; dev workflow doc |
| 9 | — | remove dead copies; architectural check script (forbidden primitives outside allowed modules) in regression; AGENTS.md boundary rules in both repos |

Multi-node validation (Olivia) happens once at Phase 5 and once at Phase 8, each only after you approve the job size.

## 8. Risks

1. **Communication-order drift.** Any change in message order or participation can deadlock on one cluster only (PR
   #146). Mitigation: move code verbatim, record schedules in tests (Python already; Julia: count/peers of
   Send/Recv per call with a recording shim), one multi-node run per transport-touching phase.
2. **Protocol change (if D1 = generic framing)** touches every FFNO call. Mitigation: arrays byte-identical, Julia
   fake-backend tests and real-service runtime test before/after, bitwise comparison of a forward/JVP/VJP.
3. **Communicator dup** adds one collective at init and changes the matching domain; any FFNOML code still using the
   old comm with the same tags would no longer match. Mitigation: switch one subsystem per PR; no mixing.
4. **Hot-path allocations** from generic code (closures, keyword args, abstract types in plans). Mitigation:
   `@allocated` tests in the library and the inversion log's `alloc=`/`gc=` compared before/after.
5. **Existing hangs stay** (one rank throws outside an abort scope: Execution.jl:755, DistributedForward.jl:12,
   `finalize_parallel!` in `finally`; Python ranks skipping collectives; no socket timeout). Extraction preserves
   behaviour; fixes are separate library releases with tests.
6. **Two-repo friction**: a bug fix needs a release + FFNOML pin bump. Mitigation: documented `Pkg.develop` / `pip
   install -e` workflow; per-phase commit pins (D2).
7. **HPC installation**: Julia `[sources]` with git URL needs network at instantiate time; offline nodes need a
   pre-instantiated depot (already how FFNOML installs HSEMHS/Muspel). Python: wheel/sdist from the tag, or git URL at
   install time; no runtime downloads.
8. **Scope creep into `batched_backend`** (private CUDA/NUMA APIs). Mitigation: defer (D4).
9. **Thread-guard gaps** (SphericalViews, MultiCameraRuntime raw MPI) remain until those sites move to plans.

## 9. Decisions

Decided (2026-12-29):

| | Decision |
|---|---|
| D1 | Generic self-describing frame format in v0.1; FFNOML registers PREDICT/JVP/VJP |
| D2 | FFNOML switches after each phase, pinned to the library commit, its own copy removed in the same PR; re-pinned to `v0.1.0` at Phase 8 |
| D3 | Core Python package needs only numpy; torch parts in `distributed_bridge.torch` with a `[torch]` extra |
| D4 | Not deferred: the `batched_backend` transfer and memory layer is extracted in Phase 6 |
| D5 | Julia `Project.toml` at the repository root |
| D6 | The pre-existing defects are fixed first in FFNOML, in a separate pull request |
| D7 | This audit is kept in the repository as `docs/design/phase0-audit.md` |

The options as they were presented:

- **D1 Protocol.** (a, recommended) Generic self-describing framing in v0.1 (§4.3); FFNOML registers PREDICT/JVP/VJP;
  arrays byte-identical; failure becomes an ERROR frame then the same fail-fast exit. (b) Move v2 verbatim with the FFNO
  header as a codec, generalise in v0.2. (b) is lower risk but leaves FFNO assumptions in the library for v0.1.
- **D2 When FFNOML starts using the library.** (a, recommended) After each phase, pinned to the library commit SHA,
  with the FFNOML copy removed in the same PR, and re-pinned to `v0.1.0` at Phase 8; equivalence is shown per piece.
  (b) As in your table: FFNOML untouched until Phase 8; one large switch.
- **D3 Python packaging.** Core `distributed_bridge` needs only numpy (worker server usable without torch); torch parts
  under `distributed_bridge.torch` with an optional `[torch]` extra. OK?
- **D4 `batched_backend` transfer/memory layer** (pinned host pool, cudaMemcpy2DAsync, NUMA, `_GPUPool`): defer past
  v0.1 (recommended), or include in Phase 6.
- **D5 Julia package location.** Root `Project.toml` (recommended) vs `julia/` subdirectory.
- **D6 Pre-existing defects found by the audit** — fix in FFNOML first as separate small PRs, or only record them:
  tag collisions (MultiCamera 1900+i/1640+l), free-port race, ssh launcher not forwarding `FFNO_SERVICE_P2P_BATCH`/`FFNO_FSDP_DIAGNOSTICS`, hard-coded
  `--network=no_vni` in two scripts, orphaned `mpi_phase4_failure_worker.jl`, `run_regression.sh` without per-part
  timeouts.
- **D7** Push this audit to the DistributedBridge repo as `docs/design/phase0-audit.md` (initial commit on `main`) or
  keep it local until Phase 1.
