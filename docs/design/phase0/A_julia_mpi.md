# Julia MPI layer audit (FFNOInversion.jl) -> DistributedBridge extraction

Repository: FFNOML (github.com/harshmathur1990/FFNOML), commit `c11f13b` (main, clean).
All paths below are relative to `FFNOInversion.jl/src/`. Read-only audit; nothing in the repo was modified.

Category legend: **A** generic comm infrastructure, **B** generic distributed numerical op, **C** app-specific
distributed orchestration, **D** scientific computation, **M** mixed (decomposition given).

Correction to the brief: `RankMeshDerivatives.jl` **does exist** (132 lines, included at `FFNOInversion.jl:65`). It is
audited in section 4. There is also `MeshTangents.jl` (69 lines, no MPI: pure D).

---------------------------------------------------------------------------------------------------------------------

## 0. Global facts

| Topic | Finding |
|---|---|
| MPI binding | `import MPI` at `FFNOInversion.jl:14`; MPI.jl high-level API (`MPI.Send/Recv!/Isend/Irecv!/Sendrecv!/Waitall/Allreduce/Allreduce!/bcast/gather/Barrier/Abort`). No `MPI.Comm_dup`, no `MPI.Cart_create`, no neighbourhood collectives, no `Alltoallv`, no persistent requests, no derived datatypes. |
| Communicator | Stored in `ParallelContext.comm` (`Parallel.jl:32`) and passed everywhere through the context. **Hardcoded `MPI.COMM_WORLD`** at `Parallel.jl:87` (size check) and `Parallel.jl:91` (the context's comm). `MPI.COMM_SELF` hardcoded for serial HSEMHS at `Equilibrium.jl:521`. No direct `COMM_WORLD` use elsewhere. HSEMHS duplicates the comm internally (docstring `Equilibrium.jl:501-502`). |
| Init/Finalize ownership | `initialize_parallel` (`Parallel.jl:66-96`) calls `MPI.Init(threadlevel=:funneled)` only if `!MPI.Initialized()`, records `owns_mpi`; `finalize_parallel!` (`Parallel.jl:100-103`) finalizes only if owned. Only caller pair: `run_inversion_files!` `Execution.jl:753` / `Execution.jl:769` (in `finally`). |
| Thread level | Requires `THREAD_FUNNELED` (`Parallel.jl:80-84`). `_assert_mpi_thread` (`Parallel.jl:105-109`) checks `Threads.threadid()==context.initializing_thread`. Used by all Parallel.jl comm wrappers and by `Gradients.jl:103`, `LMDebugDump.jl:45,101`, `ProductionGradients.jl:200,216`, `DistributedForward.jl:499`, `FSDPService.jl:347`, `Equilibrium.jl:584,749`. **Not** used by direct MPI calls in `SphericalViews.jl` (all of them) or `MultiCameraRuntime.jl:289`. Note: Julia task migration means `threadid()` can change across yields in Julia >= 1.7 for non-sticky tasks; the check is a heuristic. |
| Serial mode | `ParallelContext.enabled=false` short-circuits every wrapper to a local copy/identity. `serial_context()` (`Parallel.jl:53`) builds a context with `comm=nothing` and no MPI at all; `initialize_parallel(enabled=false)` initializes MPI anyway (single rank) so HSEMHS can use `COMM_SELF`. |
| Root | `ParallelContext.root = options.gpu_launcher_rank` (`Parallel.jl:89,95`). The I/O/scatter/gather root is **the same rank as the GPU launcher** (FFNO-specific conflation baked into the generic struct). |
| Failure propagation | (1) `abort_on_rank_failure` -> `MPI.Abort(comm,1)` (`Parallel.jl:44-51`), called in `catch` blocks at `Execution.jl:575,660`, `DefaultModelFactory.jl:48,58,74`. (2) "Collective verdict" pattern: local flag -> `allreduce_max`/`allreduce_sum`, identical decision on all ranks (`DistributedForward.jl:130,409`, `SphericalRuntime.jl:263,328`, `Equilibrium.jl:740`, `Solvers.jl:323,447`). (3) "Root decides, broadcast" pattern: root computes, `mpi_broadcast` result/error message (`DistributedForward.jl:157,205`, `GivenPopulations.jl:353`, `Execution.jl:525`, all LM/L-BFGS decisions). (4) GPU launcher error relayed to peers over TCP sockets, then every rank throws (`Parallel.jl:745-797`). (5) HSEMHS's own two-stage `HSEMHS.agree(comm,...)` (`Equilibrium.jl:587,604`). |
| Tags | Literal integer tags, globally hand-allocated, no registry. Full list in section 6. Overlapping ranges exist but are safe only because every exchange is completed (blocking or `Waitall`) before the function returns and all ranks run the same sequence (MPI non-overtaking). |
| Element types | Typed buffers only for arrays (never serialized). Metadata/decisions are serialized Julia objects via `MPI.bcast`/`MPI.gather` (lowercase = pickled). Float64 dominant; Float32 / wire type `W` in `RankMeshDerivatives.jl`; `UInt64` in `MultiCameraRuntime.jl:289`; `Int` counts. No eltype check between `scratch` and payload in `gather_field!`/`distribute_field!` (risk R5). |

---------------------------------------------------------------------------------------------------------------------

## 1. Parallel.jl (824 lines) - every definition

| file:line | name | purpose | cat | notes |
|---|---|---|---|---|
| Parallel.jl:6-16 | `ParallelOptions` | config struct: enabled, decomposition (`:cartesian_2d`/`:x_slabs`), min_columns_per_rank, threads_per_rank, gpu_launcher_rank, 4 gpu_* timeouts/dirs | M | Generic part: `enabled, decomposition, min_columns_per_rank, threads_per_rank, root`. FFNO part: `gpu_connect_timeout_seconds, gpu_status_timeout_seconds, gpu_diagnostic_interval_seconds, gpu_diagnostics_directory`, and `gpu_launcher_rank` doubling as root. Split into `BridgeOptions` + FFNO `GPUControlOptions`. |
| Parallel.jl:18-25 | `Tile2D` | global nx, ny, process grid, coords, owned x/y `UnitRange` | B | Pure 2D block-decomposition descriptor; 1-based global inclusive ranges. Generic. |
| Parallel.jl:27-36 | `ParallelContext{C}` | enabled, rank, size, root, comm, owns_mpi, initializing_thread, options | A | Generic except `options::ParallelOptions` carries GPU fields. comm is typed parameter `C` (`Nothing` in serial). |
| Parallel.jl:44-51 | `abort_on_rank_failure(exc,bt,ctx)` | print `FFNO_RANK_FAILURE rank=..` to stderr then `MPI.Abort(ctx.comm,1)` if multi-rank | A | Primitives: `MPI.Initialized`, `MPI.Finalized`, `MPI.Abort`. Root-agnostic, called by the failing rank only. FFNO-specific: message prefix `FFNO_RANK_FAILURE`. Caller must rethrow. |
| Parallel.jl:53-54 | `serial_context` | MPI-free context | A | `comm=nothing`, `owns_mpi=false`. |
| Parallel.jl:55 | `isroot` | `rank==root` | A | |
| Parallel.jl:60-64 | `_set_library_threads!` | BLAS and FFTW to 1 thread | M | Generic idea (avoid oversubscription); FFTW dependency is FFNO-specific. Keep a hook in the library, FFTW call in FFNOML. |
| Parallel.jl:66-96 | `initialize_parallel` | validate options, Init MPI (funneled), build context on COMM_WORLD | M | Generic: Init/thread-level/ownership/`Comm_size`/`Comm_rank` (lines 78-95). FFNO: GPU option validation (72-74), `gpu_launcher_rank` as root (94), error message about "GPU service" (88), `_set_library_threads!` (75). **COMM_WORLD hardcoded** (87, 91); should accept `comm` kwarg. Refuses `enabled=false` under multi-rank launch (87-88). |
| Parallel.jl:100-103 | `finalize_parallel!` | `MPI.Finalize` if owned | A | Comment requires equilibrium backends closed first (they own dup'd comms) -> ordering constraint the library must document. |
| Parallel.jl:105-109 | `_assert_mpi_thread` | funneled-thread guard | A | |
| Parallel.jl:111 | `barrier` | `MPI.Barrier` | A | all ranks. |
| Parallel.jl:112 | `mpi_broadcast(value,ctx)` | `MPI.bcast` (serialized object) from root | A | all ranks; per-call allocation (serialization). Used ~45 times, many per LM iteration (section 5). |
| Parallel.jl:113-115 | `allreduce_sum/max/min` | `MPI.Allreduce(value,op,comm)` | A | all ranks; scalars or arrays (array input allocates a new result, e.g. `ProductionGradients.jl:833`). No in-place variant exported (callers use raw `MPI.Allreduce!`, see section 3). |
| Parallel.jl:122-152 | `parallel_provenance` | gather per-rank metadata dict to root, build provenance dict | M | Generic: `MPI.gather(local_entry)` of rank/host/threads/coords/ranges (125-133) -> `gather_rank_metadata`. FFNO: keys `gpu_launcher_rank`, `gpu_*`, `model_hash`, `capabilities`, `schema_version` (134-151). |
| Parallel.jl:155-161 | `write_parallel_provenance` | TOML dump on root | C | No MPI. |
| Parallel.jl:163-169 | `_axis_partition(n,i,parts)` | balanced block partition, first `r` parts get one extra | B | 0-based part index, 1-based range output. |
| Parallel.jl:175-182 | `process_grid(nranks,nx,ny,decomp;min_columns)` | choose grid: `:x_slabs` -> `(nranks,1)`; `:cartesian_2d` -> near-square | B | `x_slabs` guard uses floor `nx÷nranks>=min_columns`. Identical on all ranks (deterministic, no comm). |
| Parallel.jl:185-196 | `process_grid(nranks,nx,ny)` | near-square grid minimizing `abs(log((nx/px)/(ny/py)))` | B | **Default for `tile_for_rank(...;grid=...)`** -> trap: callers must pass `grid=tile.process_grid` when x_slabs; all current callers do. |
| Parallel.jl:198-203 | `tile_for_rank` | rank -> `Tile2D`; `cx=rank%px`, `cy=rank÷px` (x fastest, row-major in rank) | B | No `MPI.Cart_create`; mapping implicit. Recomputed O(P) times inside gather/scatter loops. |
| Parallel.jl:204-205 | `local_tile(ctx,nx,ny)` | this rank's tile under configured decomposition | B | |
| Parallel.jl:208-218 | `DistributedField{T,N,A}` | owned values + global shape + tile; validates trailing two dims = (lx,ly) | B | Layout: **last two axes are x,y** (column-major: `(lead..., x, y)`), arrays exclude halos. |
| Parallel.jl:220-225 | `_tile_array(values,tile)` | copy of `values[..., xrange, yrange]` | B | allocates. |
| Parallel.jl:233-259 | `distribute_field(T,root_values,global_shape,ctx;tag=110)` | allocating scatter of `(lead...,nx,ny)` from root | B | Primitives: `MPI.Send` (root, blocking, one per rank in rank order), `MPI.Recv!` (others). Root packs via `_tile_array` (allocs one tile per rank per call). Destination `Array{T}` allocated per call. `_assert_mpi_thread` even when serial. Default tag 110. |
| Parallel.jl:262-284 | `gather_field(field,ctx;tag=111)` | allocating gather to root | B | `MPI.Send` (non-root) / `MPI.Recv!` per rank in rank order (root). Root allocates global result + one packed tile per rank per call. |
| Parallel.jl:286 | `_COPY_VALUES_PER_TASK=1<<20` | tuning const | B | |
| Parallel.jl:291-300 | `_threaded_copy!` | `dst.=src` split over last dim with `Threads.@spawn` | B | rank-local; Julia threads, no MPI. |
| Parallel.jl:304-308 | `_level_layout(tile,ctx,n,levels)` | per-rank tiles, counts, offsets, run prefix sums for `(n,nx,ny,levels)` packing | B | Allocates O(P) vectors **per call** (every forward / product). Cacheable per (tile, n, levels). |
| Parallel.jl:312-321 | `_pack_levels!(buffer,field,layout,n;unpack)` | threaded copy between `(n,nx,ny,levels)` field and rank-ordered packed buffer, in runs of `n*lx` | B | Assumes `DenseArray`, linear index arithmetic `f=1+n*((x0-1)+nx*((y-1)+ny*(l-1)))`. Decomposed axes are **2 and 3** of a 4D array (not trailing). |
| Parallel.jl:327-346 | `distribute_levels!(dest,root_values,tile,ctx,buffer;tag=110)` | one-message-per-rank scatter of 4D `(n,nx,ny,L)` -> `(n,lx,ly,L)` | B | Root: `_pack_levels!` then `MPI.Isend` per rank + `MPI.Waitall`; others: blocking `MPI.Recv!` into `dest`. Buffer: caller-owned, persistent, root-only, length >= n*nx*ny*L (checked). `requests` vector allocated per call. Equivalent to Scatterv (could become `MPI.Scatterv!`). |
| Parallel.jl:350-369 | `gather_levels!(dest,values,tile,ctx,buffer;tag=111)` | reverse of above | B | Root: `MPI.Irecv!` per rank + `Waitall` then unpack; others: `MPI.Send`. Equivalent to Gatherv. |
| Parallel.jl:373-395 | `gather_field!(dest,values,tile,ctx,scratch;tag=111)` | in-place gather, trailing (x,y) layout, through caller scratch | B | Root: sequential blocking `MPI.Recv!` per rank into `view(scratch,1:prod(shape))` then `_threaded_copy!`; non-root: blocking `MPI.Send(values)` (values must be contiguous). Scratch: caller-owned, persistent, >= largest tile. **No eltype check** scratch vs values. Non-root's `dest` ignored. |
| Parallel.jl:399-421 | `distribute_field!(dest,root_values,tile,ctx,scratch;tag=110)` | in-place scatter through caller scratch | B | Root packs each tile into scratch then blocking `MPI.Send` (serial over ranks: root cannot overlap pack/send); non-root `MPI.Recv!(dest)` (dest must be contiguous). Same eltype caveat. |
| Parallel.jl:423-424 | `_rank_at(tile,cx,cy)` | neighbour rank or `nothing` | B | Non-periodic; used by halo code and `ProductionGradients.jl:196,212`. |
| Parallel.jl:432-483 | `exchange_halos(field,ctx,width)` | allocating halo-padded copy, X then Y (corners via Y stage), edge replication at physical boundaries | B | `MPI.Sendrecv!` x4 with `PROC_NULL` at edges; tags **201,202 (X), 203,204 (Y)**; neighbours only; ordering: X stage must complete before Y (Y sends padded columns incl. X halos). Allocates padded + 4 recv + 4 send strips per call. N-D (lead dims arbitrary). Constraint `width<=min(lx,ly)` (only nearest neighbour). **Boundary policy (edge replication) hardcoded**: FFNO choice, should be a parameter. |
| Parallel.jl:490-526 | `exchange_halos_vjp(padded_bar,tile,ctx,width)` | adjoint: halo cotangents returned to owner and added; at physical boundary the replicated edge receives the summed strip | B | `MPI.Sendrecv!` x4, tags **213,214 (Y first), 211,212 (X)**; reverse order of forward. Allocates `P=copy(padded_bar)`, strips, `zeros` per call, and the returned slice. |
| Parallel.jl:529-534 | `HaloWork{T}` | persistent buffers: padded `nz×(lx+2w)×(ly+2w)`, 4 X strips `nz×w×ly`, 4 Y strips `nz×(lx+2w)×w` | B | **3D only** (one lead dim), unlike the N-D allocating version. Allocated once per width (`ProductionGradients.jl:115-119`, dict keyed by +-width). |
| Parallel.jl:535-539 | `HaloWork(T,nz,lx,ly,width)` | constructor | B | |
| Parallel.jl:542-581 | `exchange_halos!(work,values,tile,ctx)` | in-place forward halo, same messages/tags 201-204 | B | Allocation-free. Same edge replication. |
| Parallel.jl:585-618 | `exchange_halos_vjp!(work,tile,ctx)` | in-place adjoint, tags 213,214,211,212; returns view of centre | B | Overwrites `work.padded`. Allocation-free. Uses `_add_strip_sum!`. |
| Parallel.jl:620-634 | `_add_strip_sum!` | add strip summed over its width into edge row/col | B | scalar loops; 3D-specific. |
| Parallel.jl:637-648 | `local_atmosphere(atm,tile)` | cut an `Atmosphere3D` to a tile (copies every field, `tile_frame`) | C | FFNO types (`Atmosphere3D`, `Grid3D`, `MagneticField3D`, `tile_frame`) in Parallel.jl -> move to FFNOML. Uses `_tile_array` (generic). |
| Parallel.jl:650 | `AbstractGPUCoordinator` | abstract type | C | |
| Parallel.jl:651-655 | `RootGPUCoordinator{F}` | launcher closure + launcher rank | M | Generic concept: "run `f` on root only, everyone waits, root's success/failure is relayed" (a *root-exec with status* primitive). GPU naming is FFNO. |
| Parallel.jl:662-669 | `_gpu_timeout` | env `FFNO_GPU_*` override | C | env-var names FFNO-specific. `context` unused. |
| Parallel.jl:671-676 | `_gpu_diagnostics_directory` | env `FFNO_GPU_DIAGNOSTICS_DIR` / `SLURM_JOB_ID` | C | |
| Parallel.jl:678-801 | `_launch_gpu_control!` | root opens TCP listener, bcast endpoint, barrier, peers connect & send rank, barrier, root runs launcher, root `serialize`s `(success,message)` to each peer socket, barrier, all throw on failure | M | Decomposition below (1.1). Primitives: `mpi_broadcast` (695), `barrier` (700,743,795); Sockets `listen/accept/connect`, `Serialization`. Ordering: bcast -> barrier -> accept/connect -> barrier -> launch -> notify -> barrier. Rationale (691-699): avoid holding an MPI collective open while root's launcher does long work (NCCL/Slurm). |
| Parallel.jl:803-824 | `launch_gpu!(coord,ctx,args...;diagnostics)` | serial fast path; optional diagnostics lifetime; wraps `_launch_gpu_control!` | M | Generic: root-exec-with-status wrapper. FFNO: diagnostics (`initialize_gpu_control_diagnostics` from `Diagnostics.jl`). Called **per forward and per JVP/VJP product** (section 5): every call opens/accepts P-1 TCP sockets and runs 3 barriers + 1 bcast. |

### 1.1 Decomposition of `_launch_gpu_control!` / `launch_gpu!` (M)
- Lines 694-701 (listen, bcast endpoint, barrier) -> generic `Bridge.side_channel_open(ctx)` (A).
- Lines 702-740 (accept with timeout / connect with retry, rank handshake `Int32`) -> generic (A); timeouts from options.
- Lines 741-744, 793-796 (pre/post barriers) -> generic (A).
- Lines 745-767 (root runs `launcher`, catches, relays `(success,message)`) -> generic `Bridge.root_exec_with_status(f, ctx)` (A); the callable is FFNO's.
- Lines 768-792 (peer waits with status timeout) -> generic (A).
- Lines 684-686, 701, 716, 739, 742-799 `diagnostic_*` calls -> make a hook/callback interface; FFNO's `GPUControlDiagnostics` stays in FFNOML (C).
- `_gpu_timeout`, `_gpu_diagnostics_directory` (env names) -> C.
- Alternative for the library: replace the TCP status relay with a non-blocking `MPI.Ibarrier`+`Test` poll or `MPI.Ibcast` of a status word (the TCP design exists because blocking collectives conflicted with NCCL launches; keep both strategies behind one API).

---------------------------------------------------------------------------------------------------------------------

## 2. DistributedForward.jl (828 lines) - every definition

| file:line | name | purpose | cat | notes |
|---|---|---|---|---|
| DistributedForward.jl:2-6 | `DistributedAtmosphere{T,A}` | local atmosphere + global grid + tile | C | FFNO struct; generic analogue = `DistributedField` collection. |
| :8 | `_field(a,tile,shape)` | wrap array as `DistributedField` | B | trivial adapter. |
| :10-44 | `distribute_atmosphere(T,root_atm,ctx)` | bcast metadata (grid, shape, optional-field flags), scatter each 3D field `(nz,nx,ny)` with `distribute_field` | M | Generic: `mpi_broadcast` of metadata (11-19) + N x `distribute_field` (22-36) -> `Bridge.scatter_fields(names, root_dict, shape)`. FFNO: field list/tags **301-316** (temperature 301, vx 302, vy 303, vz 304, vturb 305, pgas 306, rho 307, ne 308, z 309, Bx 310, By 311, Bz 312, logtau500 313, chi500 314, h_neutral 315, h_proton 316), `Grid3D`/`tile_frame` rebuild (39-42). Setup only (once per run). Allocating. Root throws at 12 *inside* bcast arg evaluation -> other ranks block in bcast (risk R2). |
| :47-69 | `gather_atmosphere(dist,ctx)` | allocating gather of all fields to root | M | Generic: N x `gather_field`. FFNO: field list, tags **321-336** (temperature 321 .. vturb 325, pgas 326, rho 327, ne 328, z 329, Bx 330, By 331, Bz 332, logtau500 333, chi500 334, h_neutral 335, h_proton 336), rebuild `Atmosphere3D`. Called at end of run but also **per forward** in `_predict_root!` (no mesh) and `SphericalRuntime.jl:307`, per linearization in `AnalyticJacobian.jl:177`, `MultiCameraRuntime.jl:861`. |
| :71-72 | `_GATHERED_FIELDS` | (name,tag) table | C | |
| :73-74 | `_same_fields(a::Atmosphere3D,b::Atmosphere3D)` | same optional-field presence | C | Name collides with `RankMeshDerivatives.jl:46` `_same_fields(key,inputs)` (different method; dispatch-dependent). |
| :79-95 | `gather_atmosphere!(dest,dist,ctx,scratch)` | in-place variant through scratch | M | Generic: loop of `gather_field!` with tags from table. FFNO: field table. Falls back to allocating on root if shapes differ (81). |
| :97 | `AbstractDistributedPopulationModel` | | C | |
| :98-100 | `LocalDistributedPopulationModel` | each rank predicts locally | C | |
| :104-111 | `RootDistributedPopulationModel{M}` | root model + levels + mesh + root-only packed-buffer cache `Dict{DataType,Vector}` | M | `packed` is generic persistent buffer pool (B) living in an FFNO struct. |
| :112-120 | `CompositeDistributedPopulationModel` | per-species dict | C | |
| :124-131 | `predict_distributed_populations!(...,::Local...)` | local predict; infeasible flag -> `allreduce_max` verdict | M | Generic: "collective verdict" (`Bridge.any_rank(flag)`) at 130. Rest D/C. |
| :133-134 | `predict_distributed_populations!(...,::Root...)` | dispatch to `_predict_root!` | C | |
| :138-164 | `_predict_root!` | gather atmosphere (once per forward via `shared`), root GPU predict, bcast infeasible flag, scatter populations with `distribute_levels!` tag **350** | M | Generic calls: `gather_atmosphere` (141), `launch_gpu!` (156), `mpi_broadcast` of Bool (157), `_distributed_levels!` (159). FFNO: model call, shapes `(nz,nx,ny,levels)`. Root allocates `populations` array **per forward** (147). |
| :168-172 | `_distribute_levels!` | get persistent root packed buffer, call `distribute_levels!` | B | buffer from `backend.packed` (grown once). |
| :173 | `_packed_buffer!(buffers,T,n)` | per-eltype grow-only buffer pool | B | Generic buffer pool -> `Bridge.BufferPool`. |
| :175-176 | `_rank_mesh_features` | predicate | C | |
| :182-216 | `_predict_from_rank_meshes!` | per-rank mesh features, `allreduce_max` timing, `gather_field!` tag **351** (6·nm per column), root GPU predict, bcast infeasible flag, `_distribute_levels!` tag **352**, map back to columns, `allreduce_max` timing | M | Generic: gather_field!, launch_gpu!, mpi_broadcast(Bool), distribute_levels!, allreduce_max(time). FFNO: feature count **6**, mesh. Buffers persistent via `_mesh_buffer` (PopulationMesh.jl:403). |
| :219-224 | `_gather_scratch` | largest-tile scratch | B | Generic "max tile size" (`Bridge.max_tile_length(tile,ctx)`); duplicated in 5 places (`ProductionGradients.jl:70`, `RankMeshDerivatives.jl:60`, `MultiCameraRuntime.jl:241,458`, `SphericalRuntime.jl:815`). |
| :227-234 | `_distributed_mesh_for!` | adaptive mesh extents via `allreduce_max`(top), `-allreduce_max(-bottom)` (min), `allreduce_min`(need) | M | Generic reductions; D the mesh logic. |
| :239-247 | `_population_model_order` | deterministic species order (env override must match on all ranks) | C | Determinism requirement for collective ordering. |
| :249-261 | `predict_distributed_populations!(..., ::Composite...)` | loop species, shared gather | C | |
| :263-271 | `HybridForwardWorkspace` | per-rank buffers | C | |
| :274-280 | `HybridForwardTimings` | | C | |
| :282-296 | `HybridForwardWorkspace(...)` ctors | allocate | C | |
| :302-312 | `HybridForwardModel` | | C | |
| :314-316 | `_distributed_observation!(::IdentityObservation)` | copy | D | |
| :318-330 | `_convolve_padded_owned` | 1D convolution of halo-padded 4D array along axis 3 or 4 | D | allocates `out` per call. |
| :332-342 | `_distributed_observation!(::GaussianPSFObservation)` | spectral conv, then `exchange_halos` (alloc) width rx, x conv, `exchange_halos` width ry, y conv | M | Generic: `exchange_halos` (B) x2, but exchanges **both axes** each time though one is used; per-forward allocations (spectral copy, padded, out). Layout `(nλ,nS,lx,ly)`. |
| :345 | `_LOG_INDENT` | global Ref | C | |
| :348 | `_forward_stage` | root log line | C | |
| :354-358 | `_churn_since` | GC stats, `allreduce_max` x2 | M | Generic "max over ranks" stats; 2 collectives per forward stage (5+ per forward). |
| :365-373 | `_run_phase(f,ctx,name)` | time a phase, `allreduce_max` x2 + churn | M | Generic "collective timed phase" (A-ish util). **If `f()` throws on one rank, the other ranks hang in the allreduce** (risk R2). |
| :376-379 | `_log_line` | root println | A | Generic "root logger". |
| :382-385 | `_log_section`, `_end_log_section` | | C | |
| :395-471 | `forward!` | collective forward: equilibrium, populations, synthesis, observation | C | MPI via callee + `allreduce_sum(same)==size` at 409 ("all ranks agree" -> `Bridge.all_ranks(flag)`). |
| :473 | `_array_bytes` | | D | |
| :480-508 | `distributed_memory_report` | `MPI.gather` of per-rank dict to root | M | Direct `MPI.gather` (499) -> generic `gather_rank_metadata`. FFNO field names. |
| :510-514 | `gather_spectrum` | `gather_field` of `(nλ,nS,nx,ny)` tag **360** | M | thin FFNO wrapper over generic gather. |
| :516-522 | `distribute_observation` | 3 x `distribute_field` tags **370,371,372** | M | idem; setup once. |
| :524-532 | `distributed_chi2` | local sum + `allreduce_sum` | M | Generic: global sum. Local loop D. |
| :537-559 | `distributed_regularization_penalty` | vertical terms (local + `allreduce_sum` x2 each), horizontal terms (`exchange_halos!` + local sums + `allreduce_sum` x4) | M | Generic: `exchange_halos!`, `allreduce_sum`. 2 scalar allreduces per vertical term and 4 per horizontal term (could be batched into one vector allreduce). FFNO: variable list, scales. |
| :563-574 | `_regularized_field!` | derived variables | D | |
| :576-579 | `_scaled_field!` | | D | |
| :581-584 | `_boundary_penalty` | | D | |
| :586-615 | `_vertical_penalty_loop` | | D | |
| :618-653 | `_vertical_penalty_grad!` | | D | |
| :659-675 | `_horizontal_sums` | owned forward differences using global index `first(tile.xrange)+i-1` | D | uses local->global mapping (generic helper candidate `global_index(tile,i,j)`). |
| :678-700 | `_vertical_penalty_grad` | | D | |
| :704-729 | `_add_field_cotangent!` | | D | |
| :732-753 | `_add_variable_cotangent!` | | D | |
| :762-791 | `distributed_regularization_vjp!` | vertical (allreduce_sum of lengths), horizontal: `exchange_halos!` -> local VJP into `_halo_work(work,-order)` -> `exchange_halos_vjp!` | M | Generic: forward halo + adjoint halo + `allreduce_sum`. Note `allreduce_sum(length(values))` per term per call is constant -> cacheable. |
| :794-801 | `_horizontal_counts` | | D | |
| :805-828 | `_horizontal_vjp!` | | D | |

---------------------------------------------------------------------------------------------------------------------

## 3. Other functions calling MPI directly (raw `MPI.` outside Parallel.jl)

| file:line | name | purpose | cat | notes |
|---|---|---|---|---|
| DistributedForward.jl:499 | `distributed_memory_report` | `MPI.gather` dict | M | see above. |
| FSDPService.jl:342-347 | `log_memory` | `MPI.gather` of per-rank `(host,rss,hwm,used,total)` NamedTuple to root | M | generic gather-metadata; FFNO service report after. |
| Gradients.jl:97-107 | `node_expansion_vjp` | local node-cotangent, then `MPI.Allreduce!(local_cotangent,MPI.SUM,comm)` | M | Generic in-place sum-allreduce of a replicated control-sized array (`Bridge.allreduce_sum!`). `local_cotangent` allocated per call (per gradient / LM product, per control spec). |
| Gradients.jl:181-184 | `probe_signs` | rank-seeded Rademacher vector | D | uses `context.rank` for stream seeding; result depends on rank decomposition. Allocates full array per call. |
| LMDebugDump.jl:38-49 | `_lm_dump_sums!` | per-column sums -> `gather_field!` (default tag **111**, 2D `(x,y)` layout); per-(λ,S) profile -> `MPI.Allreduce!` | M | Generic: gather_field!, allreduce_sum!. Persistent buffers (`LMDebugDump` struct, `scratch` = `allreduce_max(nx*ny)` at line 24). |
| LMDebugDump.jl:91-107 | `_lm_dump_model!` | `MPI.Allreduce!(dump.pair,SUM)` (2-vector) | M | idem. |
| MultiCameraRuntime.jl:281-291 | `_ray_fingerprint` | per-rank hash mixed with tile, `MPI.Allreduce(h,+,comm)` on `UInt64` | M | Generic "collective fingerprint" (`Bridge.collective_hash`); no `_assert_mpi_thread`. Called every `_rays_at!` (every JVP/VJP product). |
| ProductionGradients.jl:180-231 | `_distributed_spatial_vjp(output_bar,kernel,axis,dist,ctx;tag)` | adjoint of single-axis PSF conv: scatter into padded, send halo cotangents to owner via `MPI.Sendrecv!` (tags `tag`,`tag+1`), add, edge sum at physical boundaries | M | **Duplicate of `exchange_halos_vjp` restricted to one axis**. Generic part = single-axis adjoint halo exchange (lines 194-226). D part = scatter-convolution (185-193). Called with tag=710 (y: 710,711) and 712 (x: 712,713) from `observation_vjp!` at 248-249. Allocates `padded`, `local_bar`, strips, recv per call (per gradient/VJP product). |
| SphericalViews.jl:592-620 | `_send_units!(e,global_arrays,local_arrays;tag)` | root packs each ray unit's columns (irregular cell lists) and `MPI.Isend`s to every owner rank of the unit + `Waitall`; others `MPI.Recv!` per unit in unit order | M | Generic: irregular root-scatter of variable-length packed buffers to multiple owners (`Bridge.scatterv_to_owners`). D: `_pack_cells!/_copy_cells!/_unpack_cells!` layout. Tags 2101, 2111, 2112, 2121. Root send buffers `e.send[u]` grow-only persistent; `sent`/`requests` vectors allocated per call. |
| SphericalViews.jl:652-669 | `_column_exchange(e,tile)` | build sparse all-to-all plan: owner map of every (i,j) column, per-rank send/recv lists | B | Generic: plan for redistribution from 2D block tiles to an irregular work decomposition (`Bridge.RedistributionPlan`). Computed once (cached in `e.exchange`). `owner` is a full nx*ny Int matrix on every rank. |
| SphericalViews.jl:673-701 | `_exchange_columns!(e,cols)` | execute plan: threaded pack per destination, `MPI.Irecv!`/`MPI.Isend` all, `Waitall`, threaded unpack; self-messages served from own send buffer | M | Generic: sparse alltoallv (`Bridge.execute!(plan)`), tag **2131**. D: `_pack_column!`/`_unpack_column!` (logs, vertical flip). Buffers `sendbuf/recvbuf` persistent (resize! each call, no realloc after first). |
| SphericalViews.jl:728-749 | `_gather_spectra!(out,e,local;tag)` | root receives each piece's spectra in piece order (blocking `Recv!` into `e.buffer`), unpacks to per-detector arrays; owners `MPI.Send` | M | Generic: ordered gatherv of variable-length pieces. Tags 2102, 2113. |
| SphericalViews.jl:752-769 | `_scatter_spectra!(local,e,seeds;tag)` | reverse: root packs per piece and blocking `Send`; owner `Recv!` | M | Generic scatterv. Tag 2122. |
| SphericalViews.jl:973-1016 | `spherical_vjp!` | per unit: pipeline sum along contiguous owner ranks (`Recv!` from me-1, add pieces, `Send` to me+1, tag **2123**), last owner sends to root (tag **2124**), root folds in unit order | M | Generic: deterministic (bitwise reproducible) ordered segmented reduction over contiguous rank ranges (`Bridge.ordered_segment_reduce`). Assumes owners of a unit are contiguous ranks (`unit_ranks`, SphericalViews.jl:194). `live` Bool vector allocated per call. Deadlock-free only because all ranks walk units in the same global order. |
| Equilibrium.jl:517-522 | `_backend_comm` | context comm or `COMM_SELF` | A | `MPI.Initialized` check. |
| Equilibrium.jl:583-625 | `_prepare_hsemhs` | HSEMHS collective setup on comm; `HSEMHS.agree` two-stage error agreement; checks HSEMHS x-slab == tile, requires `decomposition==:x_slabs` multi-rank (594) | C | HSEMHS owns its own MPI (dup). `HSEMHS.agree` is a generic "agree on local failure" primitive living in HSEMHS - candidate to move into DistributedBridge. |
| Equilibrium.jl:663-680, 747-800 | `_fix_layer_scales!`, `reconstruct_equilibrium!` | `allreduce_max` zero-field verdict, HSEMHS solve | C | collective verdict pattern. |
| Equilibrium.jl:740 | `_given_ne_column_mass!` | `allreduce_sum(count(!isfinite,P))` verdict | C | |

---------------------------------------------------------------------------------------------------------------------

## 4. Rank-mesh / halo / derivative code ("rank mesh" grep)

`grep -i "rank.mesh|RankMesh|halo"`: `RankMeshDerivatives.jl` (whole file), `DistributedForward.jl:139,175-216`
(`_rank_mesh_features`, `_predict_from_rank_meshes!`), `ForwardTangents.jl:103`, `ProductionGradients.jl:105-119,
143,631`, halo code in `Parallel.jl:423-634`, `MatrixFreeResiduals.jl:53,83,124,184`,
`SphericalViews.jl:1044-1049` (detector `halo` = PSF half width, D, no MPI), `MainViewMesh.jl:130` (comment only).

| file:line | name | purpose | cat | notes |
|---|---|---|---|---|
| RankMeshDerivatives.jl:13-32 | `RankMeshDerivatives{T,W}` | persistent state per species: local mesh features `6×nm×lx×ly` (Float64), local pops `nm×lx×ly×L`, tangents Float32, cotangents `W`, 3 scratch vectors by eltype, root-only global arrays | M | Buffer ownership model is generic (root-only global arrays sized 0 elsewhere; one scratch per eltype). FFNO: feature count 6, mesh. Allocated once (log at 70). |
| :36 | `_population_wire_type` | element type sent over MPI (Float32 for FSDP) | C | mixed precision on the wire is a generic feature (send T as W). |
| :41-44 | `_rank_mesh_derivatives` | predicate with `mpi_broadcast` of a root-only Bool | M | **One serialized bcast per JVP/VJP product** (per CG iteration). Cacheable. |
| :46 | `_same_fields(key,inputs)` | compare cached inputs | D | name clash with DistributedForward.jl:73. |
| :51-87 | `_rank_mesh_state!` | collective cache check (`allreduce_max(current?0:1)`), allocate once, `mpi_broadcast` wire type, local features, `gather_field!` tag **870** (Float64, scratch64), root GPU predict via `launch_gpu!`, `distribute_levels!` tag **869** | M | Generic: collective cache-validity verdict, gather_field!, launch_gpu!, distribute_levels!. Buffer pool `backend.packed`. |
| :91-96 | `_rank_mesh_request` | root request atmosphere cache | C | |
| :98-113 | `_rank_mesh_jvp!` | local feature tangents -> `gather_field!` tag **874** (Float32, scratch32) -> root `population_jvp!` (launch_gpu!) -> `distribute_levels!` tag **875** (W) -> local back-map | M | Generic: gather (Float32) / root exec / scatter (W). D: tangent maps. |
| :115-132 | `_rank_mesh_vjp!` | local back-map VJP -> `gather_levels!` tag **876** (W) -> root `population_vjp_fixed_heights!` -> `distribute_field!` tag **877** (W, scratch) -> local column VJP | M | Generic: gatherv/scatter of 4D. |
| ProductionGradients.jl:56-75 | `PopulationExchange{T}` + ctor | persistent buffers; root-only global features `6×nz×nx×ny`, `nz×nx×ny`; `tilemax` scratch | M | generic buffer model + FFNO shapes. |
| ProductionGradients.jl:80-86 | `_packed_tiles` | root grow-only packed buffer | B | duplicate of `_packed_buffer!`. |
| ProductionGradients.jl:88-96 | `_exchange_populations` | root-only lazily allocated per level count | C | |
| ProductionGradients.jl:98-102 | `_gathered_atmosphere!` | in-place gather once per product | C | calls `gather_atmosphere!`. |
| ProductionGradients.jl:106-119 | `RegularizationWork`, `_halo_work` | per-width `HaloWork` cache (negative key = cotangent pad) | M | generic halo-workspace cache keyed by width (B); FFNO struct. Defined here but used in DistributedForward.jl (included earlier). |
| ProductionGradients.jl:618-625 | `predict_distributed_populations_vjp!(::Local...)` | allocates `feature_bar` and `z_bar` per call | D | |
| ProductionGradients.jl:627-645 | `predict_distributed_populations_vjp!(::Root...)` | `gather_levels!` tag **720**, gather atmosphere, root VJP via `launch_gpu!`, `distribute_field!` tags **721** (features `6×nz×lx×ly`), **722** (z) | M | Generic: gatherv/scatter/root-exec. |
| ProductionGradients.jl:684-691 | `_derived_pairing` | local dot + `allreduce_sum` | M | global dot (`Bridge.global_dot`). |
| ProductionGradients.jl:833 | (in `objective_gradient!`) | `allreduce_max(seconds::Vector)` | A | allocates result vector. |
| ForwardTangents.jl:101-118 | `predict_distributed_populations_jvp!(::Root...)` | `gather_field!` tags **871** (features), **872** (z), gather atmosphere, root JVP (launch_gpu!), `distribute_levels!` tag **873** | M | same pattern as VJP. |
| MatrixFreeResiduals.jl:50-~84 | `_horizontal_residual_map` | allocating `exchange_halos` + residuals; transpose via `exchange_halos_vjp` (allocating) | M | Generic halo ops; **allocating per call** (used in `_distributed_residual_blocks`, line 105, and 172 per LM linearization/product). Only allocating halo users besides PSF. |
| MatrixFreeResiduals.jl:120-128,180-190 | block JVP/VJP | `exchange_halos!` / `exchange_halos_vjp!` with `_halo_work` | M | allocation-free halo. |

---------------------------------------------------------------------------------------------------------------------

## 5. Remaining call sites of Parallel.jl / DistributedForward.jl API (all files)

(From grep; "per-iter" = executed at least once per LM/L-BFGS iteration or per JVP/VJP product.)

| API | call sites | notes |
|---|---|---|
| `mpi_broadcast` | AnalyticJacobian.jl:151 (bcast of **gathered global spectral array** - root gather then serialized bcast = an allgather via pickling), :177 (bcast of **whole gathered atmosphere object**), Diagnostics.jl:113, Execution.jl:525,561,590,616, DistributedForward.jl:11,157,205, GivenPopulations.jl:353, FSDPService.jl:455, LevenbergMarquardt.jl:59,269,341, MatrixFreeLM.jl:2 (`_control_dot`: root decides dot, per CG iteration), :250,286,349,371,377,412,416 (per-iter decisions), MultiCameraRuntime.jl:259, :853 (bcast of **whole root observation object**), :857,862, RankMeshDerivatives.jl:42 (per product), :63, Solvers.jl:696,715,724,793, ScalableSolvers.jl:83,88,397,421,426,430,444,486, SphericalRuntime.jl:764,770, SphericalViews.jl:555 (bcast of ray decomposition object) | "root decides, all follow" pattern for replicated optimizer state. Several large serialized bcasts (AnalyticJacobian, MultiCameraRuntime:853, SphericalViews:555) should use typed `MPI.Bcast!`/`Allgatherv`. |
| `allreduce_sum` | DistributedForward.jl:409,531,545,554,555,768,782, Equilibrium.jl:740, Gradients.jl:190, MatrixFreeResiduals.jl:65,96,272,316, MultiCameraRuntime.jl:761, ProductionGradients.jl:690, Solvers.jl:300,323,447, SphericalRuntime.jl:328,407 | |
| `allreduce_max` | DistributedForward.jl:130,190,211,230,356,368,369, Gradients.jl:298, Equilibrium.jl:669,767, LMDebugDump.jl:24, ProductionGradients.jl:833, RankMeshDerivatives.jl:57, SphericalRuntime.jl:263,407 | `-allreduce_max(-x)` used as min at DistributedForward.jl:230, Gradients.jl:298 although `allreduce_min` exists (only used at DistributedForward.jl:232; not exported). |
| `barrier` | Diagnostics.jl:115, ScalableSolvers.jl:155, Solvers.jl:655 (+ Parallel.jl internal) | (grep also matched unrelated identifiers) |
| `gather_field` (alloc) | DistributedForward.jl:50,512, AnalyticJacobian.jl:150, Execution.jl:537 | |
| `gather_field!` | DistributedForward.jl:84,89,193, ForwardTangents.jl:106,107, LMDebugDump.jl:44, MultiCameraRuntime.jl:306,309,363,366,421,424,471,478, RankMeshDerivatives.jl:77,103, SphericalRuntime.jl:330,436,503 | |
| `distribute_field` (alloc) | DistributedForward.jl:22-36,518-520 | setup only |
| `distribute_field!` | MultiCameraRuntime.jl:331,334,389,392,441,446,473,480, ProductionGradients.jl:642,643, RankMeshDerivatives.jl:129, SphericalRuntime.jl:428,538 | |
| `distribute_levels!` / `gather_levels!` | DistributedForward.jl:171, ForwardTangents.jl:116, RankMeshDerivatives.jl:84,110,121, ProductionGradients.jl:633 | |
| `exchange_halos` / `_vjp` (alloc) | DistributedForward.jl:338,340, MatrixFreeResiduals.jl:53,83 | per forward / per residual map |
| `exchange_halos!` / `_vjp!` | DistributedForward.jl:551,780,786, MatrixFreeResiduals.jl:124,184 | |
| `HaloWork` | ProductionGradients.jl:117 | |
| `_rank_at` | ProductionGradients.jl:196,212 | |
| `tile_for_rank` / `process_grid` (max-tile idiom) | DistributedForward.jl:222, MultiCameraRuntime.jl:241,458, ProductionGradients.jl:71, RankMeshDerivatives.jl:61, SphericalViews.jl:658, SphericalRuntime.jl:815 | |
| `launch_gpu!` / `RootGPUCoordinator` | DistributedForward.jl:145-156,195-204, ForwardTangents.jl:110-115, FSDPService.jl:439,457-460, ProductionGradients.jl:635-641, RankMeshDerivatives.jl:78,104,123 | per forward, per JVP/VJP product (TCP connect + 3 barriers each) |
| `abort_on_rank_failure` | DefaultModelFactory.jl:48,58,74, Execution.jl:575,660 | |
| `initialize_parallel` / `finalize_parallel!` | Execution.jl:753 / :769 | |
| `parallel_provenance` | Execution.jl:600,652 | |
| `local_atmosphere` (the Parallel.jl function) | no caller in src (the many grep hits are the `distributed.local_atmosphere` *field*); used only by test/parallel_runtime.jl:15 and test/column_height_input.jl:44 | exported; move to FFNOML with its tests. |
| `MPI.gather`-style metadata | DistributedForward.jl:499, FSDPService.jl:347, Parallel.jl:132 | |

MainViewMesh.jl, PopulationMesh.jl, ScalableSolvers.jl (beyond bcast/barrier), MatrixFreeLM.jl (beyond bcast): **no
direct MPI**, no halo, no scatter/gather; PopulationMesh.jl:403 `_mesh_buffer` is the persistent buffer store used by
the rank-mesh path (D/C).

---------------------------------------------------------------------------------------------------------------------

## 6. Tag map (all literal values)

| Tags | Owner | Primitive |
|---|---|---|
| 110 / 111 | defaults of `distribute_field(!)`, `distribute_levels!` / `gather_field(!)`, `gather_levels!` | Send/Recv, Isend/Irecv. **LMDebugDump.jl:44 relies on default 111.** |
| 201, 202, 203, 204 | `exchange_halos(!)` X-left, X-right, Y-up, Y-down | Sendrecv |
| 211, 212, 213, 214 | `exchange_halos_vjp(!)` | Sendrecv |
| 301-316 | `distribute_atmosphere` | Send/Recv |
| 321-336 | `gather_atmosphere(!)` (`_GATHERED_FIELDS`) | Send/Recv |
| 350, 351, 352 | `_predict_root!` scatter, rank-mesh gather, rank-mesh scatter | |
| 360 | `gather_spectrum` | |
| 370, 371, 372 | `distribute_observation` | |
| 710/711, 712/713 | `_distributed_spatial_vjp` (y, x) | Sendrecv |
| 720, 721, 722 | Root population VJP gather/scatter | |
| 779, 781.. (780+offset) | `_gather_populations` (Execution.jl:543,548) | |
| 867 | `_gather_spectral_array` (AnalyticJacobian.jl:150) | |
| 869, 870, 874, 875, 876, 877 | RankMeshDerivatives | |
| 871, 872, 873 | Root population JVP (ForwardTangents.jl) | |
| 1600+i, 1640+l, 1660+i, 1690+l | MultiCamera `_update_rays!` | **ranges overlap if fields>40 or levels>20** (e.g. 1640+l vs 1660+i) |
| 1700+i, 1740+l, 1760+i, 1790+l | MultiCamera `synthesis_jvp!` | idem |
| 1840+i, 1880+l, 1900+i, 1940+l | MultiCamera `synthesis_vjp!` | **1900+i (i=1..4) collides with 1901-1904** |
| 1901, 1902, 1903, 1904 | Camera observation forward/transpose | |
| 2101, 2102, 2111, 2112, 2113, 2121, 2122, 2123, 2124, 2131 | SphericalViews | |
| 2201, 2202, 2203, 2205, 2206, 2207 | SphericalRuntime | |
| (HSEMHS internal) | on its duplicated comm | isolated |

Collisions are presently harmless (each exchange completes before the next starts, same src/dst order on all ranks),
so tags carry no semantic separation. DistributedBridge should either (a) `Comm_dup` a communicator per subsystem and
use a single tag, or (b) allocate tag blocks from a registry; it must not inherit the magic numbers.

---------------------------------------------------------------------------------------------------------------------

## 7. Domain decomposition and index mapping

1. **2D block decomposition of the (x,y) plane** (`Parallel.jl:163-205`): process grid `(px,py)`; rank -> coords
   `cx=rank%px, cy=rank÷px` (x fastest); each axis split by `_axis_partition` (balanced, first `r` parts +1).
   - `:cartesian_2d` (default): near-square grid matching domain aspect ratio (2D pencil in x,y; the vertical axis z
     is never decomposed: every rank owns full columns).
   - `:x_slabs`: `(nranks,1)`, full y per rank (1D slab in x). **Required by HSEMHS for multi-rank runs**
     (`Equilibrium.jl:594-595,604-607`) - so production is effectively 1D slab; 2D tiles only for non-HSEMHS backends.
   - Local->global: `gi = first(tile.xrange)+i-1`, `gj = first(tile.yrange)+j-1` (written inline at
     DistributedForward.jl:662,797,807, MatrixFreeResiduals.jl:56, SphericalViews.jl:664-666). No helper.
   - Array layouts: column-major `(nz, x, y)` for atmosphere fields; `(nz, x, y, levels)` populations; `(6, nz|nm, x, y)`
     features; `(nλ, nStokes, x, y)` spectra; `(x, y)` debug maps. `distribute_field(!)`/`gather_field(!)`/halo: x,y are
     the **last two** axes. `distribute_levels!`/`gather_levels!`: x,y are axes **2,3** of a 4D array (levels last).
     `HaloWork`: strictly 3D `(nz,x,y)`.
   - Halos: width <= min(lx,ly) (nearest neighbour only), non-periodic, edge replication at physical boundary.
2. **Irregular ray-work decomposition** (spherical views; `SphericalViews.jl:186-196,336ff`): root computes
   `decompose_rays` (units of mesh cells + ray pieces, weighted by cost), bcasts the object; each rank holds a contiguous
   range of pieces; a unit's owners are a contiguous rank range. Data movement from the 2D tiles to units:
   `_exchange_columns!` (sparse all-to-all, plan cached) or root `_send_units!`; results back by root gatherv
   (`_gather_spectra!`) or ordered pipeline reduce (`spherical_vjp!`).
3. **Root-centralized**: FFNO (GPU) inputs/outputs live on root at global size (`(6,nm,nx,ny)`, `(nz,nx,ny,L)`): gather ->
   root compute -> scatter. The multi-camera ray sampling is also root-centralized (`MultiCameraRuntime.jl:302-339`).
4. **Replicated**: optimizer controls/parameters on every rank, kept consistent by root bcast of decisions; control
   VJP reduced by `Allreduce!` (Gradients.jl:104).

---------------------------------------------------------------------------------------------------------------------

## 8. Allocation behaviour (per LM iteration / per product)

Allocation-free after first use: `gather_field!`, `distribute_field!` (data path), `exchange_halos!`,
`exchange_halos_vjp!`, `_exchange_columns!` (after first resize), rank-mesh state, MultiCamera caches,
`PopulationExchange`, `DerivativeBuffers`, LMDebugDump.

Allocating on hot paths:
- `distribute_levels!`/`gather_levels!`: `_level_layout` O(P) vectors + `requests` per call (every forward, product).
- `mpi_broadcast`: serialization per call; MatrixFreeLM `_control_dot` per CG iteration; `_rank_mesh_derivatives` per product.
- `launch_gpu!`: TCP listener/sockets, `Set`, `serialize` per call (per forward and per JVP/VJP product).
- `_distributed_observation!(GaussianPSF)`: `copy(intrinsic)`, 2 allocating `exchange_halos`, 2 `_convolve_padded_owned` outputs per forward.
- `_distributed_spatial_vjp`: `padded`, `local_bar`, strips per gradient/VJP.
- `_horizontal_residual_map`: allocating halo + transpose.
- `_predict_root!` (no mesh path): root allocates global populations array per forward (147) + `gather_atmosphere` (allocating) per forward.
- `node_expansion_vjp`: `local_cotangent` per call; `probe_signs`: full array per call.
- `allreduce_*` with arrays (e.g. `allreduce_max(seconds)`) allocate result.
- `_send_units!`: `sent`, `requests`; `spherical_vjp!`: `live`.
- `SphericalRuntime.jl:307`: allocating `gather_atmosphere` + `_gather_populations` (permutedims x2) per forward on native grids without mesh.
- `AnalyticJacobian.jl:150-177`: allocating gathers + serialized bcast of global arrays per dense linearization.

---------------------------------------------------------------------------------------------------------------------

## 9. File dependencies and cycles (single module; `include` order in `FFNOInversion.jl:20-83`)

Include order: Types(20) ... Parallel(30) -> Diagnostics(31) -> ... PopulationModels(35) -> PopulationMesh(36) ->
MainViewMesh(37) ... Synthesis(46) ... Observations(48) ... ForwardModel(52) -> Objectives(53) -> Regularization(54) ->
**DistributedForward(55)** -> GivenPopulations(56) -> **Equilibrium(57)** -> FSDPService(58) -> Solvers(59) ->
Gradients(60) -> **ProductionGradients(61)** -> ScalableSolvers(62) -> AnalyticJacobian(63) -> ForwardTangents(64) ->
**RankMeshDerivatives(65)** -> ... LMDebugDump(72) -> MatrixFreeLM(73) -> IO(74) ... Execution(77) ->
DefaultModelFactory(78) -> MultiCameraRuntime(79) -> SphericalSynthesis(80) -> SphericalViews(81) -> SphericalRuntime(82).

Parallel.jl depends on: `MPI`, `Sockets`, `Serialization`, `TOML`, `LinearAlgebra`, `FFTW`; **Types.jl**
(`Atmosphere3D`, `Grid3D`, `MagneticField3D`, `tile_frame` in `local_atmosphere`); **Diagnostics.jl** (included *after*:
`set_diagnostic_context!`, `diagnostic_checkpoint!`, `diagnostic_event!`, `diagnostic_location`,
`record_diagnostic_failure!`, `stop_diagnostics!`, `initialize_gpu_control_diagnostics`).

Cycles (resolved only by Julia late binding inside one module; must be broken for extraction):
1. **Parallel.jl <-> Diagnostics.jl**: Parallel calls diagnostics functions; `initialize_gpu_control_diagnostics`
   (Diagnostics.jl:111-116) calls `mpi_broadcast`, `isroot`, `barrier`.
2. **DistributedForward.jl <-> ProductionGradients.jl**: DF uses `RegularizationWork`, `_halo_work` (defined in PG,
   included later); PG uses `DistributedAtmosphere`, `gather_atmosphere!`, `_population_model_order`, `_forward_stage`,
   `_rank_mesh_derivatives` (RMD).
3. **DistributedForward.jl <-> Equilibrium.jl**: DF calls `reconstruct_equilibrium!`; Equilibrium uses
   `DistributedAtmosphere`, `_forward_stage`, `_log_line`.
4. **DistributedForward.jl <-> RankMeshDerivatives.jl <-> ProductionGradients/ForwardTangents**: RMD uses
   `_rank_mesh_features`, `_distributed_mesh_for!`, `_packed_buffer!`, `_log_line` (DF); PG/FT call RMD.
   Plus the `_same_fields` method-name overlap (DF:73 vs RMD:46).
5. **DistributedForward.jl -> MultiCameraRuntime.jl / SphericalRuntime.jl (method extension)**: `_distributed_observation!`
   and `synthesize!` get methods for `CameraObservation`/`MultiViewSynthesizer` in later files.
6. **DistributedForward.jl -> PopulationMesh.jl** (`_mesh_buffer`, `_mesh_features!`, `_mesh_predict!`,
   `_mesh_to_columns!`, `_adaptive_*`, `_set_mesh!`, `_spline_pool`) - one-way.

A clean DistributedBridge must depend on **none** of: Types.jl, Diagnostics.jl, PopulationMesh, Atmosphere3D.

---------------------------------------------------------------------------------------------------------------------

## 10. Proposed DistributedBridge (Julia) surface, from the A/B rows

- `BridgeContext` (rank, size, root, comm, owns_mpi, initializing_thread, enabled) + `init_bridge(;comm=MPI.COMM_WORLD,
  threadlevel=:funneled, root=0, enabled)`, `finalize_bridge!`, `assert_mpi_thread`, `abort_on_failure(exc,bt,ctx;prefix)`.
- Collectives: `barrier`, `broadcast_object`, typed `broadcast!`, `allreduce_sum/max/min` (+ in-place `!` and batched
  vector variants), `any_rank(flag)`, `all_ranks(flag)`, `root_decides(f)`, `gather_objects`, `collective_hash`,
  `max_over_ranks_timing`.
- Decomposition: `Tile2D`, `axis_partition`, `process_grid(nranks,nx,ny;kind,min_columns)`, `tile_for_rank`,
  `local_tile`, `all_tiles` (cached), `max_tile_length`, `global_index`, `neighbour_rank`.
- Redistribution: `scatter_field[!]`, `gather_field[!]` (trailing x,y), `scatter_levels!`/`gather_levels!`
  (generalise to "decomposed axes (a,b) of an N-D array"), cached `LevelLayout`, `BufferPool` (per-eltype grow-only),
  eltype check scratch vs payload; optional `MPI.Scatterv!/Gatherv!` backend.
- Halo: `HaloWork{T,N}` (N-D), `exchange_halos!`, `exchange_halos_vjp!`, single-axis variants (to replace
  `_distributed_spatial_vjp` halo part), boundary policy parameter (`:replicate` default, `:zero`, `:periodic`),
  tag/comm configurable.
- Irregular: `RedistributionPlan` + `execute!` (from `_column_exchange`/`_exchange_columns!` with pack/unpack callbacks),
  `scatterv_to_owners` (from `_send_units!`), ordered `gatherv/scatterv` of pieces, `ordered_segment_reduce`
  (from `spherical_vjp!` lines 993-1014).
- Root exec: `root_exec_with_status(f, ctx; side_channel=:tcp|:mpi, timeouts, hooks)` (from `_launch_gpu_control!`).
- Failure agreement: `agree(f, ctx)` (two-stage local-error agreement, today in HSEMHS).

---------------------------------------------------------------------------------------------------------------------

## 11. Risks

- **R1 COMM_WORLD hardcoded** (`Parallel.jl:87,91`): library must take a communicator; HSEMHS dups whatever it gets.
- **R2 Hangs on single-rank exceptions outside `abort_on_rank_failure` scopes**: `run_inversion_files!` read phase
  (`Execution.jl:755`, root-only `read_inversion_inputs` inside `_run_phase` whose `allreduce_max` the others enter),
  `distribute_atmosphere` (`Execution.jl:567`, root throws while evaluating the bcast argument at
  `DistributedForward.jl:12`), `_run_phase` generally, and `finalize_parallel!` in `finally` (`Execution.jl:769`)
  calling `MPI.Finalize` on a rank whose peers are still in a collective.
- **R3 Root == GPU launcher** conflation in `ParallelContext.root`; options carry GPU fields.
- **R4 Tag collisions** (MultiCamera 1900+i vs 1901-1904; 1640+l vs 1660+i when levels>20); safe today only by strict
  sequential completion. Any move to overlap/nonblocking will break.
- **R5 No eltype check** between `scratch` and payload in `gather_field!`/`distribute_field!` (and packed buffers in
  `*_levels!`); mismatched types give MPI truncation errors or reinterpretation. RankMeshDerivatives handles this by hand
  with three scratch vectors.
- **R6 Contiguity**: non-root `MPI.Recv!(destination)` / `MPI.Send(values)` require dense contiguous arrays; callers pass
  `@view(P[:,:,:,l])` (contiguous) - a generic API must check `Base.iscontiguous` or pack.
- **R7 Thread guard missing** on direct MPI calls in `SphericalViews.jl` and `MultiCameraRuntime.jl:289`; `threadid()`
  check itself is weak under task migration.
- **R8 Per-product overhead**: `launch_gpu!` (TCP accept of P-1 sockets + 3 barriers + bcast) and serialized bcasts per
  JVP/VJP product (CG iterations) - scaling cost with P.
- **R9 Large serialized bcasts** (`AnalyticJacobian.jl:151,177`, `MultiCameraRuntime.jl:853`, `SphericalViews.jl:555`)
  and root-centralized O(global) memory (root gathers whole atmosphere/populations).
- **R10 Duplicate halo logic**: `_distributed_spatial_vjp` reimplements the adjoint halo; forward PSF uses 2-axis halo
  for a 1-axis conv; two halo implementations (allocating N-D, in-place 3D) with the same tags.
- **R11 Hidden decomposition coupling**: `tile_for_rank` default grid is cartesian, not the configured one; HSEMHS
  requires x_slabs; `spherical_vjp!` requires owners of a unit to be contiguous ranks; `probe_signs` depends on rank count.
- **R12 Edge-replication boundary policy** baked into generic halo and adjoint.
- **R13 Cycles** (section 9) mean extraction requires first moving `local_atmosphere`, GPU diagnostics hooks, and
  `RegularizationWork`/`_halo_work` out of the generic files.
- **R14 Finalize ordering**: backends owning dup'd comms must be closed before `finalize_parallel!`
  (`Parallel.jl:98-99`); `close_model_resources!` is collective, so a rank that aborted skips it - fine with Abort, but a
  library must document "close before finalize".
