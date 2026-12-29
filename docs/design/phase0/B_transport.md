# Transport audit: the FFNOML Julia <-> Python socket service

Repository: FFNOML (github.com/harshmathur1990/FFNOML) at `c11f13b` (PR #145 merged on top of PR #146, `8b9a317`).
This is a read-only audit. Paths are relative to the repository root. `J:` is `FFNOInversion.jl/src/FSDPService.jl` and `P:` is `ffno/service/fsdp_service.py`, unless another file is named.

Category key: **A** generic communication infrastructure (moves to DistributedBridge). **B** generic distributed numerical operation. **C** application orchestration (stays in FFNOML). **D** scientific computation. **M** mixed (the split is given).

---

## 1. Wire protocol (as implemented)

### 1.1 Topology and transport
- There is one TCP connection, from Julia MPI rank 0 (client) to Python service rank 0 (server). Python rank 0 binds `service.bind_host` (default `0.0.0.0`) and `service.port` from the TOML manifest. It sets `SO_REUSEADDR`, calls `listen(1)`, and **accepts once** (P:256-268). It sets `TCP_NODELAY` on the server side only (P:267). The Julia side keeps Nagle on and calls `flush` explicitly.
- Julia writes the manifest before the launch (J:222-233). The client picks the port itself: either `FFNO_FSDP_SERVICE_PORT`, or `_available_service_port()`, which binds port 0, reads the port number and closes the socket (J:217-220). This is a TOCTOU race: another process can take the port before the service binds it.
- The other Python ranks never touch the socket. Rank 0 relays commands to them over a **gloo** `command_group` (P:59-65, P:495). Bulk data goes over the **default** process group, which is NCCL on GPUs and gloo on CPUs (P:115-131).
- The other Julia ranks never touch the service socket. Every FFNO call is wrapped in `launch_gpu!(RootGPUCoordinator(...))` (`Parallel.jl:803-824`). That call builds a separate, **per-call** TCP control plane, described in §3.6.

### 1.2 Framing
- **Control lines** are ASCII/UTF-8 text with space-separated fields, terminated by `\n`. Julia writes them with `println` and reads them with `readline`. Python reads them with `makefile("rb", buffering=0).readline()` followed by `.strip().split()` (P:268-269, P:280-285).
- **Binary payloads** follow a control line immediately. There is no length prefix and no per-array header: each side computes the byte count from the shape in the control line (`4·prod(shape)`).
  - The element type is always **float32**. Python reads and writes it as explicit little-endian `"<f4"` (P:40, P:53). Julia writes native `Float32` with no byte-order conversion (J:88-97). Julia therefore assumes a little-endian host.
  - Element order is **column-major (Fortran) linear order**. Julia writes `vec(value)` (J:89). Python reshapes with `order="F"` (P:48) and sends `ravel(order="F")` (P:56).
  - Julia sends a `Float32` array straight from its own memory (J:89). Any other element type, such as `Float64` `z` or tangents, is converted through a reusable chunk of 4 Mi elements (16 MiB) (J:87-97). Receiving goes through the same kind of chunk and converts into the destination's element type (J:100-109).
- Scalars (`dx`, `dy`) travel as **text**. Julia interpolates `Float32` values from `_spacing` (`PopulationModels.jl:63-69`) and Python parses them with `float()` (P:330-331). **Latent bug, unverified because Julia is not installed here:** Julia prints large or small `Float32` values with an `f` exponent (for example `1.0f6`), and Python's `float()` rejects that. Spacings of about 1e6 m or more, or about 1e-5 or less, would crash the service with `ValueError`. Typical values such as `48000.0` are safe.

### 1.3 Handshake and version
| dir | bytes | code |
|---|---|---|
| C→S | `HELLO <token>\n` | J:243, P:269-271 |
| S→C | `READY <PROTOCOL_VERSION> <world> <n_models> FFNO_PASSES\n` | P:272, P:31 (`PROTOCOL_VERSION = 2`) |

- The token is `"$(getpid())-$(time_ns())"`, generated in J:281 and passed to the server only through the manifest.
- On a bad token, Python raises `RuntimeError` on **rank 0 only** (P:271). The other ranks are already blocked in `broadcast_command`, so the service dies by teardown instead of answering. No `ERR` line is sent.
- The client requires exactly 5 fields, `fields[2]==2`, `world>=1` and `fields[5]=="FFNO_PASSES"` (J:245-250). It ignores `n_models`.
- There is **no negotiation**. The version is one exact integer, the server never learns the client's version, there is no capability list, and the client never sees the server's model list (it relies on its own manifest).
- The handshake loop retries `connect` plus HELLO every 0.2 s until `timeout_seconds` (default 180; `DefaultModelFactory.jl:54` passes `max(180, gpu_connect_timeout_seconds)`). It aborts early if the launcher process has exited (J:235-258).

### 1.4 Commands
The fixed request header is `OP name nz nx ny levels dx dy [FLAGS...]`: 8 positional fields, then flags (P:313-331). Flags are parsed as a set on the server. Duplicate flags, unknown flags, or `FIXED_HEIGHTS` on anything other than VJP are rejected (P:316-318).

| OP | request payload (in order) | reply line | reply payload | code |
|---|---|---|---|---|
| `PREDICT` | `features f32[6,nz,nx,ny]`, `z f32[nz,nx,ny]` (both omitted with `SAME_INPUTS`) | `OK PREDICT nz nx ny levels` | `f32[nz,nx,ny,levels]` | J:123-146; P:369-381 |
| `JVP` | features, z (unless `SAME_INPUTS`), then `feature_dot f32[6,nz,nx,ny]` | `OK JVP nz nx ny levels` | `f32[nz,nx,ny,levels]` | J:189-215; P:382-396 |
| `VJP` | features, z (unless `SAME_INPUTS`), then `population_bar f32[nz,nx,ny,levels]` | `OK VJP nz nx ny levels` | `feature_bar f32[6,nz,nx,ny]`, then `z_bar f32[nz,nx,ny]` unless `FIXED_HEIGHTS` | J:148-187; P:397-423 |
| `MEMORY` | none | `OK MEMORY n` | n text lines `host local_rank peak_alloc reserved total` (int bytes) | J:301-313; P:295-309 |
| `SHUTDOWN` | none | `BYE` | none; the service exits | J:388-392; P:291-294 |
| (EOF) | the client closed | none | internal pseudo-command `DISCONNECT`; the service exits | P:281-282 |

- Julia always emits `FIXED_HEIGHTS` before `SAME_INPUTS` (J:165-166). The server does not care about the order.
- **Shape validation.** Julia checks its own arrays against the atmosphere and the metadata before sending (J:126-129, 152-159, 192-197). The server checks `nx >= world` (P:323) and `levels == len(level_names)` (P:328). The model name must be in `backends` (P:320). The array sizes themselves cannot be validated because they are implied by the header.
- **Reply validation.** `_service_response` (J:112-121) requires `OK`, an echo of the op name, and the trailing integers to equal `(nz,nx,ny,levels)`. The VJP reply also echoes the *population* shape, not the shapes of the arrays it returns. The reply shape is only a header echo.
- **Post-checks** in transport code (application semantics): PREDICT requires every value finite and `> 0` (J:140-141). JVP and VJP require finite values (J:178-179, 213).

### 1.5 Request ids and input reuse
- There are **no request ids** and no pipelining. Exchanges are strictly synchronous request/reply, serialised by `service.lock::ReentrantLock` (J:134, 164, 202, 303).
- **Input reuse** (`SAME_INPUTS`):
  - Julia keeps a process-wide atomic counter, `next_inputs_version()` (J:61-64). A caller arms a one-shot key with `set_population_inputs_key!(model,key)` (J:65).
  - `_take_inputs_key!` (J:79-82) clears `inputs_key` and returns `same = key!==nothing && key===model.sent_key`. `sent_key` is updated only after a successful reply (J:145, 177, 212).
  - Key producers: `PopulationMesh.jl:541` reuses `last_version` when the new mesh features are content-equal (`held==f`) to the held features, and otherwise takes a new version. `PopulationMesh.jl:627,699` (VJP and JVP at the last prediction's features) and `RankMeshDerivatives.jl:106,125` (`s.version`, the last forward's key) also set keys. `MainViewMesh.jl:32` forwards the key.
  - On the server, `held_inputs[name] = ((nz,nx,ny), features_local, z_local)` is set whenever a request carries inputs (P:277, P:365). A `SAME_INPUTS` request checks **only the shape** (P:333-336). Content correctness rests entirely on Julia's key.
  - **Identity coupling, which must be preserved:** `ServiceModel._run` decides "same linearisation" with `held[0] is features and held[1] is z_local` (`service_model.py:100`). Only the identical numpy objects from `held_inputs` keep a JVP and VJP pair on one execution path, resident or streamed. The two paths agree only to float32 precision, which would break the adjoint pairing. A generic input cache must therefore hand back the **same objects**, or expose a stable handle the application can compare.
  - The cache is held per model name, with no eviction. A new request with inputs replaces it. Memory cost is one set of local slabs per model per rank.

### 1.6 Errors
- **No error reply exists.** Every server-side failure, including invalid commands, unknown models, shape-rule violations and compute exceptions, raises out of `serve`. `main` prints `FFNO_FSDP_SERVICE_FAILURE rank=…` with the traceback to stderr and re-raises (P:499-507), tears down the process groups and the process exits.
- Julia sees EOF. `readline` returns `""`, which gives `"truncated FSDP service response… during $operation"` (J:113-115). If the server died while Julia was still writing, Julia gets a socket write `IOError` instead.
- Julia handles `fields[1]!="OK"` as `"FSDP service returned: …"` (J:116), but the server never sends such a line.
- Validation errors such as a bad flag, an unknown model, `nx<world` or a level mismatch are raised **identically on every rank**, because the command was broadcast first, so teardown stays consistent. Errors on **rank 0 only** leave the other ranks blocked in collectives: a bad token (P:271), `EOFError` in `read_array` (P:46), and socket send errors.

### 1.7 Shutdown
- Julia's `close_fsdp_service!` (J:381-419) is idempotent through `closed`. It sends `SHUTDOWN`, expects `BYE`, closes the socket, then waits up to `FFNO_FSDP_SHUTDOWN_TIMEOUT` (default 60 s) for the launcher process. After that it sends SIGTERM, waits 10 s, then SIGKILL. It closes the log stream in `finally`. Problems are returned and `@warn`ed, never thrown.
- The collective wrapper `_close_fsdp_services_collectively!` (J:454-463) broadcasts the service count, then runs one `launch_gpu!` per service. `close_model_resources!` (`Execution.jl:673-686`) always attempts both the population and the equilibrium close.
- Python, on `SHUTDOWN` or `DISCONNECT`: rank 0 sends `BYE` (only for SHUTDOWN). Every rank breaks out of the loop, closes the socket objects and calls `dist.barrier()` on the default group (P:291-294, 438-444). `main.finally` then destroys the command group and the default group (P:508-516).

### 1.8 Timeouts
| where | value | code |
|---|---|---|
| Julia connect/handshake | `timeout_seconds` (180 s, or `max(180, gpu_connect_timeout_seconds)`) | J:235-258, `DefaultModelFactory.jl:54` |
| Julia per-request read/write | **none**: `readline` and `unsafe_read` block forever | J:112-121 |
| Julia shutdown | `FFNO_FSDP_SHUTDOWN_TIMEOUT` (60 s), then SIGTERM, 10 s, SIGKILL | J:381-411 |
| Julia per-call control plane: accept/connect | `FFNO_GPU_CONNECT_TIMEOUT` / `gpu_connect_timeout_seconds` (30 s) | `Parallel.jl:680-681, 707-737` |
| Julia per-call control plane: status wait | `FFNO_GPU_STATUS_TIMEOUT` / `gpu_status_timeout_seconds` (**0, disabled**) | `Parallel.jl:682-683, 772-788`; defaults `Parallel.jl:12-13` |
| Python command broadcast (gloo `command_group`) | `FFNO_FSDP_COMMAND_TIMEOUT_SECONDS` (7 days) | P:35, P:495 |
| Python default group (data P2P, backend collectives, final barrier) | torch defaults (not set in `start_process_group`; torchrun env) | P:115-131 |

### 1.9 Reconnect
There is none. The server accepts exactly once (P:259, 266) and exits on disconnect. The client has no reconnect path. `closed=true` makes every later call raise `"FSDP service is closed"` (J:125, 151, 191, 302).

---

## 2. Function inventory and classification

### 2.1 Julia client: `FFNOInversion.jl/src/FSDPService.jl`
| line | name | purpose | cat | decomposition / FFNOML assumptions |
|---|---|---|---|---|
| 2-17 | `FSDPModelSpec` (+ ctor) | describes one hosted checkpoint (name, checkpoint, factory module/name, `PopulationMetadata`, kwargs) | M | generic: an "operation provider spec" (name plus an opaque config dict serialised to the manifest). App: checkpoint/factory fields, `PopulationMetadata`, defaults `ffno.model_factory`/`create_ffno3d` |
| 19-35 | `FSDPServiceClient` | connection state: socket, process, log, host, port, token, world, models, lock, closed, backend | M | generic: everything except `models::Dict{Symbol,PopulationMetadata}` and the default backend `:FFNO_PASSES` (J:35) |
| 37-51 | `FSDPFFNOModel` | the app's model handle on one hosted checkpoint; `inputs_key`/`sent_key` reuse cache | M | generic: the per-handle input-reuse state. App: `AbstractPopulationModel`, metadata, `calls` |
| 53-60 | `set_population_inputs_key!` (fallback) | no-op default | C | |
| 61-64 | `_INPUTS_VERSION`, `next_inputs_version` | process-unique input version | A | generic "input handle" allocator |
| 65 | `set_population_inputs_key!(::FSDPFFNOModel)` | arm a one-shot key | M | generic `arm_inputs!(handle,key)`; the name is app-specific |
| 67 | `_population_wire_type` | the service's wire precision is Float32 | C | Float32 hardcoded; a bridge should expose the wire dtype per array |
| 73-77 | `_log_ffno_call` | per-call timing line | M | generic timing hooks; message format and "FFNO" are app-specific |
| 79-82 | `_take_inputs_key!` | decide SAME_INPUTS | A | |
| 87 | `_SOCKET_CHUNK` | 4 Mi-element chunk | A | |
| 88-97 | `_write_float32_array` | stream an array as f32, column-major | A | float32 only; generalise to a dtype code |
| 100-110 | `_read_float32_array!`, `_read_float32_array` | read f32 into any destination | A | allocates a ≤16 MiB chunk per call |
| 112-121 | `_service_response` | parse `OK OP dims…` and validate the echo | A | mentions "ffno-fsdp-service log" in its message |
| 123-146 | `predict_populations!` | PREDICT | M | transport: lock, header, arrays, reply, read. App: levels/atmosphere checks (126-129), `population_features` (D, `PopulationModels.jl:46-61`), `_spacing`, header schema `nz nx ny levels dx dy`, positivity check |
| 148-181 | `population_vjp!` | VJP | M | as above, plus the `FIXED_HEIGHTS` optional output; the `6` feature channels are hardcoded (152) |
| 186-187 | `population_vjp_fixed_heights!` | VJP without a height cotangent | C | |
| 189-215 | `population_jvp!` | JVP | M | as PREDICT; `6` hardcoded (192) |
| 217-220 | `_available_service_port` | choose a free port | A | TOCTOU race |
| 222-233 | `_write_fsdp_manifest` | TOML: `[service]` and `[[models]]` | M | `[service]` is generic; `[[models]]` schema (checkpoint_path, factory_*, level_names, factory_kwargs) is app-specific |
| 235-258 | `_connect_fsdp_service` | connect, HELLO/READY | A | hardcodes version `2` and `"FFNO_PASSES"` (247, 250) |
| 266-297 | `launch_fsdp_service` | spawn launcher, write manifest, connect | M | generic: spawn, log, connect, kill on failure. App: default launcher `scripts/ffno_fsdp_service.sh`, `FFNO_FSDP_SERVICE_HOST`/`FFNO_GPU_CONTROL_HOST`/`FFNO_FSDP_SERVICE_PORT`/`FFNO_GPU_DIAGNOSTICS_DIR`, file names `ffno-fsdp-service-<pid>.*`, metadata dict |
| 301-313 | `gpu_memory` | MEMORY command | A | a built-in bridge command |
| 316-326 | `population_service` | find the service behind a population model | C | |
| 329-338 | `_node_memory` | node RAM from `/proc/meminfo` | A | diagnostic utility |
| 342-372 | `log_memory` | collective memory report (MPI gather plus MEMORY) | M | generic: gather plus the service query. App: `population_service`, log format |
| 381-419 | `close_fsdp_service!` | SHUTDOWN, wait, kill | A | env var `FFNO_FSDP_SHUTDOWN_TIMEOUT` |
| 424-451 | `launch_fsdp_population_models` | collective start; given populations; mesh wrapping; Root/Composite models | C | |
| 453 | `close_distributed_population_model!` (fallback) | no-op | C | |
| 454-463 | `_close_fsdp_services_collectively!` | broadcast count, then one `launch_gpu!` close per service | M | generic: "close N clients collectively". App: discovering services from population models |
| 465-479 | `close_distributed_population_model!` (Root/Composite) | collect the unique services and close them | C | |

### 2.2 Julia control plane and callers
| file:line | name | purpose | cat | notes |
|---|---|---|---|---|
| `Parallel.jl:44-51` (doc 36-43) | `abort_on_rank_failure` | print, then `MPI.Abort` on multi-rank runs | A | |
| `Parallel.jl:650-655` | `AbstractGPUCoordinator`, `RootGPUCoordinator` | "run a closure on the launcher rank only" | A | |
| `Parallel.jl:662-669` | `_gpu_timeout` | env override of timeouts | A | `FFNO_GPU_*` names |
| `Parallel.jl:671-676` | `_gpu_diagnostics_directory` | | A | `FFNO_GPU_DIAGNOSTICS_DIR` |
| `Parallel.jl:678-801` | `_launch_gpu_control!` | **per-call** TCP control plane: rank 0 listens on an ephemeral port; endpoint broadcast over MPI; barrier; N-1 peers connect and send `Int32` rank; barrier; rank 0 runs the closure, then `serialize`s `(success,message)` to each peer; barrier | A | the non-root ranks wait in a socket `deserialize`, not in MPI, so they do not busy-poll during GPU work. Cost per FFNO call: 1 listen, N-1 accepts, 1 bcast, 3 barriers |
| `Parallel.jl:803-824` | `launch_gpu!` | wrapper with diagnostics; serial path calls the closure directly | A | |
| `DistributedForward.jl:138-166` | `_predict_root!` | gather the atmosphere, then PREDICT inside `launch_gpu!`, then distribute levels | C | |
| `DistributedForward.jl:183-218` | `_predict_from_rank_meshes!` | rank-mesh features, gather, `_mesh_predict!` inside `launch_gpu!` | C | |
| `DistributedForward.jl:239-248` | `_population_model_order` | species order (alphabetical or `FFNO_POPULATION_MODEL_ORDER`); must be identical on all ranks | C | collective ordering requirement |
| `ForwardTangents.jl:85-88, 99-117` | `population_jvp_geometry!(::FSDPFFNOModel)`, `predict_distributed_populations_jvp!` | JVP inside `launch_gpu!` | C | |
| `ProductionGradients.jl:618-657` | `predict_distributed_populations_vjp!` (Local 618 / Root 627-645 / Composite 647-657) | full-map VJP inside `launch_gpu!` (635-641), or `_rank_mesh_vjp!` | C | |
| `RankMeshDerivatives.jl:53-140` | `_rank_mesh_state!`, `_rank_mesh_jvp!`, `_rank_mesh_vjp!` | arm `s.version`, then JVP/VJP_FIXED_HEIGHTS | C | buffers allocated once (`RankMeshDerivatives.jl:58-71`) |
| `PopulationMesh.jl:536-548` | `_mesh_predict!` | assigns the request key by content equality | C | |
| `PopulationMesh.jl:367-376` | `_cached_mesh_atmosphere` | mesh atmosphere cached by version | C | |
| `MainViewMesh.jl:32-33` | key/wire-type forwarding | | C | |
| `AnalyticJacobian.jl:4` | `supports_analytic_derivatives` | `backend===:FFNO_PASSES` | C | depends on the handshake backend name |
| `Execution.jl:510-530` | `_is_fsdp_population_backend`, `_require_production_population_backend` | | C | |
| `Execution.jl:673-686` | `close_model_resources!` | | C | a generic pattern |
| `Execution.jl:701-719` | `_population_service_provenance!` | backend name, world size | C | |
| `DefaultModelFactory.jl:41-77` | `build_default_model` | launch, with cleanup on failure | C | |
| `MultiCameraRuntime.jl`, `SphericalRuntime.jl` | no direct socket or service calls | consume mesh-model state (`last_populations`, `mesh_tangent`, `mesh_population_bar`, `SphericalRuntime.jl:334-345, 508-514, 529`) | C | `keep_mesh_tangent` forces the root path (`RankMeshDerivatives.jl:42-45`) |

### 2.3 Python server: `ffno/service/fsdp_service.py`
| line | name | purpose | cat | decomposition / assumptions |
|---|---|---|---|---|
| 31 | `PROTOCOL_VERSION` | 2 | A | |
| 35 | `COMMAND_TIMEOUT` | gloo command-group timeout | A | env name `FFNO_FSDP_COMMAND_TIMEOUT_SECONDS` |
| 38-48 | `read_array` | f32 F-order receive into a fresh buffer | A | float32 only; allocates the global array per request |
| 51-56 | `write_array` | f32 F-order send (zero-copy if already F-contiguous) | A | |
| 59-65 | `broadcast_command` | rank 0 sends its command tuple to all ranks (gloo object broadcast) | A | |
| 68-73 | `run_p2p` | one matched `batch_isend_irecv`, wait on all | B | |
| 76-85 | `_copy_threads` | raise torch threads while rearranging | A/B | `FFNO_SERVICE_COPY_THREADS` |
| 89 | `_P2P_BATCH` | module-global batch size | B | PR #146 |
| 92-112 | `configure_p2p_batch` | parse and validate `FFNO_SERVICE_P2P_BATCH` | B | PR #146 |
| 115-131 | `start_process_group` | gloo or NCCL init plus the NCCL warm-up `all_reduce` | A/B | PR #146 |
| 134-137 | `_p2p_groups` | split peers into batches | B | PR #146 |
| 140-168 | `scatter_h` | rank 0's F-order global array to per-rank C-contiguous host slabs along `h_axis` | B | generic given (shape, axis); `partition_range` from `ffno/distributed_inference.py:103-110` |
| 171-202 | `gather_h` | per-rank slabs to rank 0's F-order host array | B | |
| 205-209 | `build_backends` | a `ServiceModel` per manifest model | C | `FFNO_FSDP_PRECISION` |
| 212-213 | `_service_device` | CPU or `cuda:local_rank` | A | uses `service_device_type()` (`fsdp_runtime.py:46-52`, `FFNO_FSDP_DEVICE`) |
| 216-228 | `_memory_entries` | MEMORY lines (one-rank service: every GPU) | A | |
| 231-243 | `_memory_entry` | one rank's memory tuple (CPU: RSS/peak/RAM) | A | |
| 246-444 | `serve` | listener, handshake, command loop | **M** | see the decomposition below |
| 447-516 | `main` | manifest, environment bootstrap, process groups, diagnostics, faulthandler, command group, serve, teardown | M | generic: 458-467 (plain-process env bootstrap), 467, 481-495, 499-516. App: 455-456 (checkpoint path resolution), 470-480 (`FFNO_BATCHED_CPU_THREADS`, linearisation logs), 496 (`build_backends`) |

**`serve` decomposition**
- **A (generic):** listener and accept (255-268), handshake (269-273), receive and broadcast commands (279-288), command diagnostics (290), SHUTDOWN/DISCONNECT (291-294), MEMORY (295-309), command counter and peak memory accounting (424-430), the status log line (431-436, format app-specific), cleanup and barrier (438-444).
- **Generic but currently hardcoded (moves to a registered op schema):**
  - flag parsing (313-318);
  - positional header parsing (319-322);
  - model lookup (320-321);
  - the `held_inputs` cache (277, 333-336, 360-365);
  - "read the input arrays on rank 0, scatter along a declared axis, call the handler, gather the outputs along a declared axis, write the OK line plus arrays" (337-423).
- **App (registered by FFNOML):**
  - the op names PREDICT/JVP/VJP;
  - the array lists and shapes (`(6,nz,nx,ny)` axis 2; `(nz,nx,ny)` axis 1; `(nz,nx,ny,levels)` axis 1);
  - the flags `SAME_INPUTS` (inputs = features + z) and `FIXED_HEIGHTS` (drops the second VJP output);
  - `nx >= world` (323-326) and `levels == len(level_names)` (328-329);
  - `dx`/`dy` scalars;
  - the handler calls `backend.predict/jvp/vjp` (371, 387, 402-409);
  - the result keys `result["features"]` and `result["z_scale"]` (413, 416).

### 2.4 `ffno/service/service_model.py` (all application code)
| line | name | cat | notes |
|---|---|---|---|
| 32-55 | `ServiceModel.__init__` | C | builds `DistributedFSDPBackend`; `FFNO_SERVICE_MODE` |
| 57-78 | `streamed` | C | `BatchedFFNOBackend`, `FFNO_BATCHED_*` |
| 80-81 | `describe` | C | |
| 83-93 | `_fits` | C (B pattern) | all ranks `all_reduce(MIN)` on the **gloo command group** when world>1. Every rank must reach it, which a generic bridge needs to know: handlers may run collectives on either group |
| 95-128 | `_run` | C | resident or stream path; identity check on held inputs (100); OOM fallback only when `world==1` (114) |
| 130-133 | `_log` | C | |
| 135-148 | `predict`, `jvp`, `vjp` | C | the registered op handlers |

### 2.5 `ffno/service/fsdp_diagnostics.py`
| line | name | cat | notes |
|---|---|---|---|
| 34-36 | `diagnostics_level` | A | `FFNO_FSDP_DIAGNOSTICS` |
| 39-65 | `RankDiagnostics.__init__` | A | `FFNO_FSDP_RANK_DIAGNOSTICS_DIR`, `fsdp-ranks-<job>` |
| 67-77 | `enabled`, `record` | A | |
| 79-95 | `enable_core_dumps` | A | `FFNO_FSDP_CORE_DUMPS` |
| 97-121 | `record_versions` | A | |
| 123-138 | `record_libraries` | A | |
| 140-154 | `record_memory` | A | |
| 156-190 | `record_array` | A | |
| 192-235 | `install_model_hooks` | C | assumes `.module` and `.blocks` model structure |
| 237-241 | `close` | A | |

### 2.6 Launch scripts (`FFNOInversion.jl/scripts/`)
| file | role | cat | notes |
|---|---|---|---|
| `ffno_fsdp_service.sh:1-90` | Slurm: `srun --overlap --exact --kill-on-bad-exit=1`, one torchrun per node, **static rendezvous**, `node_rank` taken from hostname order in `SLURM_JOB_NODELIST` (59-72), `--check` preflight (14-18) | A | app: the `service_script` path `ffno/service/fsdp_service.py` (13), `FFNO_*` names. Test: `tests/test_fsdp_service_launcher.py` |
| `ffno_fsdp_service_local.sh:1-27` | plain process (nproc=1) or `torchrun --standalone` | A | |
| `ffno_fsdp_service_ssh.sh:1-25` | ssh -tt to the GPU host, then local.sh | A | **does not forward `FFNO_SERVICE_P2P_BATCH` or `FFNO_FSDP_DIAGNOSTICS`** (17-19) |
| `ffno_fsdp_service_cpu_hosts.sh:1-47` | multi-host CPU/gloo over ssh; `wait -n` plus a trap that kills the rest | A | forwards `FFNO_SERVICE_P2P_BATCH` (28) |

### 2.7 Tests
| file | covers |
|---|---|
| `FFNOInversion.jl/test/phase6_fsdp_protocol.jl:4-90` | in-process fake server: PREDICT/VJP/VJP FIXED_HEIGHTS, the SAME_INPUTS key sequence, `world<1` rejection, composite close sends exactly one SHUTDOWN, idempotent close |
| `phase6_fsdp_protocol.jl:97-146` | server dies mid-request: the "truncated" error survives cleanup; socket, process, log and equilibrium all closed |
| `phase6_fsdp_protocol.jl:148-157` | `_population_model_order` |
| `fake_fsdp_backend.jl:5-50` | reusable fake: PREDICT/VJP/MEMORY/SHUTDOWN (no JVP, no flags) |
| `batched_service.jl:2-20` | backend name drives `supports_analytic_derivatives` and provenance |
| `runtime_fsdp_service_probe.jl` | MPI integration: real launch, predict plus VJP, `calls==2`, collective close |
| `tests/test_ffno_service.py:29-127` | real launcher on CPU, 1 or 2 ranks × modes: handshake string `READY 2 {ranks} 1 FFNO_PASSES`, PREDICT/JVP/VJP, `VJP … FIXED_HEIGHTS SAME_INPUTS`, MEMORY, SHUTDOWN; cross-path adjoint test |
| `tests/test_ffno_service.py:130-191` | path pairing and identity semantics in `ServiceModel._run` |
| `tests/test_ffno_service.py:194-216` | one-rank scatter/gather stay on the host, zero device memory left |
| `tests/test_fsdp_service_slabs.py` | PR #146 schedule, startup warm-up, peak memory, batch setting validation |
| `tests/test_fsdp_service_memory.py` | MEMORY over `serve()` with an empty backends dict; peak reset |
| `tests/test_fsdp_service_launcher.py` | static rendezvous and node_rank by hostname |

### 2.8 FFNOML-specific assumptions inside transport code
1. The handshake literal `FFNO_PASSES` (P:272; J:35, 250; `AnalyticJacobian.jl:4`) and the bare version `2` (P:31, J:247).
2. The fixed 8-field header `OP name nz nx ny levels dx dy` (P:319; J:135, 165, 203). It assumes a 3D grid plus `levels` plus two spacings.
3. The **6 feature channels** hardcoded: J:152, 192; P:338, 346, 363, 383, 413.
4. Slab axis = x hardcoded per array: features axis 2; z and populations axis 1 (P:363-364, 376, 384, 399, 413, 416).
5. The array order of each op is implicit (features, z, then pop_bar or feature_dot; reply feature_bar then z_bar).
6. The reply header always echoes the population shape `(nz,nx,ny,levels)` (P:380, 395, 420; J:121).
7. Op names PREDICT/JVP/VJP: the check (P:316), the dispatch (P:369-423) and three Julia functions.
8. Flags `SAME_INPUTS` (semantics: inputs = features + z) and `FIXED_HEIGHTS` (VJP only, drops an output).
9. `levels == len(level_names)` (P:328); `nx >= world` (P:323).
10. Float32 only on the wire (J:67, 87-110; P:38-56). A positivity post-check in transport code (J:140).
11. Manifest schema `[[models]]` with `checkpoint_path`, `factory_module`, `factory_name`, `level_names`, `factory_kwargs` (J:222-233; P:455-456; `service_model.py:41-51`).
12. Env namespace `FFNO_FSDP_*`, `FFNO_SERVICE_*`, `FFNO_GPU_*`, `FFNO_BATCHED_*`; log markers `FFNO_FSDP_SERVICE_*`; launcher default path and the `../..` repository layout (J:267; scripts).
13. `FSDPServiceClient.models::Dict{Symbol,PopulationMetadata}`.
14. `held_inputs` stores exactly `(shape, features_local, z_local)`.

---

## 3. Buffers, layout, residency, collectives, ordering and failures

### 3.1 Buffer ownership
**Julia (rank 0)**
- *Output buffers are owned by the caller and reused across LM iterations:*
  - mesh paths: `_mesh_buffer(model,:mesh_populations|:fm_bar|:zm_bar|:pm_dot|:fm_dot,…)` (`PopulationMesh.jl:544, 625-626, 694-697`);
  - rank-mesh: `RankMeshDerivatives` `global_fm_dot/global_fm_bar/global_zm_bar/global_pm_d`, allocated once (`RankMeshDerivatives.jl:58-71`);
  - native path: `PopulationExchange` (`e.global_features/e.global_z`, `_exchange_populations`).
  - Exception: `_predict_root!` allocates `zeros(…)` for the global populations **on every call** (`DistributedForward.jl:147`).
- *Per-call allocations in transport:*
  - `population_features(atmosphere)` builds a fresh `Float32[6,nz,nx,ny]` on every call without `SAME_INPUTS` (J:131, 161, 199; `PopulationModels.jl:52`);
  - one ≤16 MiB chunk per non-Float32 write and per read (J:90, 101).
- `z` is read from the atmosphere. On mesh paths the request atmosphere is cached by version (`PopulationMesh.jl:367-376`), so its `z` is stable.

**Python**
- Rank 0 allocates per request:
  - one `np.empty` global buffer per received array (P:40);
  - in `scatter_h`, host slab copies (`.contiguous()`, P:160), then device copies of **all peers' slabs at once** (P:165);
  - in `gather_h`, a global host buffer (P:182) and device receive buffers for all peers in the batch (P:197);
  - each peer slab is released after `.cpu()` (P:199-201).
- Other ranks: a device receive buffer, then `.cpu()` (P:151-153). In gather, a host-to-device copy of the local slab (P:178).
- **After every scatter/gather no device memory is held** (tests: `test_fsdp_service_slabs.py:126-134`, `test_ffno_service.py:213-214`).
- Kept across requests: `held_inputs[name]` (host numpy slabs per model), `ServiceModel._derivative_path`, and the resident backend's linearisation cache (`release_linearisation_unless`, `service_model.py:105`).

### 3.2 Layout
- Julia arrays are column-major and are sent in linear order, which is F-order.
- Python reads them as F-contiguous arrays with the **same logical index order** `(c,z,x,y)` / `(z,x,y,l)` (P:48). Nothing is transposed in meaning.
- `scatter_h` takes the zero-copy C-order view `torch.from_numpy(a.T).permute(reversed)` (P:155-156), narrows along x, and `.contiguous()` yields **C-contiguous** local slabs of the same logical shape (P:158-160).
- Handlers receive C-ordered `(…, lx, …)` numpy arrays.
- `gather_h` assembles into a buffer of reversed shape, i.e. C-order of the transpose (P:182-183), and returns `buffer.T` (P:202), which is F-contiguous. `write_array` then sends it without a copy (P:54-56).
- "h" in `scatter_h`/`gather_h` means the **x** axis.

### 3.3 CPU/GPU residency
- All socket I/O and all handler inputs and outputs are host numpy arrays. Devices are used only transiently inside P2P (NCCL needs device tensors) and inside the handlers.
- On a CPU service, gloo moves host tensors.
- A one-rank service does no P2P (`run_p2p([])` returns immediately, and `_p2p_groups([])` gives no groups).

### 3.4 Which Python ranks take part in each command
| command | collectives (group) |
|---|---|
| every command | `broadcast_object_list` (gloo `command_group`), all ranks (P:288) |
| MEMORY | `all_gather_object` (command_group), all ranks (P:298) |
| PREDICT/JVP/VJP | all ranks validate the same broadcast fields. `scatter_h` × 2 (or 0 with SAME_INPUTS), plus 1 for JVP/VJP tangents; matched P2P on the default group (all ranks). Handler: `_fits` `all_reduce` on command_group (auto mode, world>1, when not reusing a path); the resident backend's model collectives and FFT all-to-all on the default group (`ffno/distributed_inference.py:170-172, 460`; `fsdp_runtime.py:379, 429`; `batched_backend.py:491-514`). `gather_h` × 1, or × 2 for VJP without FIXED_HEIGHTS |
| SHUTDOWN/DISCONNECT | `dist.barrier()` on the default group (P:444) |
| startup | `start_process_group` warm-up `all_reduce` (NCCL); `new_group(gloo)`; the model load broadcasts (`fsdp_runtime.py:171, 226, 256`) |

All ranks must execute the same sequence of collectives. This holds because the command is broadcast before any rank does anything else, and every branch depends only on the broadcast fields and on agreed collectives (`_fits`).

### 3.5 Ordering
- Requests are strictly sequential: one in flight per service, serialised by a Julia `ReentrantLock`. Each reply arrives before the next request.
- Several species share one service (one model entry each), and their order is set by `_population_model_order` (`DistributedForward.jl:239-248`). That order must match on all Julia ranks because each call is MPI-collective through `launch_gpu!`.
- `SAME_INPUTS` correctness depends on this order. Python's `held_inputs` is keyed by model name and Julia's `sent_key` is held per `FSDPFFNOModel`, so they correspond 1:1 only while each name has exactly one Julia handle per service.

### 3.6 Failure propagation
**Python rank k > 0 dies**
- Slurm launcher: `srun --kill-on-bad-exit=1` (`ffno_fsdp_service.sh:41`) kills the step, rank 0 dies, Julia gets EOF and reports "truncated FSDP service response".
- Local or ssh torchrun: the elastic agent tears down the node's workers.
- CPU multi-host: `wait -n` plus the trap (`cpu_hosts.sh:33, 45`).
- If rank 0 survives somewhere, it blocks in NCCL P2P or a collective until the torch default timeout. Between commands it blocks in the gloo broadcast, which normally fails quickly on a reset peer, but only once the next command is sent.

**Python rank 0 dies**
- Julia reads EOF and raises the "truncated" error (J:113-115), or a write `IOError` if it was mid-send.
- The Julia rank 0 caller's exception path calls `abort_on_rank_failure`, which runs `MPI.Abort` on multi-rank runs (`Execution.jl:575, 660`, `DefaultModelFactory.jl:48, 58, 74`). Cleanup still kills the launcher (J:399-411).

**Julia rank 0 dies, or closes the socket**
- Python rank 0 reads EOF. Between commands this becomes `DISCONNECT`, broadcast to all ranks, which exit cleanly (P:281-294).
- Mid-payload: `EOFError` on **rank 0 only** (P:46). The other ranks hang in `scatter_h` irecv until the NCCL watchdog or the gloo timeout, or until the launcher kills them.
- The launcher is a child started with `run(…;wait=false)` (J:286). The ssh scripts rely on `ssh -tt` SIGHUP (`ffno_fsdp_service_ssh.sh:24`, `cpu_hosts.sh:39`). srun relies on the Slurm job ending.

**A non-root Julia rank dies or throws**
- `abort_on_rank_failure` calls `MPI.Abort`, which kills Julia rank 0, which leads to the Python behaviour above.
- Without abort, rank 0 would block in `launch_gpu!`'s barriers.

**Julia rank 0 throws without dying**
- `close_model_resources!` sends SHUTDOWN, expects BYE and stops the process.
- If the exception left the stream mid-message (e.g. the `DimensionMismatch` in `_service_response` after the header with the payload unread, J:119-120), the BYE read returns garbage. The problem is logged and the process is killed after the shutdown timeout.

**Timeouts**
- Julia has **no per-request timeout**. A hung service hangs Julia rank 0 forever, and the other Julia ranks too: they wait in the control-plane `deserialize`, whose status timeout defaults to disabled.
- Python's command wait is 7 days. Data operations use torch's default timeouts.

---

## 4. The PR #146 fix (merge `8b9a317`; commits c5e0c44, 84456c0, 5a1418c, 29dd4d6)

### Where it is
- `P:88-89` `_P2P_BATCH` module global (0 = every peer in one batch).
- `P:92-112` `configure_p2p_batch(backend)`:
  - reads `FFNO_SERVICE_P2P_BATCH` once (empty means 0);
  - a non-integer or negative value raises `ValueError`;
  - `k>0` over a backend other than gloo raises `ValueError`.
  - The docstring records the history: one batch per peer (64608c6) hung the first scatter of Olivia job 3461716 (8 nodes, NCCL over Libfabric/CXI). 71e7eab, the last checkout of the completed multi-node run 3382655, used one all-peer batch.
- `P:115-131` `start_process_group(device, **init)`:
  - calls `configure_p2p_batch` **before any communication**, so a bad value stops every rank alike;
  - gloo on CPU devices;
  - NCCL path: `torch.cuda.set_device`, then `init_process_group("nccl", device_id=device)` with a `TypeError` fallback for torch versions without `device_id`, then `dist.all_reduce(torch.zeros(1, device))` as a **warm-up**. The group's first NCCL operation is then a collective that every rank joins, not the first scatter's `batch_isend_irecv`, which as the first operation would need every rank of the group.
  - It is called from `main` (P:467) and by the tests (`test_fsdp_service_slabs.py:101`).
- `P:134-137` `_p2p_groups(peers)`: `[peers]` when `_P2P_BATCH==0`, otherwise chunks of k.
- `P:140-168` `scatter_h`:
  - rank 0 cuts every slab on the host (`slab()`, P:158-160);
  - per group, it moves the group's slabs to the device and posts **one** `run_p2p` with an isend to every peer in the group (P:164-167);
  - non-root ranks post one irecv from rank 0 (P:149-153).
- `P:171-202` `gather_h`:
  - rank 0 allocates device receive buffers for the whole group, then posts **one** `run_p2p` of irecvs (P:191-198);
  - it places them reversed and popped, so each device buffer is freed once copied to the host (P:199-201);
  - non-root ranks post one isend (P:177-180).
- `P:68-73` `run_p2p`: one `batch_isend_irecv`, waiting on all requests.
- `P:478` startup log line `FFNO_SERVICE_P2P_BATCH=<k|all>`.
- `ffno_fsdp_service_cpu_hosts.sh:8, 28` forwards `FFNO_SERVICE_P2P_BATCH`. `docs/runtime.md:228` documents it.
- Tests in `tests/test_fsdp_service_slabs.py`:
  - schedule recording (`_worker` 77-141, `assertSchedule` 167-180): rank 0 posts one batch per group with exactly the per-peer element counts, and each other rank one single-op batch;
  - startup is `["all_reduce"]` on NCCL and `[]` on gloo (164);
  - four ranks give one batch `[[1,2,3]]` (192-197); batch=2 gives `[[1,2],[3]]` (199-202);
  - setting validation (204-215);
  - NCCL GPU tests: zero device memory left after each transfer, and rank 0's peak equal to the sum of the other ranks' slabs (217-238).

### What must be preserved when moving this into DistributedBridge
1. **NCCL needs one all-peer batch on rank 0.** Over NCCL, rank 0 must post its sends (scatter) or receives (gather) to **all** peers in a **single** `batch_isend_irecv`, and every other rank posts its single matching op. Never per-peer batches over NCCL: the 64608c6 pattern hung multi-node.
2. **k>0 is gloo-only and checked at startup.** A bounded batch (k>0) is allowed only over gloo, and the check happens at startup on every rank, before any communication. An invalid value must fail on all ranks the same way.
3. **NCCL warm-up collective.** It goes right after `init_process_group`, so the first operation on the NCCL group is never a P2P batch. Keep the `device_id=` binding and its fallback.
4. **Memory contract.** During a transfer, rank 0's device holds exactly the other ranks' slabs (for one group). After a transfer, no device memory is held, and outputs and inputs are host arrays. The `ServiceModel._fits` sizing depends on free device memory being "all of it" between requests.
5. **Data versus command groups.** Data P2P stays on the default group (NCCL on GPUs). Commands stay on a separate gloo group with a long timeout, so idle ranks block in a socket wait instead of spinning an NCCL object broadcast (P:61-63).
6. **Deterministic slabs.** Partitioning is `partition_range` (uneven splits allowed; `ffno/distributed_inference.py:103-110`). Rank 0's own slab never touches the device.
7. **Forwarding.** The setting must reach every rank. `ffno_fsdp_service_ssh.sh` currently does not forward `FFNO_SERVICE_P2P_BATCH`, which is harmless on GPUs because NCCL only allows 0, but it matters for a gloo/CPU service launched over ssh.
8. The tests in `test_fsdp_service_slabs.py`, which record the real `batch_isend_irecv` and `all_reduce` calls, should move with the code as the bridge's regression tests.

---

## 5. Suggested split (summary)
- **DistributedBridge (Julia):**
  - `BridgeClient` with launch, connect, handshake, lock, close and memory (from J:19-35, 87-121, 217-313, 329-338, 381-419);
  - input-handle versioning (J:61-65, 79-82);
  - the `RootCoordinator`/`launch_gpu!` control plane and `abort_on_rank_failure` (`Parallel.jl`);
  - a generic `call!(client, op, scalars, inputs; reuse_key, flags) -> outputs` driven by a registered op schema.
- **DistributedBridge (Python):**
  - `serve` loop A-parts, `read_array`/`write_array`, `broadcast_command`;
  - `start_process_group`, `configure_p2p_batch`, `_p2p_groups`, `run_p2p`, `scatter_h`/`gather_h` (renamed `scatter_axis`/`gather_axis`);
  - MEMORY; `RankDiagnostics` (minus `install_model_hooks`); the launch scripts (parameterised entry point and env prefix).
- **Op registry** per app: name; header scalars; input arrays (shape expression, slab axis, member of the reusable input set or not); outputs (shape, axis, optional flag); validators; handler.
- **FFNOML registers** PREDICT/JVP/VJP with features `(6,nz,nx,ny)` on axis 2, z `(nz,nx,ny)` on axis 1, populations `(nz,nx,ny,L)` on axis 1, the scalars dx and dy, the reusable input set `{features,z}`, the `FIXED_HEIGHTS` optional output, and the validators `nx>=world` and the levels check.
- **Protocol changes worth making in the bridge:**
  - version and capability negotiation: app id, op list, wire dtypes;
  - a non-fatal `ERR <msg>` reply for errors detected **before** any collective, i.e. after the broadcast but before the scatter, uniformly on all ranks;
  - binary-safe scalar encoding (avoid Julia `Float32` printing);
  - optional request ids or sequence numbers;
  - a client-side request timeout;
  - port allocation without the TOCTOU race;
  - keep identity-stable cached inputs (or expose the handle) for `ServiceModel._run`.
