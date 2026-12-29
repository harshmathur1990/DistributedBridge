# FFNOML Python distributed layer: audit for a DistributedBridge extraction

Repository: FFNOML (github.com/harshmathur1990/FFNOML) at `c11f13b` (main, clean). This was a read-only audit: no repository file was changed.

All paths are relative to the repo root. `DI` = `ffno/distributed_inference.py`, `RT` = `ffno/service/fsdp_runtime.py`, `BB` = `ffno/service/batched_backend.py`, `BD` = `ffno/service/batched_derivatives.py`, `FP` = `ffno/service/ffno_passes.py`, `SM` = `ffno/service/service_model.py`.

Categories:
- **A**: generic communication infrastructure. Moves to DistributedBridge.
- **B**: generic distributed numerical operation, such as a differentiable all-to-all or reduction. Moves to DistributedBridge.
- **C**: application-specific orchestration. Stays in FFNOML.
- **D**: scientific or model computation. Stays in FFNOML.
- **M**: mixed. Each M item gets an explicit decomposition.

---

## 0. Executive summary

1. **The core of DistributedBridge is in `DI` lines 133-251.** It covers forward-mode (dual) handling for linear collectives, complex-to-real views for communication, a gloo P2P variable-size all-to-all with a reverse-exchange backward, and a variable-size differentiable all-to-all that dispatches to `torch.distributed.nn.functional.all_to_all` on NCCL. Add `partition_range`/`partition_sizes` (`DI:103-115`), `free_device_memory`/`depth_chunk` (`DI:62-91`, with layout assumptions removed) and `_sum_over_ranks` (`RT:107-113`), and you have the B layer.
2. **The distributed Fourier transform is `DistributedSpectralConv2dFull._levels` (`DI:464-540`).** It is a slab-to-pencil transpose FFT:
   - Local `rfft` over W.
   - **all-to-all #1**: the H slabs become W-frequency slabs.
   - Local `fft` over H, then the FFNO channel mix in k-space, then `ifft` over H.
   - **all-to-all #2**: the W-frequency slabs become H slabs again.
   - Local `irfft` over W.

   The primitive is a "redistribute (split dimension a, gather dimension b) with variable sizes" operation (`_all_to_all_tensor_list`), and it is generic. A generic `distributed_rfft2 / distributed_irfft2` with a spectral callback is a reasonable B-level extra. The gate, the wavenumber features, `mix_spectrum`, `post` and the cuBLAS warm-up are FFNO-specific (D/C).
3. **None of the A/B items accept a `group=` argument.** Every collective in the audited modules runs on the default (WORLD) group, except `SM._fits`, which uses the gloo command group. The gloo-versus-NCCL dispatch is `dist.get_backend() == "gloo"` on the default group (`DI:237`, `BB:489/498/512`). The library API has to take a group and dispatch on that group's backend.
4. **The autograd story is uneven.**
   - Reverse mode uses `dist_nn.all_to_all` and `dist_nn.all_reduce`, which are autograd Functions from torch, plus one custom `autograd.Function` (`_P2PAllToAll`).
   - None of them has a forward-mode (JVP) rule. Forward mode is done by unpacking duals and running the collective twice (`_linear_collective`, and the dual branch of `_all_to_all_tensor_list`).
   - Nothing here supports `torch.func` transforms (`vmap`, `functorch` jvp): all of it is `torch.autograd.forward_ad` plus `torch.autograd`.
   - The streamed executor (`BD`) does **not** use differentiable collectives for its reductions. It calls the non-differentiable `BB.sum_over_ranks` and writes the adjoint by hand (`BD:120`, `BD:176`).
5. **Collective-matching hazards** to fix or encode as library invariants:
   - Whether a tangent exists is decided per rank (`DI:146`, `DI:205`). If one rank holds a dual and another does not, the number of collectives differs and the ranks hang.
   - In `BD` reverse mode, an empty `targets` list on one rank skips the backward collectives (`BD:154-155`).
   - With `H_local == 0`, the lazily created `totals` stay empty, so `sum_over_ranks` runs a collective on some ranks and not on others (`BD:84-89`, `BD:120`).
   - `reduce_components` iterates over the keys of a per-rank dict (`train_utils.py:405-414`).
6. **Process-group initialisation exists in three slightly different copies:** `pipeline.py:283-296`, `model_builder.py:97-109` and `fsdp_service.py:115-130` (see the note on the reference module). Only the service copy has the warm-up collective that the first-collective rule needs, and only the pipeline and service copies pass `device_id`. There are no explicit timeouts except the service's gloo command group.
7. **Host-to-device transfer and memory infrastructure in `BB:53-437` is generic (category A)**, not FFNO-specific: pinned staging, page-locked host fields registered with `cudaHostRegister`, strided `cudaMemcpy2DAsync`, NUMA interleaving, cgroup memory limits, and a multi-GPU work pool with OOM splitting and an "ordered" mode for passes that contain collectives. It is not torch.distributed code, but it is the communication-memory and transfer layer that the brief asks for.

---

## 1. Module dependency graph and circular imports

```
ffno.config  <-- (try/except) DI
ffno.models.ffno_model  (no torch.distributed import; comments only at 401, 489, 754-756, 832)
   ^        ^        ^          ^
   |        |        |          |
   DI       FP       RT         BB, BD, model_builder, ffnonet(spectral_wavenumbers)
   ^        ^        ^
   |        |        +-- RT imports DI (module + names), FP, train_utils (load_checkpoint etc.)
   |        +----------- RT, BB, BD import FP
   +-------------------- RT, BB, SM, ffnonet, fsdp_service import DI

BB  imports RT (constants, check_precision, linear_populations), DI, FP, train_utils
BD  imports BB (HOST, on_devices, to_device, to_host_many), RT (unit constants), FP, ffno_model
BB  --lazy--> BD   (inside BatchedFFNOBackend.jvp_si/vjp_si/predict_log10: BB:527, 531, 540)
SM  imports DI, BB, RT
fsdp_service imports DI.partition_range, RT (linearisation_enabled, linearisation_log_ranks, service_device_type), SM
ffnonet imports DI, train_utils, model_builder, data_builder
pipeline imports ffnonet, ffno.config(*)
```

- **The one real cycle is BB ↔ BD.** BD imports BB at module level, and BB imports BD lazily in three methods. In DistributedBridge, the transfer primitives (`HOST`, `to_device`, `to_host_many`, `on_devices`) move into the library, which removes the reason for the cycle: BD would import them from the library.
- **RT → BB is one-way.** BB imports constants and `check_precision` from RT. Precision and unit constants are FFNO-level (category C) and should live in a small FFNOML constants module, not in the resident backend.
- **DI → `ffno.config` (`DI:13-16`) is the only reason DI touches application configuration** (`DEBUG_DIST_INFERENCE`). Importing `ffno.config` runs about 400 lines of module code, including JSON environment parsing. The library must not import application configuration; it should take a logger or debug flag instead.
- **DI → `ffno.models.ffno_model` (`DI:10-11`)** is needed only by the M/C/D classes (module surgery, `float32_mlp`, `spectral_wavenumbers`, `as_reduced_input`, `at_least_float32`, `depth_weights`). The A/B helpers in DI do not use these imports, so DI splits cleanly along the A/B versus C/D line.
- **RT → `train_utils`** brings in `torch.distributed.fsdp` and `torch.distributed.checkpoint` at service import, only for `load_checkpoint` and the metadata getters. This is a heavy import and not a cycle. Checkpoint loading stays in FFNOML.
- **Duplicates:**
  - `_to_spacing_value` is in `DI:118-130` (caches `.item()` on the tensor) and in `ffno_model.py:11-18`. `FP` uses the model's copy.
  - `is_dist`/`get_rank`/`get_world_size` are in `DI:19-28` and `train_utils.py:343-356`. Near-copies exist in `data_builder.py:9-10`, `pipeline.py:272-280` and inline in `ffnonet.py` (for example 1206-1211, 1411, 1797-1801, 1833).

---

## 2. `ffno/distributed_inference.py` (read fully)

| Lines | Name | Purpose | Cat |
|---|---|---|---|
| 19-28 | `is_dist`, `get_rank`, `get_world_size` | Default-group rank and size, with fallback to 1 process | A |
| 31-41 | `debug_dist_inference_enabled`, `debug_progress` | Progress output on rank 0 only, gated on `ffno.config.DEBUG_DIST_INFERENCE` | M: rank-0 logger (A) + config flag (C) |
| 47, 48, 54 | `DEVICE_MEMORY_FRACTION=0.7`, `FREE_MEMORY_BYTES=None`, `RELEASE_CACHE=True` | Process-global memory policy. `RT:212` mutates `RELEASE_CACHE`; tests set `FREE_MEMORY_BYTES` | A (should become a policy object, not module globals) |
| 57-59 | `release_cache` | `torch.cuda.empty_cache()` when the policy allows it | A |
| 62-77 | `free_device_memory` | CUDA: `mem_get_info` free + reserved − allocated (the allocator's own unused cache counts as free). CPU service: MemAvailable / `LOCAL_WORLD_SIZE`, capped by `FFNO_FSDP_CPU_MEMORY_GB` | A (the environment variable names are FFNO-prefixed) |
| 80-91 | `depth_chunk` | Number of levels per pass so that `copies` tensors fit in 0.7 × free memory. Assumes `[B,C,D,H,W]` with D at dim 2 and promotes element size to ≥4 bytes (bf16 → fp32 FFTs) | M: budget → chunk count (A); D-axis layout and fp32-promotion knowledge (C) |
| 94-95 | `depth_spans` | Spans `[a, b)` | A (trivial utility) |
| 98-100 | `block_depth_weights` | Calls `depth_weights(z)` | D |
| 103-115 | `partition_range`, `partition_sizes` | Balanced 1-D block partition (the first `n % world` ranks get one extra). Used for the H slabs (`ffnonet:1522, 2248`; `fsdp_service:25`) and the W-frequency slabs (`DI:486-487`) | A |
| 118-130 | `_to_spacing_value` | Scalar spacing; caches `float(.item())` as `spacing._spacing_value` to avoid repeated host syncs | C (attribute cache on a tensor; stale if the tensor is changed in place) |
| 133-136 | `_dual_parts` | `fwAD.unpack_dual` → (primal, tangent) | B |
| 139-148 | `_linear_collective` | Runs a linear collective on the primal and on the tangent separately, then rebuilds the dual | B (forward-mode rule for any linear collective) |
| 151-154 | `_as_dist_tensor` | Complex tensor → `view_as_real` for communication | A |
| 157-159 | `_empty_dist_tensor` | **Dead code** (no callers) | A (delete) |
| 162-173 | `_p2p_exchange` | Pairwise exchange: a local `copy_` for itself, then one `batch_isend_irecv` with isend+irecv to every peer, then waits on every request | A |
| 176-195 | `_P2PAllToAll(autograd.Function)` | Variable-size all-to-all for gloo, whose own `all_to_all` needs equal pieces. Backward is the reverse `_p2p_exchange`, with None grads replaced by zeros | B |
| 198-251 | `_all_to_all_tensor_list` | Differentiable variable-size all-to-all with complex and dual support, backend dispatch and optional concatenation | B |
| 254-321 | `DistributedGroupNorm` | GroupNorm (optionally depth-weighted) whose moments are summed over the ranks | M (see §2.3) |
| 324-356 | `ChunkedHeightSpectralConv` | Runs `HeightSpectralConv` on row chunks within a memory budget. Calls `_height_layout` (collective) | C/D |
| 359-376 | `_height_layout` | (global maximum column span, local "shared heights" flag), cached on the tensor | M: `all_reduce(MAX)` of a scalar + host read (A); height semantics (D) |
| 379-392 | `DepthChunkedPointwise` | Depth chunking of the `pw`/`mlp` paths; no communication | C |
| 395-424 | `chunked_fuse_branches` | Inference-only depth-chunked branch fusion; no communication | D/C |
| 427-540 | `DistributedSpectralConv2dFull` | Distributed 2-D Fourier layer over H slabs | M (see §2.4) |
| 543-561 | `_replace_modules` | Swaps FFNO submodules for their distributed versions | C |
| 564-570 | `enable_distributed_inference` | Entry point that applies `_replace_modules` | C |

### 2.1 `_p2p_exchange` / `_P2PAllToAll` (A/B)

- **Primitives:** `dist.P2POp(dist.isend|irecv, tensor, peer)` and `dist.batch_isend_irecv`, then `.wait()` on every request (`DI:170-173`). The ops are posted in peer order 0..world-1, isend before irecv. There are no tags and no group argument, so the default group is used.
- **Backend:** only called when `dist.get_backend() == "gloo"` (`DI:237`), that is, on the CPU service ranks.
  - Over NCCL, `batch_isend_irecv` as the *first* operation on a communicator needs every rank to take part. That is why `fsdp_service.start_process_group` runs a warm-up `all_reduce` (`fsdp_service.py:115-130`).
  - The exchange is not currently used on NCCL. If the library makes it available there, it must document or enforce that warm-up.
- **Participation:** every rank of the group, with matching lists. Zero-size pieces are allowed; the self-copy avoids a self-send.
- **Memory:** the outputs are fresh `torch.empty` tensors on the input's device (`DI:184`). The inputs are made `.contiguous()`, which may copy. The backward allocates new grad buffers (`DI:193`), and None grads become `zeros(output_shape)` (`DI:191`), which is a full-size allocation.
- **dtype/layout:** a single dtype and device (taken from `inputs[0]`). Complex tensors arrive already viewed as real `[..., 2]`. The pieces must be contiguous.
- **Autograd:** a custom `autograd.Function`. The adjoint is the reverse exchange, which is correct because all-to-all is a permutation. It has **no `jvp` staticmethod and no `vmap` support**; forward mode is handled by the caller.
- **FFNO-specific assumptions:** none. The docstring mentions "CPU service ranks" and "slabs" only as motivation.

### 2.2 `_all_to_all_tensor_list(input_list, output_shapes, concat_dim)` (B)

- **Single process:** returns `input_list[0]` (`DI:199-200`). This is only correct because the caller split into one piece.
- **Dual handling (`DI:204-212`):** if any input has a tangent, it recurses separately on the primals and on the tangents (zeros where a tangent is missing), then rebuilds the duals. The decision is **local to the rank**, and the tangent path issues a second all-to-all. Every rank must therefore agree on whether duals are present, or the ranks deadlock (see the hazard list).
- **Validation (`DI:214-218`):** checks that there are `world_size` tensors and `world_size` shapes. It does not check dtypes or whether the shapes agree across ranks.
- **Complex handling (`DI:224-236`):** the inputs are viewed as real. The output buffers are allocated with a trailing dimension of 2 and dtype `reference.real.dtype`. After the exchange the results are viewed as complex again (`DI:241-245`).
- **Dispatch:** gloo goes to `_P2PAllToAll.apply` (`DI:238`). Anything else goes to `dist_nn.all_to_all(output_dist, input_dist)` (`DI:240`). The latter is torch's `_AlltoAll` autograd Function, whose backward is the reverse `all_to_all` with variable sizes taken from the saved input sizes; it has no forward-mode rule. A comment at `DI:220-222` records why this replaced a hand-written P2P ring, which cut the autograd graph.
- **Concatenation:** `torch.cat(dim=concat_dim)` creates one more full-size copy, after which `output_list` is deleted (`DI:247-250`).
- **Group:** the default group only. The backend check uses the default group's backend string; a combined `"cpu:gloo,cuda:nccl"` default backend would fall through to `dist_nn` (not handled explicitly).
- **GPU memory at the call (in `_levels`):**
  - The inputs are `split` + `.contiguous()` copies of the spectrum (1×).
  - The output buffers add 1×.
  - The concatenated result adds 1×.
  - Peak is about 3× the local spectrum during the exchange, with the source spectrum still alive until `del` (`DI:501`).
  - `dist_nn` saves only sizes in autograd.

### 2.3 `DistributedGroupNorm` (M)

- **B part:** one `dist_nn.all_reduce(SUM)` over `torch.stack([sum, sumsq, count])` (`DI:302-306`), wrapped in `_linear_collective`, so a JVP costs two all-reduces and a VJP's backward adds one more (the `_AllReduce` backward is an all-reduce of the grads).
  - **dtype:** float32 or higher (`at_least_float32`).
  - **Participation:** every rank calls it once per forward, whatever its local depth chunking (`DI:286-298`). Chunk counts can differ between ranks because the collective comes after the loop.
  - The count tensor is made with `torch.tensor` on the device when there are no weights (`DI:299-300`).
- **D part:** group statistics, depth weighting, the affine transform and the bf16 cast-back (`DI:308-321`).
- **Decomposition:** the library provides `sum_over_ranks(tensors, differentiable=True)` (B), and FFNOML keeps a `DistributedGroupNorm` that calls it.

### 2.4 `DistributedSpectralConv2dFull` and the distributed FFT (M)

**Sequence for one depth span (`_levels`, `DI:464-540`).** Shapes are written `[B,C,D,H,W]`, with H sharded.

| Step | Lines | Operation | Cat |
|---|---|---|---|
| 0 | 466-471 | rank, world, `h_global = sum(h_chunks)`, spacing → float | C |
| 1 | 473-476 | cuBLAS handle warm-up through `self.source.freq_mlp`, so that `cublasCreate` does not fail once the buffers fill the device | Generic idea (A, "warm up the BLAS handle"), FFNO-specific call (C) |
| 2 | 478-480 | `source.gated(x)` (pointwise input gate) | D |
| 3 | 483-484 | `rfft` over W, local, in float32 → complex64 | Part of a generic distributed rfft2 (B) |
| 4 | 485-488 | `wf = W//2+1`; Wf split by `partition_sizes(wf)`; local `[wf_start, wf_stop)` | B |
| 5 | 490-501 | **all-to-all #1:** `split(x_w, wf_chunks, dim=-1)` → `_all_to_all_tensor_list(..., output_shapes=[(b,c,d,h_chunks[src],wf_local)], concat_dim=3)`. H slabs become Wf slabs, each holding the full H | **B primitive (redistribute)** |
| 6 | 503-506 | `fft` over H (local, now the full H) | B (distributed rfft2) |
| 7 | 508-509 | `spectral_wavenumbers(h_global, w, dx, dy)` sliced to the local Wf columns | D (FFNO metric), with a generic "local frequency index range" (B) |
| 8 | 511-513 | `source.mix_spectrum(x_ft, source.k_features(k_h,k_w))` | D |
| 9 | 514-515 | `ifft` over H | B |
| 10 | 517-531 | **all-to-all #2:** `split(out, h_chunks, dim=3)` → `_all_to_all_tensor_list(..., [(b,cout,d,h_local,wf_chunks[src])], concat_dim=-1)`. Wf slabs become H slabs again | **B primitive** |
| 11 | 533-535 | `irfft(n=w)` over W, then `.to(dtype)` | B |
| 12 | 536-538 | `source.post(y)` | D |

**Outer loop.**
- **`_spans` (`DI:443-452`):** on one process it calls `source.core` or `source` directly. Otherwise it calls `_layout`, then runs `_levels` over depth spans and concatenates along D. Each level is independent, so depth chunking does not change the operator.
- **`_layout` (`DI:454-462`):** **A primitive.** It runs `dist.all_gather` of an int64 pair `[H_local, depth_chunk(x, 8)]` per rank, then one host read (`.tolist()`). It returns every rank's H size and the **minimum** chunk over the ranks, which guarantees that every rank runs the same number of all-to-all pairs. Generic name: "all-gather small ints + agree on the minimum".

**Autograd.**
- Reverse mode goes through `dist_nn.all_to_all` (NCCL) or `_P2PAllToAll` (gloo). The FFTs, `cat` and `split` are differentiable.
- Forward mode goes through the dual branch of `_all_to_all_tensor_list`.
- `core()` (`DI:439-441`) is linear in x, which `FP.kept_core` / `_KeptCore` rely on to compute the adjoint by running autograd through the collectives at zero input (`FP:245-269`).

**FFNO-specific assumptions in the sequence:**
- H at dim 3 is the sharded axis and W at dim −1 is local.
- A single layout `[B,C,D,H,W]`; complex64 spectra.
- The 2-D transform is applied per depth plane.
- `W//2+1 >= world` is checked by the caller (`RT:285-289`), not here.
- Each rank needs `H_local >= 1` for sensible shapes. `_layout` does not refuse zero.

**Proposed split:**
- **DistributedBridge (B):**
  - `alltoallv(inputs, out_shapes, group)` (`_all_to_all_tensor_list` without concatenation).
  - `redistribute(x, split_dim, concat_dim, in_sizes, out_sizes, group)`, which covers steps 4-5 and 10.
  - Optionally, `slab_rfft2(x, sharded_dim, local_dim, group) -> (spectrum pencil, local frequency range)` and `slab_irfft2(...)`, with steps 3-6 and 9-11 written as two function pairs. FFNOML then supplies a callback `spectral_op(x_ft, freq_slice)` that does steps 7-8.
  - `agree_layout(local_ints, group)` for `_layout`.
- **FFNOML (C/D):** steps 1, 2, 7, 8 and 12, the depth-span loop policy, and `progress_label`.

---

## 3. `ffno/service/fsdp_runtime.py` (read fully)

The name is historical. The backend is now **replicated rather than FSDP-sharded** (docstring `RT:1-7`; `describe()["sharding_strategy"]="replicated"`, `RT:268`).

| Lines | Name | Purpose | Cat |
|---|---|---|---|
| 46-52 | `service_device_type` | `FFNO_FSDP_DEVICE`: `cuda` means NCCL with one GPU per rank; `cpu` means gloo | A (backend/device selection; FFNO-prefixed environment variable) |
| 55-57 | `synchronize` | `torch.cuda.synchronize(device)` on CUDA only | A |
| 60-73 | `check_precision` | Rejects bf16 on GPUs without native bf16 (`is_bf16_supported(including_emulation=False)`) | M: device capability probe (A); the `PRECISIONS` map (C) |
| 76-86 | `_model_inputs` | SI units → training features | D |
| 91 | `RESIDENT_FIELDS` | Peak memory per request type, in hidden-field units | C |
| 94-104 | `linearisation_enabled`, `linearisation_log_ranks` | Environment flags | C |
| 107-113 | `_sum_over_ranks` | Flattens and concatenates a tuple, runs `dist_nn.all_reduce(SUM)` through `_linear_collective`, splits the result back with `view_as` | **B** (packed differentiable reduction) |
| 116-256 | `DistributedFSDPBackend.__init__` | See below | M |
| 258-272 | `describe` | Metadata | C |
| 274-298 | `_inputs` | Validates the local slab, including `W//2+1 >= world` (`RT:285`), and creates the leaves | C, with one A-relevant check |
| 300-313 | `_forward_linear` | Builds `passes.Eager(reduce=_sum_over_ranks, spectral_core=lambda: DistributedSpectralConv2dFull(spec).core(...), span, shared, chunk)` | C (wires B hooks into the FFNO executor) |
| 315-326 | `_held_cores` | Linearisation cache hit, decided **collectively** through `_on_every_rank` | C (uses A) |
| 328-338 | `_room_for_cores` | Memory check, decided collectively | C (uses A) |
| 340-374 | `_keep_cores`, `forget_linearisation`, `_log_linearisation`, `release_linearisation_unless`, `linearisation_bytes` | Linearisation state management; no collectives (`release_linearisation_unless` is explicitly local, `RT:364-370`) | C |
| 376-380 | `_on_every_rank` | `all_reduce(MIN)` of a float32 0/1 on `self.device`, then `.item()` | **A** (collective boolean agreement) |
| 382-392 | `_cores` | Linearisation policy | C |
| 394-413 | `_run_block` | Activation checkpointing (`torch.utils.checkpoint`, non-reentrant) and keeping the core outputs | C (stays: rematerialisation) |
| 415-431 | `_chunks` | Depth and row step from 0.7 × free / `FFNO_FSDP_PASS_COPIES`, then **all_reduce(MIN)** of float64 `[depth_step,row_step]` | M: "agree on the minimum of a budget-derived step" (A); field-size model (C) |
| 434-442 | `_canonical_populations` | Output permute + `.cpu()` | C |
| 444-454 | `predict_local` | no_grad forward | C |
| 456-500 | `vjp_local` | `torch.autograd.grad` with respect to the inputs (frozen weights); backward collectives run inside it | C/D |
| 502-527 | `jvp_local` | `fwAD.dual_level()` + `passes.split_dual_products()`; dual collectives | C/D |

**`DistributedFSDPBackend.__init__` decomposition (`RT:119-256`):**
- **A: rank and device assignment (`RT:133-149`).** Requires `dist.is_initialized()`. Reads rank and world from the default group and `LOCAL_RANK` from the environment (default = global rank). CPU mode uses `device=cpu`; otherwise it calls `torch.cuda.set_device(local_rank)` and uses `cuda:local_rank`. The library wants `bind_device(kind) -> device`.
- **A: replicate from rank 0.**
  - Rank 0 loads the checkpoint (`RT:155-159`).
  - `dist.broadcast_object_list(startup, src=0, device=self.device)` (`RT:171`) sends a pickled object. On NCCL it goes through a device tensor, which needs `set_device` first (done).
  - Then **one `dist.broadcast(tensor, 0)` per state_dict tensor** (`RT:225-226`), in place, after `raw_model.to(device)` and after the bf16 cast (`RT:199-208`, done on every rank before the broadcast so that dtypes match).
  - Ordering depends on all ranks having the same `state_dict()` order, which holds because every rank uses the same factory and kwargs.
  - Non-persistent buffers are not broadcast. They must be built deterministically.
  - Many small NCCL broadcasts could be coalesced. The library wants `broadcast_module_state(module, src, group)` and `broadcast_object(obj, src, group, device)`.
- **A: final `dist.barrier()` (`RT:256`).**
- **C:** checkpoint hash, normalisation, factory import, precision cast, `FFNO_FSDP_UNCHECKPOINTED_BLOCKS` and diagnostics hooks.
- **Process-global side effect:** `distributed_inference.RELEASE_CACHE = (FFNO_FSDP_RELEASE_CACHE == "1")` (`RT:212`).

**Collective sequence of one resident request (world > 1).** Every rank must issue exactly this sequence:
1. `_height_layout` runs `all_reduce(MAX)` on a float32 scalar, under `no_grad`, once per z tensor (cached; `RT:307`).
2. `_chunks` runs `all_reduce(MIN)` on float64 values (`RT:429`).
3. Derivatives only: `_cores`, through `_held_cores`, runs `all_reduce(MIN)`. On a miss, `_room_for_cores` runs a second `all_reduce(MIN)`.
4. The lift runs one `_sum_over_ranks`.
5. Each block runs:
   - for the spectral pass, per Eager depth chunk: `DistributedSpectralConv2dFull.core` = `all_gather` of int64[2] plus, per inner span, 2 × all-to-all;
   - one `_sum_over_ranks` each for the spectral, vertical, fusion, pointwise and mlp passes (the residual pass has no reductions, and `_sum_over_ranks` returns early, consistently on every rank).
6. JVP: the collectives that carry tangents run twice (primal + tangent).
7. VJP: autograd adds the reverse all-to-all and all-reduce, and checkpointed blocks repeat the forward collectives during recomputation.
8. Kept-core JVP: the cores run on tangents only.

Note that `RT:310` builds a new `DistributedSpectralConv2dFull` for every Eager depth chunk, so **each chunk costs an extra `all_gather` and a host sync** (`_layout`).

---

## 4. `ffno/service/batched_backend.py` (read fully)

| Lines | Name | Purpose | Cat |
|---|---|---|---|
| 42-46 | `precision_context` | autocast for bf16 | C |
| 49-50 | `_is_out_of_memory` | Classifies an OOM by type or by message | **A** (failure classification) |
| 53 | `_WORKER` | Thread-local staging slot | A |
| 56-72 | `_Staging` | Per-thread pinned uint8 buffers, reused across batches, sliced by offset | A (transfer memory) |
| 75-84 | `on_devices` | Lazily created, lock-protected per-device copies of small tensors | A |
| 87-102 | `to_device` | Host → device: a strided 2-D DMA when the source is in a registered host field, else a copy through pinned staging (`non_blocking`) | A |
| 105-133 | `to_host_many` | Device → host for many tensors with one stream sync. Allocates everything on the device *before* writing to the host (OOM retry safety) | A |
| 136-196 | `_cpu_list`, `_cpu_nodes`, `_interleave` (raw `mbind` syscall 237/235), `_memory_limit` (cgroup v1/v2) | Host memory topology | A |
| 199-200 | `_use_count` | `torch._C._storage_Use_Count` (**private API**) | A |
| 206-306 | `_HostFields` / `HOST` (309) | Pool of page-locked host fields (`mmap` + `cudaHostRegister`), reuse by size, budget `FFNO_BATCHED_PINNED_GB` or half the cgroup limit / `LOCAL_WORLD_SIZE`, strided `cudaMemcpy2DAsync` through ctypes `libcudart.so.<major>`. Disabled on ROCm, with `FFNO_BATCHED_PINNED=0`, or without the private API. After one failed registration, every later field is pageable | A (transfer memory management) |
| 312-437 | `_GPUPool` | One model replica per GPU (`deepcopy`), N threads per GPU each with its own CUDA stream, a queue of index ranges, **OOM → split the range in two and requeue**, per-context memory limits, an `ordered` mode (one thread on one GPU, in order, never split, for passes that contain a collective) | M: work pool, OOM split and ordered mode (A); model replicas (could take any callable) |
| 440-483 | `BatchedFFNOBackend.__init__` | Checkpoint load (C). Distributed detection `world > 1` (`BB:479`). With distribution, exactly one device per rank is enforced (`BB:480-481`), and the spectral core is chosen as `DistributedSpectralConv2dFull(spec).core` (`BB:482-483`) | M |
| 485-492 | `on_every_rank` | `all_reduce(MIN)` on a float32 flag; device = `devices[0]` on NCCL, else cpu | **A** (same as `RT._on_every_rank`; duplicate) |
| 494-502 | `sum_over_ranks` | Packs small tensors into float64, moves them to the comm device, runs `dist.all_reduce` (SUM), brings the result back to CPU and restores the original dtypes. **Not differentiable** | **A/B** (non-differentiable packed reduction) |
| 504-524 | `prepare_vertical_boxes` | Global span through `all_reduce(MAX)` (A) + FFNO height-box selection, pool context and shared-height flag (C) | M |
| 526-533 | `jvp_si`, `vjp_si` | Lazy imports of BD | C |
| 537-576 | `predict_log10`, `predict_si` | Streamed forward | C |

**Collective-safety rules embodied here:**
- **`_GPUPool.run(ordered=True)` (`BB:426-429`):** refuses more than one replica. It runs one thread with batches in queue order, and an OOM is fatal instead of being split (`BB:401`), because a split would change the number of collectives on one rank only.
- **Fatal errors:** any exception in a worker ends the run (`BB:349-363`), and the streams are synchronised before the host fields are reused.
- **Polling:** `tasks.get(timeout=0.05)` (`BB:379`) is the only timeout in the audited modules, and it is a polling interval, not a failure timeout.
- **No cross-rank failure propagation:** if one rank raises inside an ordered pass, the other ranks block in their next all-to-all until the NCCL watchdog or the gloo timeout fires.

---

## 5. `ffno/service/batched_derivatives.py` (read fully)

| Lines | Name | Purpose | Cat |
|---|---|---|---|
| 29-41 | `_Value`, `_Small` | Field / small-tensor containers with a tangent | C |
| 44-219 | `_Stream` | Executor for `ffno_passes` over host fields: forward, JVP (an explicit dual level shared by the threads) and VJP (tape plus hand-written reverse) | M |
| 63-180 | `_Stream.segment` | One pass. For `collective=True` on a distributed backend it runs `pool.run(..., ordered=True)` (`BD:118-119`). The reductions are summed over the batches in float64, then `backend.sum_over_ranks(totals)` (`BD:120`); in JVP mode the primal and tangent sums are interleaved and reduced in **one** all-reduce. In reverse mode it recomputes each batch under `enable_grad`, calls `torch.autograd.grad` (which runs the backward all-to-all inside the spectral core), and then `sum_over_ranks(small_totals)` (`BD:176`) is the **hand-written adjoint of the moment all-reduce** | M: the reduction adjoint rule (B); pass bookkeeping (C) |
| 182-203 | `small` | Algebra on small CPU tensors between passes, with forward and reverse | C |
| 205-219 | `local`, `backward` | Tape replay | C |
| 222-240 | `_Checkpoints` | Block-boundary storage in RAM or on disk | C (rematerialisation; stays) |
| 243-255 | `_inputs` | Unit conversion + `prepare_vertical_boxes` (collective) | C |
| 258-279 | `jvp_si` | One `fwAD.dual_level()` for the whole request; threads make duals at that level (`BD:23-26`) | C/D |
| 282-300 | `_ForwardCache`, `forget_forward` | VJP forward cache | C |
| 303-370 | `vjp_si` | Reuse decided collectively through `backend.on_every_rank(...)` (`BD:312`). Block checkpointing and recomputation. On any exception, `forget_forward` and re-raise (`BD:364-366`) | C (uses A) |

**Hazards:**
- **H_local = 0** (`BD:84-89` + `BD:120`): `totals` is filled lazily by the first batch. A rank whose pass along axis 2 has no rows gets an empty `totals`, so `sum_over_ranks` returns early **without a collective** while the other ranks run one, and the ranks hang. The resident path guards W but not `H_local >= 1`. `ffnonet` checks `H >= world` (`ffnonet.py:1517`); the service's own check sits in fsdp_service (audited elsewhere).
- **Empty `targets` on one rank (`BD:154-155`):** that rank then runs no backward and therefore no reverse all-to-all. This is safe only while `bars` is the same on every rank, which holds today because the tape structure is the same everywhere. It is not enforced.
- **Every rank must enter an ordered pass with the same `step` and `total`:** the depth step comes from `FFNO_BATCHED_CHUNK_DEPTH` (an environment value set per process) and is not agreed collectively. Inside each batch, `_layout` agrees the min chunk again, but the **number of batches** (outer) relies on identical environment values. The library should agree on it collectively (an `agree_min`).

---

## 6. `ffno/service/ffno_passes.py` (read fully)

There is no `torch.distributed` import. The distribution hooks are:

| Lines | Name | Notes | Cat |
|---|---|---|---|
| 50-80 | `split_dual_products` (`TorchFunctionMode`) | Forward-mode optimisation for products where only one operand is a dual. Thread-local | D/AD utility (not communication; stays or goes to a separate AD helper) |
| 95-120 | `plane_sums`, `moments`, `_statistics` | float64 moment sums (what `reduce` reduces) | D |
| 155-232 | `block` | Six passes. Declares `collective=True` only on the spectral pass (`FP:179`) | C (pass metadata telling executors where the collectives are) |
| 245-269 | `kept_core`, `_KeptCore(autograd.Function)` | Adjoint of a linear core through `torch.autograd.grad(core(zeros), zeros, cot)` in backward. With the distributed core, the backward **runs forward and backward collectives inside an autograd backward**; every rank must reach it | D/C (relies on the B rules being linear) |
| 287-305 | `spectral_core_by_frequency_rows` | Single-process core (no communication) | D |
| 308-351 | `Eager` | `segment` chunks along an axis by `chunk(axis, fields)`, sums the per-chunk reductions locally, then `self.reduce(tuple(reductions))` (`FP:346-347`) | C (executor; `reduce` and `spectral_core` are injection points for B) |

**The pattern to keep:** the FFNO network is written against an executor interface with two injection points, `reduce` (a B reduction) and `spectral_core` (the distributed FFT core). That interface is a clean boundary: DistributedBridge supplies the reduction and redistribution primitives, and FFNOML keeps the passes and executors.

---

## 7. `ffno/service/service_model.py` (read fully)

| Lines | Name | Purpose | Cat |
|---|---|---|---|
| 33-55 | `ServiceModel.__init__` | Holds the `group` (a **gloo** group of all ranks, made in `fsdp_service.py:495` with `timeout=COMMAND_TIMEOUT`); builds `DistributedFSDPBackend(require_multi_gpu=False)` | C |
| 57-78 | `streamed` | Device list for `BatchedFFNOBackend`: CPU; or every visible GPU when world=1 (`FFNO_BATCHED_DEVICES`); or the rank's own device | M: device assignment policy (A-ish), model factory (C) |
| 83-93 | `_fits` | `all_reduce(MIN, group=self.group)` on a **CPU** float32 flag over gloo | A (collective agreement on an explicit group); the memory model (C) |
| 95-128 | `_run` | Picks the resident or streamed path; the derivative path stays fixed for the same inputs (no agreement needed). **OOM fallback only when world == 1** (`SM:114`): with several ranks, an OOM inside a collective cannot be recovered locally | C, with a failure-handling rule to document in the library |

---

## 8. Torch-distributed parts of the other files

### `ffno/ffnonet.py`

| Lines | Name | Purpose | Cat |
|---|---|---|---|
| 21, 42-50 | imports | `dist`; DI helpers | |
| 1192-1205, 1309-1310 | `ffno_train_model` | `dist.barrier()` after expanding the model and before returning validate-only; rank-0 prints (1206-1211, 1276-1300) | C |
| 1410-1478 | `_distributed_full_forward` | FFNO block sequence over the distributed modules (H slab). Uses `rank` only for progress labels | D/C |
| 1481-1636 | `_validate_distributed_full_inference` | Reads each rank's H slab (`partition_range`, 1522; requires `H >= world`, 1517). `reduce_sum_scalar` **every item on every rank** (1603/1611, symmetric); final `reduce_sum_scalar`×2 + `reduce_components`×2 (1613-1617) | C (uses A) |
| 1669, 1693-1696, 1708-1716, 1766-1801, 1833 | `ffno_test_model` | Uses the distributed path when `dist.is_initialized()`; `enable_distributed_inference`; rank-0 JSON write | C |
| 2179-2386 | `ffno_predict_populations_distributed_full` | Device = `cuda:LOCAL_RANK` (2211); `enable_distributed_inference` (2243); slab read through `partition_range` (2248); forward; **`dist.gather_object` of numpy slabs to rank 0** (2356-2359; pickled, through a CUDA tensor on NCCL, so rank 0 holds every slab plus its pickles); `barrier` (2361, 2385); rank 0 concatenates along axis 0 (H) and writes HDF5 | M: slab gather to root (A: `gather_slabs(local, dim, dst)` tensor-based, not pickled); output writing (C) |

### `ffno/pipeline.py`

| Lines | Name | Purpose | Cat |
|---|---|---|---|
| 79 | `parse_args` | Reads `RANK` from the environment to print GPUs only on rank 0 | C |
| 244 | `test_model` | `init_distributed_runtime()` when `MULTI_GPU` | C |
| 272-275 | `is_main_process` | Duplicate | A |
| 278-280 | `barrier_if_distributed` | Duplicate | A |
| 283-296 | `init_distributed_runtime` | `LOCAL_RANK` → `set_device`, then `init_process_group("nccl", device_id=...)`, falling back to no `device_id` on older torch (TypeError). **No warm-up, no timeout** | A |
| 299-300 | `init_distributed_prediction` | Alias | A |
| 411-438 | `run_predictions(distributed_full)` | Initialises and calls the ffnonet route | C |
| 515-517, 798 | `cleanup_distributed` | `destroy_process_group()` in `finally` | A |

### `ffno/train_utils.py`

| Lines | Name | Purpose | Cat |
|---|---|---|---|
| 10-17 | imports | FSDP and `torch.distributed.checkpoint.state_dict` | |
| 94-135, 151-191 | `save_checkpoint_fsdp`, `save_resume_checkpoint` | `get_model_state_dict` / `get_optimizer_state_dict` (full state dict, CPU offload); **all ranks must call these**; only rank 0 writes (`save_atomic`) | C (FSDP checkpointing stays) |
| 343-356 | `is_dist`, `get_rank`, `get_world_size`, `is_main_process` | Duplicates of DI | A |
| 359-376 | `reduce_sum_scalar`, `reduce_max_scalar` | float64 scalar `all_reduce` on `device`, then `.item()` | A |
| 379-388 | `get_total_gpu_mem_used_gb` | Explicitly **non-collective** (rank-0 logging path; the docstring warns about deadlock) | A (good rule to document) |
| 391-423 | `reduce_components` | `all_reduce` of a count, then **one `all_reduce` per dict key in this rank's dict iteration order** | A, with a hazard: the keys must be the same and in the same order on every rank. Should be packed into one sorted-key collective |
| 706-712 | `train_one_epoch` | `model.clip_grad_norm_` for FSDP (collective inside FSDP), else the torch utility | C |
| 749-757, 906-913 | end-of-epoch reductions | Symmetric | C (uses A) |
| 1017-1018 | `train` | `sampler.set_epoch(epoch)` | C |
| 1106, 1154, 1171 | checkpoint saves | Collective-safe: every rank calls them, rank 0 writes. The early-stopping decision uses the globally reduced `val_loss`, so every rank breaks at the same epoch | C |

### `ffno/model_builder.py`

| Lines | Name | Purpose | Cat |
|---|---|---|---|
| 97-109 | `_init_distributed` | `init_process_group("nccl")` **before** `set_device` and without `device_id` (the third init variant); sets `rank`, `local_rank` (`LOCAL_RANK`), `world_size` and the `cuda:local_rank` device | A |
| 115-136 | `wrap_model` | `FFNOML_TRAIN_ONLY` → DDP(`device_ids=[current]`); else FSDP with `transformer_auto_wrap_policy({FFNOBlock3dBalanced})`, `device_id=current_device()` | C (model-specific FSDP config stays) |
| 138-157 | `build_model(wrap_fsdp)` | | C |

### `ffno/data_builder.py`

| Lines | Name | Purpose | Cat |
|---|---|---|---|
| 9-10 | `is_distributed` | Duplicate | A |
| 90-98 | `DistributedSampler(shuffle, drop_last=False)` | Default group; pads so that every rank gets the same number of samples (which keeps the per-batch FSDP collectives matched) | C |

### `ffno/models/ffno_model.py`

There is **no torch.distributed code**; the file only mentions FSDP and distributed use in comments (401, 489, 754-756, 832). The pieces relevant to distribution:
- `SpectralConv2dFull.gated/core/mix_spectrum/k_features` (468-528), `spectral_wavenumbers` (398-405), `HeightSpectralConv.box_for_span/core` (292-360) and `depth_weights` (91-98) are the hooks that DI and FP call. All are D.
- `external_block_checkpointing` (757) and `_run_block` checkpointing (825-855) are C. The flag is described as being for FSDP but is now always False.
- `_to_spacing_value` (11-18) duplicates DI's copy (without the cache).

---

## 9. How `fsdp_service.py` calls these modules (reference only; audited elsewhere)

- `from ffno.distributed_inference import partition_range` (`:25`): the scatter and gather slab partition is the same balanced partition. `DistributedSpectralConv2dFull` does not depend on it matching, because it learns the real H sizes through `_layout`'s `all_gather`. The W-frequency partition, however, is recomputed locally by `partition_sizes` on every rank, which is deterministic.
- `from ffno.service.fsdp_runtime import linearisation_enabled, linearisation_log_ranks, service_device_type` (`:27`).
- `ServiceModel(model, group=command_group, diagnostics, log, precision=FFNO_FSDP_PRECISION)` (`:207-208`); `backend.predict/jvp/vjp` (`:371, :387, :402`).
- `start_process_group` (`:115-130`): gloo on CPU; NCCL with `set_device`, `device_id`, and a **warm-up `all_reduce`** so that the first operation is not a scatter's `batch_isend_irecv`. `configure_p2p_batch` (`:92-112`) reads `FFNO_SERVICE_P2P_BATCH` (bounded batches only over gloo, because per-peer batches hung on multi-node NCCL over Libfabric/CXI). `command_group = dist.new_group(backend="gloo", timeout=COMMAND_TIMEOUT)` (`:495`), with `COMMAND_TIMEOUT` = `FFNO_FSDP_COMMAND_TIMEOUT_SECONDS`, default 7 days (`:35`).
- The slab scatter and gather (scatter_h/gather_h, tested by `tests/test_fsdp_service_slabs.py`) live in fsdp_service, not in the audited files. They should merge with DI's `_p2p_exchange` into one P2P scheduling module in the library.

---

## 10. Environment variables read (audited files)

| Variable | Where | Meaning |
|---|---|---|
| `FFNO_FSDP_DEVICE` | DI:68, RT:49 | `cuda` (NCCL) / `cpu` (gloo); CPU memory share |
| `LOCAL_WORLD_SIZE` | DI:71, BB:238 | Ranks per node (memory shares) |
| `FFNO_FSDP_CPU_MEMORY_GB` | DI:72 | Per-rank CPU memory cap |
| `LOCAL_RANK` | RT:141, model_builder:104, pipeline:287, ffnonet:2211 | GPU index |
| `RANK` | pipeline:79 | rank-0 printing before init |
| `FFNO_FSDP_RELEASE_CACHE` | RT:212 | Sets DI.RELEASE_CACHE |
| `FFNO_FSDP_UNCHECKPOINTED_BLOCKS` | RT:218 | Activation checkpointing |
| `FFNO_LINEARISATION`, `FFNO_LINEARISATION_LOG` | RT:96, RT:101 | Linearisation cache |
| `FFNO_FSDP_PASS_COPIES` | RT:425 | Memory model for Eager chunking |
| `FFNO_BATCHED_PINNED`, `FFNO_BATCHED_PINNED_GB` | BB:226, BB:237 | Pinned host pool |
| `FFNO_BATCHED_STREAMS` | BB:473 | Threads/streams per GPU |
| `FFNO_BATCHED_VJP_CACHE` | BD:308 | VJP forward cache |
| `FFNO_SERVICE_MODE`, `FFNO_BATCHED_DEVICES`, `FFNO_BATCHED_CHUNK_DEPTH`, `FFNO_BATCHED_CHUNK_ROWS`, `FFNO_BATCHED_CHECKPOINT_DIR` | SM:38, 67, 75, 76, 147 | Path and streaming configuration |
| `FFNOML_TRAIN_ONLY` | model_builder:117, 146 | DDP instead of FSDP; freezing |
| (`ffno.config.DEBUG_DIST_INFERENCE`) | DI:14 | Not an environment variable; a config constant (config.py:354) |

These are referenced from fsdp_service, not from the audited files: `FFNO_FSDP_COMMAND_TIMEOUT_SECONDS`, `FFNO_SERVICE_P2P_BATCH`, `FFNO_FSDP_PRECISION`, `FFNO_SERVICE_COPY_THREADS`, `FFNO_BATCHED_CPU_THREADS` and `FFNO_FSDP_TRACEBACK_INTERVAL`. The library should take all of these as constructor or config arguments and keep FFNO-prefixed environment parsing in FFNOML.

## 11. Timeouts and failure handling

- **Timeouts:**
  - None of the audited modules sets a collective timeout.
  - The default groups made by `pipeline.init_distributed_runtime` and `model_builder._init_distributed` use torch defaults (NCCL watchdog about 10 min, gloo 30 min).
  - Only fsdp_service's gloo command group has an explicit timeout (7 days).
- **OOM handling:**
  - `_GPUPool` splits the batch on OOM, except in ordered (collective) passes, where an OOM is fatal (`BB:400-422`).
  - `ServiceModel._run` falls back to the streamed path on OOM only when world == 1 (`SM:111-123`).
- **Collective agreement before memory-dependent branches:** `RT._on_every_rank`, `RT._chunks`, `SM._fits`, `BB.on_every_rank` and `BD:312`. This is the pattern for "decide together, or diverge and hang", and it should become a first-class library helper.
- **Exception cleanup:**
  - `vjp_si` releases its cache on any exception (`BD:364-366`).
  - `_HostFields.__del__` unregisters pinned memory, best effort.
  - `pipeline` destroys the process group in `finally` (`:798`).
- **No cross-rank abort:** a Python exception on one rank leaves the others blocked in the next collective. There is no `abort`, no `monitored_barrier` and no error broadcast.
- **Host syncs used as implicit synchronisation:** `.tolist()` / `.item()` after collectives (`DI:373, 461`; `RT:380, 430`; `BB:492, 515`).

## 12. Hazard list (for library invariants and tests)

1. **Local dual detection.** `_linear_collective` (`DI:146`) and `_all_to_all_tensor_list` (`DI:205`) decide locally whether to issue a tangent collective. If ranks disagree, the collective counts differ and the ranks deadlock. Fix options: decide the JVP mode explicitly (a context flag), or always send a zero tangent when any rank needs one.
2. **Reverse mode in BD.** An empty `targets` list on one rank skips the backward collectives (`BD:154-155`).
3. **`H_local == 0`.** The lazily filled `totals` (`BD:84-89`) skip `sum_over_ranks`. `_layout` and `_levels` also accept zero-row slabs without an error.
4. **Batch count not agreed collectively** in ordered streamed passes (it depends on environment values being equal; `BD:77, 119`).
5. **Backend dispatch uses `dist.get_backend()` on the default group** (`DI:237`, `BB:489/498/512`), and there is no `group=` anywhere in DI, RT or BB.
6. **Module-global mutable policy:** `DI.RELEASE_CACHE`, `FREE_MEMORY_BYTES`, `DEVICE_MEMORY_FRACTION` (mutated from `RT:212` and from tests).
7. **Caches stored as tensor attributes:** `_spacing_value` (`DI:125-128`), `_height_layout` (`DI:363-375`). They go stale if a tensor is changed in place.
8. **`reduce_components`** issues one collective per key in dict order (`train_utils.py:405-414`).
9. **Extra collectives:** a new `DistributedSpectralConv2dFull` per Eager chunk or streamed batch (`RT:310`, `BB:482`) means an extra `all_gather` and host sync per call.
10. **Unbatched broadcasts:** one NCCL broadcast per state_dict tensor (`RT:225-226`); `gather_object` pickling a whole cube to rank 0 (`ffnonet:2356-2359`).
11. **Three init variants:** only fsdp_service's has the warm-up; `model_builder` calls `init_process_group` before `set_device` and without `device_id`.
12. **Dead code:** `_empty_dist_tensor` (`DI:157-159`).
13. **Private APIs and ctypes:** `torch._C._storage_Use_Count`, `libcudart.so.<major>` through ctypes, a raw `mbind` syscall number (`BB:163, 199-200, 230`). These need guarded fallbacks in the library (already present).

## 13. Proposed DistributedBridge (Python) surface, with sources

| Library component | Source(s) | Cat |
|---|---|---|
| `runtime`: `init(device_kind, timeout, warmup=True)`, `bind_device(local_rank)`, `rank/world/local_rank/is_main`, `barrier`, `destroy` | pipeline:283-300, 515-517; model_builder:97-109; RT:133-149; fsdp_service:115-130; duplicates DI:19-28, train_utils:343-356, data_builder:9-10, pipeline:272-280 | A |
| `partition`: `balanced_range/sizes(n, world)` | DI:103-115 | A |
| `agree`: `all_true(flag, group)`, `agree_min/max(values, group)`, `all_gather_ints(group)` | RT:376-380, 415-431; BB:485-492, 504-515; SM:83-93; DI:359-376 (MAX part), 454-462 | A |
| `reduce`: `sum_over_ranks(tensors, differentiable=True/False, dtype, group)`; scalar reductions; keyed-dict reduction (sorted, packed) | RT:107-113; BB:494-502; DI:302-306; train_utils:359-423; BD:120/176 (adjoint rule) | B/A |
| `alltoallv`: differentiable, complex-aware, JVP-aware, gloo P2P fallback | DI:133-251 | B |
| `redistribute(x, split_dim, concat_dim, sizes, group)` and optionally `slab_rfft2/slab_irfft2(x, sharded_dim, spectral_fn)` | DI:483-534 (steps 3-6, 9-11) | B |
| `forward_ad.linear_collective(op, x)` | DI:139-148 | B |
| `p2p`: `exchange(inputs, outputs)`, batched scheduling (`P2P_BATCH`), scatter/gather of slabs to and from a root | DI:162-173; fsdp_service scatter_h/gather_h and configure_p2p_batch; ffnonet:2356-2361 | A |
| `replicate`: `broadcast_object(src)`, `broadcast_module_state(module, src)` (coalesced) | RT:152-171, 222-226 | A |
| `memory`: `free_device_memory`, `chunk_for_budget`, `MemoryPolicy(fraction, release_cache, override)`, `is_oom` | DI:47-95; BB:49-50; RT:415-431 (budget part) | A |
| `transfer`: pinned staging, `HostFieldPool`, `to_device`, `to_host_many`, NUMA interleave, cgroup limit | BB:53-309 | A |
| `executor`: `DevicePool(run(total, step, work, ordered))` with OOM split and ordered collective mode | BB:312-437 | A |

**Stays in FFNOML:**
- `DistributedSpectralConv2dFull` (built on `redistribute` / `slab_rfft2`), `DistributedGroupNorm`, `ChunkedHeightSpectralConv` and `_height_layout`'s height semantics.
- `_replace_modules`, `enable_distributed_inference`, `chunked_fuse_branches`, `DepthChunkedPointwise`.
- All of `ffno_passes` (the `Eager` and `_Stream` executors take the library reductions through their `reduce` / `spectral_core` hooks).
- `DistributedFSDPBackend` and `BatchedFFNOBackend` orchestration (linearisation, checkpointing, unit conversion, validation), `ServiceModel` path selection.
- `ffnonet` routes, `model_builder` FSDP/DDP wrapping, `train_utils` FSDP checkpointing and training loop, `DistributedSampler` usage.
