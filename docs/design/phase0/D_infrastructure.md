# DistributedBridge extraction: infrastructure audit of FFNOML

Repository: FFNOML (github.com/harshmathur1990/FFNOML) (HEAD `c11f13b`). This is a read-only audit and no repository file was modified. All paths below are relative to the repository root, and `pkg/` stands for `FFNOInversion.jl/`.

Category key:
- **A**: generic communication infrastructure. Moves to DistributedBridge.
- **B**: generic distributed numerical operation. Moves to DistributedBridge.
- **C**: application-specific orchestration. Stays in FFNOML.
- **D**: scientific code. Stays in FFNOML.
- **M**: mixed. A decomposition is given for each M item.

---

## 0. Architecture in one paragraph

A run has two independent process topologies that talk over one TCP socket:

1. **Julia MPI ranks.** These are CPU only. They are started by `srun` in Slurm (`pkg/scripts/run_slurm_inversion.sbatch:161-168`) or by `mpiexec` locally. Each rank owns an x-slab or a 2-D tile (`pkg/src/Parallel.jl:175-205`). MPI is initialised at `THREAD_FUNNELED` (`Parallel.jl:80`), and only the initialising thread may call MPI (`Parallel.jl:105-109`).
2. **The Python torch service.** It is one process, or `torchrun` ranks using NCCL on GPUs or gloo on CPUs. Julia **rank 0 alone** starts it as a child process through a launcher script (`pkg/src/FSDPService.jl:266-298`), inside `launch_gpu!` (`Parallel.jl:803-824`). That function is a rank-0 "GPU control plane": while rank 0 runs the launcher, the other ranks wait on a **TCP side channel, not inside an MPI collective**.

All communication between Julia and Python goes through rank 0 using a line-oriented text and Float32 protocol (protocol version 2). Rank 0 gathers the features, sends them, receives the result and scatters it back over MPI (`pkg/src/DistributedForward.jl:138-219`).

There are **no Slurm heterogeneous jobs**. In Slurm the Julia step and the service step are two `srun` steps of one allocation. The service step is a nested `srun --overlap` that rank 0 launches (`pkg/scripts/ffno_fsdp_service.sh:41-90`). The Julia step has `--gres=none` and `CUDA_VISIBLE_DEVICES=-1` (`run_slurm_inversion.sbatch:161-165`).

---

## 1. Inventory

### 1.1 `run_regression.sh` (126 lines): M

| Part | Lines | What it runs | Host | Category |
|---|---|---|---|---|
| framework | 36-61, 112-126 | Sources `REGRESSION_ENV`. Exports the test data to every host (54-56). `run()` runs a command in a local `bash -lc`, or over `ssh -o BatchMode=yes` (59-61). Each part runs as a background job (113-118), then the script waits and writes `summary.txt` (119-126). | n/a | **A** (generic multi-host parallel test driver) |
| `julia` | 63-65 | `Pkg.test()` with `--threads=8` (`pkg/test/runtests.jl`) | CPU | C/D (app suite) |
| `mpi` | 67-92 | For each MPI worker: `mpiexec -n 1..4`. `mpiexec` is taken from `MPI.mpiexec()` (70). Compare scripts check parity across rank counts, then `validate_analytic_lm_mpi.jl` (dense and krylov) and `validate_gpu_control_timeout.jl`. | CPU | M (see 1.3) |
| `python` | 94-97 | `unittest discover -s tests` with `CUDA_VISIBLE_DEVICES=${REGRESSION_PYTHON_GPUS:-0,1}` | NVIDIA GPU | M |
| `bf16` | 99-103 | Checks for native bf16 (exit 3 if missing), then `tests.test_bf16_model` and `tests.test_batched_backend` with `NCCL_P2P_DISABLE=1` | bf16 GPU (ROCm) | D |
| `runtime` | 105-110 | `pkg/scripts/run_runtime_tests.sh OUT ${REGRESSION_RUNTIME_GPUS:-2,3}`. Sources `FFNOML_(ACTIVE_ATOMS\|OUTPUT_MODE\|LAM_TOTAL\|MODEL_CONFIG)` from `REGRESSION_MODEL_ENV`. | NVIDIA GPU | M (see 1.4) |

The `mpi` part is a single `set -e` shell script, so the first failure stops the remaining MPI checks. The `HSEMHS_EOS_TABLE` variable is mandatory for **every** part (51), even for parts that never use it.

**Timeouts: none.** `run_regression.sh` has no per-part or per-command timeout. A hung `mpiexec` in the `mpi` part, or a hung unittest, blocks `wait` (122) forever. Timeouts exist only:
- inside `run_runtime_tests.sh` (section 4);
- inside individual Python tests: `test_fsdp_service_slabs.py:40,49-59` (a hard 120 s kill), `test_ffno_service.py:64,100,108`, and `test_fsdp_cpu_gloo.py:84-85,159-160` (process-group timeout of 5 min);
- in the Julia-level control-plane timeouts.

Hosts are configured with `REGRESSION_CPU_HOST`, `REGRESSION_GPU_HOST` and `REGRESSION_BF16_HOST`, with interpreters `REGRESSION_JULIA`, `REGRESSION_GPU_PYTHON` and `REGRESSION_BF16_PYTHON` and setup commands `REGRESSION_*_SETUP` (45-48). The repository must be at the same path on every host (header lines 23-24). `eagle7` does not appear anywhere in the repository: host names come only from the environment or the `REGRESSION_ENV` file.

### 1.2 `pkg/scripts/*.sh`, the sbatch file and the stand-ins

| File | Purpose | Category | Notes and decomposition |
|---|---|---|---|
| `ffno_fsdp_service.sh` (90) | Default launcher: one nested `srun --overlap --exact --kill-on-bad-exit=1 --mpi=none $FFNO_FSDP_SRUN_ARGS --cpu-bind=none`, one task per node, `torchrun --rdzv_backend=static`. The node rank comes from the hostname's order in `scontrol show hostnames`, because a nested srun's `SLURM_PROCID` order is not guaranteed (53-72). Master port = `26000 + JOBID % 20000` (35). Optional per-rank torchrun logs (77-81). `--check` mode is for the preflight (14-18). | **M** | A: the nested overlapping srun torchrun pattern, static rendezvous, hostname-to-node-rank mapping, port derivation, per-rank logs. C: the path `ffno/service/fsdp_service.py` (13) and the `FFNO_*` names. Generalise it as `bridge_torchrun_step.sh SCRIPT ARGS`. |
| `ffno_fsdp_service_local.sh` (27) | Local launcher. With NPROC=1 it runs one plain process (21-24). Otherwise it runs `torchrun --standalone` (26-27). | **M** | A pattern, C script path |
| `ffno_fsdp_service_ssh.sh` (25) | Runs the local launcher on `FFNO_FSDP_SERVICE_HOST` over `ssh -tt`. `-tt` means the remote side gets SIGHUP when the client dies (24-25). Forwards a whitelist of variables (17-21). | **M** | A: the ssh forwarding and SIGHUP pattern. C: the variable whitelist. |
| `ffno_fsdp_service_cpu_hosts.sh` (47) | gloo service on the CPUs of N hosts. One `torchrun` per host over `ssh -tt`, static rendezvous, `GLOO_SOCKET_IFNAME=$FFNO_FSDP_IFACE` (26). The master IP comes from `ip -4 -br addr show IFACE` on host 0 (24). `wait -n` plus a kill trap means the first host to exit ends all (33, 44-47). | **M** | A: a multi-host gloo launcher with first-exit teardown. C: the variable whitelist (27-30). |
| `ffno_fsdp_cpu_rank.sh` (15) | Per-rank NUMA binding: `numactl --cpunodebind=LOCAL_RANK --preferred` when ranks equal domains. `OMP_NUM_THREADS` = cores / domains. | **A** | Rename `FFNO_FSDP_CPU_THREADS` |
| `ffno_batched_service_{local,ssh}.sh` (16, 15) | Compatibility shims that map `FFNO_BATCHED_MODE` to `FFNO_SERVICE_MODE` | **C** | |
| `nested_gpu_step.sh` (63) | Runtime probe: nested `srun --overlap ... --network=no_vni` (**hard-coded**, 44), then `torchrun --rdzv_backend=c10d` running `test/runtime_gpu_collective_probe.py MODE`. Port `22000 + JOBID % 20000 + offset` (30). Sets `TORCH_NCCL_ASYNC_ERROR_HANDLING=1` (39). | **A** | The probe already uses synthetic data, except for the `ffno_vjp` mode, which is C. It should use `$FFNO_FSDP_SRUN_ARGS` rather than hard-coded `no_vni`. |
| `run_gloo_control.sh` (47) | Runtime probe: nested `srun --overlap --network=no_vni` (**hard-coded**, 29), one rank per node, `torchrun c10d` running `test/runtime_gloo_control_probe.py`. Port `24000 + JOBID % 20000`. | **A** | Same note about `no_vni` |
| `run_runtime_tests.sh` (117) | Cluster runtime suite on one GPU host without Slurm. Fakes the Slurm environment (31-33), puts `runtime_tests/{srun,scontrol}` stand-ins on PATH (30), gets `mpiexec` from MPI.jl (46), and runs Julia ranks with `CUDA_VISIBLE_DEVICES=-1` (48). `run_case` wraps each case in GNU `timeout` (57-79). | **M** | A: the `run_case` harness, the Slurm stand-ins and the cases `gloo_control_plane`, `cpu_mpi_*` and `hybrid_gpu_success/failure_recovery`. C/D: the phase1-6, Muspel, FSDP-VJP and memory cases (83-94, 102-112). |
| `runtime_tests/srun` (21) | Stand-in srun. It drops every option, runs the step over `ssh -tt` on each node of `SLURM_JOB_NODELIST`, forwards `SLURM_ FFNO_ FFNOML_ NCCL_ MASTER_ TORCH_ CUDA_VISIBLE_DEVICES PYTHONPATH` (10), and stops at the first exit with `wait -n` (21). | **A** | Rename the FFNO prefixes |
| `runtime_tests/scontrol` (4) | Stand-in for `scontrol show hostnames` (comma lists only, no ranges) | **A** | |
| `run_slurm_inversion.sbatch` (183) | Production job. Sources the site file (`FFNO_SITE_CONTEXT=job`), runs `initialize_environment.sh`, gets the job end from `squeue %e` and exports it as `FFNO_JOB_END_EPOCH` (78-87), and handles the restart file (92-96). Decides whether the FFNO service is needed. Sets thread variables to 1 (125-127). The loop at 158-183 runs `srun --kill-on-bad-exit=1 $FFNO_SRUN_ARGS --gres=none --cpu-bind=cores` Julia segments, with an in-allocation restart on `FFNO_RESTART_FILE`. | **M** | A: site-file sourcing, job-end discovery, the srun layout check (141-145), `--gres=none` and `CUDA_VISIBLE_DEVICES=-1` for CPU ranks, and the restart-segment loop skeleton. C: invert.jl, service-required logic, the checkpoint TOML key (172-173), the EOS build. |
| `submit_slurm.sh` (114) | Login-node preflight, then `sbatch` with exports. `FFNO_SBATCH_ARGS` from the site file is prepended (69-76). | **M** | A: the site-file sbatch argument injection and the "preflight then submit" pattern. C: the preflight content. |
| `run_login_preflight.sh` (57) | Login-node Julia, kept separate from the compute environment (unsets at 16-17, login depot at 26-37) | **M** | Mostly A (heterogeneous login and compute architectures). The preflight script itself is C. |
| `initialize_environment.sh` (92) | In-job environment preparation: `prepare_environment.jl`, then `Pkg.instantiate`, then **MPIPreferences** `use_system_binary(mpiexec=srun $FFNO_SRUN_ARGS --exact --cpu-bind=cores, abi=$FFNO_MPI_ABI)` (55-60), then a fresh process to instantiate and precompile (64-69). Then the Wittmann EOS build with a staged dlopen check (73-91). | **M** | A: 55-69 (the MPIPreferences binding is the key generic piece). C: the Wittmann and Muspel parts. |
| `site_environment.example.sh` (39) | Site template. `FFNO_SBATCH_ARGS` and `FFNO_CPUS_PER_NODE`. Login and job branches. `FFNO_SRUN_ARGS` and `FFNO_MPI_ABI`. `FFNO_FSDP_SRUN_ARGS=--network=no_vni`. `NCCL_*` and `FI_PROVIDER` (35-37). | **A** | Rename the variables |
| `run_login_preflight.sh` and `submit_slurm.sh` together | See above | | |

### 1.3 MPI regression workers (`pkg/test/mpi_*`) and how they are launched

Every worker is launched from **`run_regression.sh` part_mpi (67-92)** or from the `pkg/scripts/validate_*.jl` and `benchmark_*.jl` drivers, which call ``run(`$(MPI.mpiexec()) -n R julia ... worker`)``. **`runtests.jl` launches no MPI worker.** It includes only serial files (`pkg/test/runtests.jl:5-102`). The Julia suite therefore never exercises multi-rank code; only the `mpi` and `runtime` parts do. The drivers `validate_phase4_restart.jl:11-12`, `validate_phase4_topology.jl:13-14`, `validate_phase5_mpi.jl:16-17`, `validate_phase6_mpi.jl:16-17` and `validate_analytic_lm_mpi.jl:11` force `OMPI_MCA_pml=ob1 OMPI_MCA_btl=sm,self` for an OpenMPI host.

| Worker | Ranks | What it checks | Category | Comm test? | Where it goes |
|---|---|---|---|---|---|
| `mpi_hybrid_worker.jl` (83) | 4 | `distribute_field` and `gather_field` parity, `exchange_halos` against a global formula, threaded allreduce, `distribute_levels!` and `gather_levels!` against field-by-level transfers, `_threaded_copy!`. Also a small forward parity check (52-60) and `launch_gpu!` running on exactly one rank (65-67). | **M**, mostly A/B | **Yes** | Re-express in DistributedBridge with synthetic arrays (everything except 36-60, the forward parity). The forward-parity part stays in FFNOML. |
| `mpi_gpu_status_timeout_worker.jl` (36), via `validate_gpu_control_timeout.jl` | 4 | `launch_gpu!` with a 0.3 s status timeout and a 1 s launcher. Every rank sees the failure, the non-root ranks report the timeout, the next launch recovers, and the per-rank diagnostics files hold the expected events. | **A** | **Yes** | Move as is |
| `mpi_phase4_failure_worker.jl` (20) | any | An injected launcher error reaches every rank. **It is orphaned: nothing runs it** (the only reference is its own file). | **A** | **Yes** | Move and wire it in |
| `mpi_coordinates_worker.jl` (50) | 1-3 | Round trip of distribute and gather for z and log-tau atmospheres, using raw `MPI.Init` | **M** | Partly | Generic round trip with synthetic fields goes to DistributedBridge. Atmosphere types stay. |
| `mpi_camera_stokes_worker.jl` (24) | 1-3 | The camera operator and its adjoint equal the serial version. Enabled from `PMI_SIZE`/`OMPI_COMM_WORLD_SIZE` (5). | D | No | FFNOML |
| `mpi_camera_worker.jl` and `_compare.jl` | 1, 2 | Multi-view gathers and scatters with the camera's JᵀJv | D (uses comm) | Indirect | FFNOML |
| `mpi_equilibrium_worker.jl` and `_compare.jl` | 1-3 | HSEMHS across ranks, uneven splits, collective failure validity (70-71) | D | Indirect | FFNOML |
| `mpi_rank_mesh_worker.jl` and `_compare.jl` | 1-3 | Per-rank population mesh features independent of R | D | Indirect | FFNOML |
| `mpi_spherical_worker.jl` and `_compare.jl` | 1-3; 1 rank with 1 or 8 threads | Bit-identical spherical views. These use `SphericalViews.jl:606-1011` Isend/Irecv/Waitall and a ring pass. | M | Indirect | The ring reduction and owner-to-root exchange patterns could be B. Fixtures stay. |
| `mpi_spherical_inversion_worker.jl` and `_compare.jl` | 1-3; 1 rank with 8 threads | Objective, gradient and GN product parity to 1e-10 | D | Indirect | FFNOML |
| `mpi_analytic_lm_worker.jl`, via `validate_analytic_lm_mpi.jl` (56) | 1/2/4, restarts | LM parameters independent of topology and restart (dense and krylov) | D | Indirect | FFNOML |
| `mpi_phase4_worker.jl` (97), via `validate_phase4_topology.jl` and `benchmark_phase4_local.jl` | various | Forward checksum, regularisation and provenance per topology | D | Indirect | FFNOML (the provenance rank_layout check at `validate_phase4_topology.jl:37` is A) |
| `mpi_phase4_restart_worker.jl`, via `validate_phase4_restart.jl` | write N, read M | Checkpoint written on one topology and read on another | M | Partly | The generic "topology-independent checkpoint" pattern goes to A. Content stays. |
| `mpi_phase5_worker.jl` and `mpi_phase6_worker.jl`, via `validate_phase{5,6}_mpi.jl` | 1, 4 | Solver topology and restart parity | D | Indirect | FFNOML |
| `lm_block_large_map_worker.jl`, `matrix_free_large_map_worker.jl` | serial | Opt-in storage and scaling checks. Nothing runs them. | D | No | FFNOML |

Other MPI-using scripts: `scripts/column_response.jl:158-185` contains a **generic MPI master/worker work queue** (tags `TAG_ASSIGN`/`TAG_RESULT`, `ANY_SOURCE`). That queue is **B** and has no test. `scripts/spherical_memory_check.jl` is D and is a manual run.

### 1.4 GPU and runtime probes and infrastructure Julia tests

| File | Purpose | Category | Comm test? | Destination |
|---|---|---|---|---|
| `test/runtime_mpi_probe.jl` (53) | Barrier and allreduce, plus a stall mode where rank 0 sleeps forever and the others wait in a barrier. A heartbeat thread writes `watchdog_alive` every 5 s (19-25). | **A** | Yes | Move. Its synthetic data is already in place. |
| `test/runtime_hybrid_gpu_probe.jl` (80) | rank-0 `launch_gpu!` calls `nested_gpu_step.sh MODE` (30-35). The failure mode checks propagation and recovery (41-55). Finalize is skipped after an exception, to avoid OFI teardown masking (67-79). Modes: `success\|failure\|stall\|vjp\|ffno_vjp`. | **M** | Yes | success, failure and stall go to A. `vjp` (autograd) is borderline B. `ffno_vjp` is C. |
| `test/runtime_gpu_collective_probe.py` (401) | NCCL probe under torchrun: `os._exit(23)` failure injection (92), rank-0 stall (98-102), heartbeat thread (43-52), `init_process_group(nccl, timeout=120s)` (74). The `ffno_vjp` mode loads the H checkpoint (143-150). | **M** | Yes | The generic modes go to A. `ffno_vjp` goes to C. |
| `test/runtime_gloo_control_probe.py` (67) | NCCL default group plus a gloo command group. Workers must block on the gloo `broadcast_object_list` while root idles (25-41), then an NCCL allreduce follows. | **A** | Yes | Move |
| `test/runtime_fsdp_service_probe.jl` (97) | Real FSDP service with the H checkpoint: predict and VJP through `launch_fsdp_population_models`, reuse (calls==2), collective close | C | Integration | FFNOML. DistributedBridge needs a synthetic-service equivalent (section 5). |
| `test/runtime_phase6_memory_probe.jl` (82) | Per-rank owned bytes and `maxrss` below `PHASE6_MEMORY_LIMIT_GIB` | **M** | No | The generic "per-rank RSS budget" check is A. `distributed_memory_report` is C. |
| `test/runtime_phase6_solver_probe.jl` (175) | Solver with MPI, rejected-trial recovery | D | No | FFNOML |
| `test/runtime_phase1_to_phase6_regression.jl` (4) | `include("runtests.jl")` | C | No | FFNOML |
| `test/parallel_runtime.jl` (46, in runtests) | Serial context, `process_grid` and `tile_for_rank` coverage | **B** | Partitioning (serial) | Move |
| `test/phase6_fsdp_protocol.jl` (157, in runtests) | A fake socket server: PREDICT/VJP framing and Float32 transfer (4-96). **A service that dies mid-request** gives a "truncated" error, after which socket, process, log and equilibrium are all closed and the close is idempotent (97-146). Model order variable (148-157). | **M** | Yes | The framing, dead-peer cleanup and shutdown escalation go to A with a synthetic protocol. Species order stays C. |
| `test/fake_fsdp_backend.jl` (50) | A local socket server speaking the protocol | **M** | Helper | The generic fake-service harness goes to DistributedBridge. |
| `test/batched_service.jl` (20) | Client struct and provenance | C | No | FFNOML |
| `test/fsdp_only_architecture.jl` (33) | Architecture guards (no PythonCall) | C | No | FFNOML |
| `test/soft_stop_resume.jl` (303) | Stop file, job-deadline soft stop, resume and finish (23-148, 149-287). Checks that the sbatch file passes the job end and `--finish` (288-303). | **M** | No (rank-0 broadcast) | A: the "deadline and stop-file verdict broadcast from root" pattern (`ScalableSolvers.jl:86-100`). The LBFGS/LM parts are D/C. |
| `test/slurm_environment_setup.jl` (173) | The sbatch topology has one source of truth (5-15). Login and job environments are isolated, by string matching on the scripts (17-73). Disposable project (75-124). The real sbatch file runs with stand-ins for julia, srun and squeue, covering a CPU-only job and the restart loop (126-173). | **M** | No | The technique of running a real sbatch file with PATH stand-ins goes to A. The asserts are C. |
| `test/submission_preflight.jl` (420) | Preflight of datasets, layout and `FFNO_SBATCH_ARGUMENTS` parsing (344-370) | **M** | No | Layout parsing and validation (ranks × cpus ≤ `FFNO_CPUS_PER_NODE`) is A. The rest is C. |

### 1.5 Python tests that touch distribution

| Test | Launch mechanism | What it checks | Category | Comm test? | Destination |
|---|---|---|---|---|---|
| `tests/test_fsdp_service_slabs.py` (242) | `mp.spawn` with a hard deadline and kill (49-59). gloo over TCP, or NCCL through `start_process_group`. | `scatter_h`/`gather_h` exactness with uneven splits. The P2P batch schedule with all peers in one batch versus k-batches over gloo (192-203). The `FFNO_SERVICE_P2P_BATCH` validation (204-215). NCCL warm-up. No leftover device memory and peak ≤ slabs (225-236). | **A/B** | **Yes, pure** | Move whole (no model) |
| `tests/test_fsdp_service_launcher.py` (63) | subprocess with stub `scontrol`/`srun` | Static rendezvous keeps the host order when Slurm ranks are reversed (15-63) | **A** | Yes (launcher) | Move, after generalising the launcher |
| `tests/test_fsdp_service_memory.py` (104) | in-process, world=1 gloo | The MEMORY command (per-rank peak, reserved, total) and the peak reset | **M** | Partly | Gathering per-rank memory over the command group is A. FFNO's `serve` is C. |
| `tests/test_ffno_service.py` (220) | `ffno_fsdp_service_local.sh` as a subprocess, CPU, NPROC 1 or 2 (`torchrun --standalone`, gloo). Socket protocol. | Ranks × modes give identical PREDICT/JVP/VJP and the adjoint identity. Paired derivative paths. Transfers stay on host for one rank. | **M** | Integration | An end-to-end service test needs a synthetic model in DistributedBridge (an "echo/linear operator" backend). The FFNO version stays. |
| `tests/test_fsdp_cpu_gloo.py` (325) | `mp.spawn`, gloo `tcp://127.0.0.1`, timeout 5 min. One NCCL case. | Two CPU ranks equal one (resident and streamed). Kept linearisation. Tall column. Needs a checkpoint. | **D** (uses comm) | Indirect | FFNOML. DistributedBridge gets a synthetic distributed-GroupNorm/FFT-transpose test (section 5). |
| `tests/test_fsdp_vjp_fixed_heights.py` (79) | world=1 NCCL | Model memory and VJP | D | No | FFNOML |
| `tests/test_batched_backend.py`, `test_bf16_model.py`, `test_ffno_passes.py` | in-process | Model numerics. `test_any_worker_exception_ends_the_pass` (103) is a thread-pool failure path. | D (that one test is A-like) | No | FFNOML |

### 1.6 Source modules (where the code to extract lives)

| File:lines | Content | Category |
|---|---|---|
| `pkg/src/Parallel.jl:6-16` | `ParallelOptions`. Mixed: decomposition and min_columns are B, the GPU timeouts are A. | A/B |
| `Parallel.jl:27-115` | `ParallelContext`, `abort_on_rank_failure` (44-51), `initialize_parallel` (66-96: FUNNELED, refuses a multi-rank launch with `enabled=false` at 86-89), `finalize_parallel!`, `_assert_mpi_thread`, barrier, bcast and allreduce wrappers | **A** |
| `Parallel.jl:122-161` | `parallel_provenance`. Generic rank layout gather, with a few app keys. | M (A plus C keys) |
| `Parallel.jl:163-205` | `_axis_partition`, `process_grid` (cartesian_2d and x_slabs), `tile_for_rank`, `local_tile` | **B** |
| `Parallel.jl:208-421` | `DistributedField`, `distribute_field[!]`, `gather_field[!]`, `_threaded_copy!`, `_level_layout`, `_pack_levels!`, `distribute_levels!`, `gather_levels!` | **B** |
| `Parallel.jl:423-634` | `exchange_halos[!]`, `exchange_halos_vjp[!]` (adjoint halo), `HaloWork`, `_add_strip_sum!` | **B** |
| `Parallel.jl:637-648` | `local_atmosphere` | **D** (stays) |
| `Parallel.jl:650-824` | `RootGPUCoordinator`, `_gpu_timeout`, `_gpu_diagnostics_directory`, `_launch_gpu_control!` (TCP side channel, accept and connect timeouts, status timeout, success/failure fan-out, pre- and post-launch barriers), `launch_gpu!` | **A** (rename to "root launcher coordinator") |
| `pkg/src/Diagnostics.jl:1-163` | Per-rank event, resource and failure logs. A periodic RSS/HWM/GC/load monitor task. `diagnostic_location` | **A** |
| `pkg/src/FSDPService.jl:87-121` | Chunked Float32 socket write and read, response-line check | **A** |
| `FSDPService.jl:217-259` | Free port, manifest writer, `_connect_fsdp_service` (retry until deadline or launcher exit; HELLO token handshake, protocol version) | **M**: the handshake and retry are A, the manifest schema and `FFNO_PASSES` are C |
| `FSDPService.jl:266-298` | `launch_fsdp_service` (spawn the launcher as a child, log file, connect, kill on failure) | **M**: spawning the process and connecting is A, the specs are C |
| `FSDPService.jl:301-378` | `gpu_memory` (MEMORY command), `_node_memory`, `log_memory` (collective per-node memory line) | **M**: A for the mechanism and the format of the node line |
| `FSDPService.jl:381-420` | `close_fsdp_service!`: SHUTDOWN, wait for BYE, wait `FFNO_FSDP_SHUTDOWN_TIMEOUT`, SIGTERM, 10 s, SIGKILL. Never throws. | **A** |
| `FSDPService.jl:424-479` | `launch_fsdp_population_models` and the collective closes | C (the collective close pattern at 454-463 is A) |
| `pkg/src/DistributedForward.jl:138-219, 365-373` | root predict, gather and scatter of species. `_run_phase` (collective timing with allreduce_max) | C, with `_run_phase` A |
| `pkg/src/ProductionGradients.jl:190-225` | A second hand-written halo adjoint exchange for PSF convolution (duplicates the Parallel.jl pattern) | B (dedupe) |
| `pkg/src/Gradients.jl:104`, `LMDebugDump.jl:45,101`, `MultiCameraRuntime.jl:289` | Raw `MPI.Allreduce!` calls that bypass the wrappers (no thread assertion at Gradients and MultiCamera) | should use the B/A wrappers |
| `pkg/src/SphericalViews.jl:606-1011` | Owner-to-root Isend/Recv, all-to-all of cells (684-691), ring accumulation (997-1011) | B candidates (sparse alltoallv, ordered ring reduce) |
| `pkg/src/Equilibrium.jl:518-522` | HSEMHS communicator selection (COMM_SELF when serial) | C |
| `ffno/service/fsdp_service.py:31-130` | Protocol version, `COMMAND_TIMEOUT`, `read_array`/`write_array`, `broadcast_command` (gloo command group), `run_p2p`, `configure_p2p_batch`, `start_process_group` (gloo/NCCL with warm-up) | **A** |
| `fsdp_service.py:134-200` | `_p2p_groups`, `scatter_h`, `gather_h` (root slab scatter and gather of Fortran-order arrays) | **B** |
| `fsdp_service.py:216-245` | Per-rank memory entries | A |
| `fsdp_service.py:246-445` | `serve`: accept, HELLO/READY handshake, command loop, SHUTDOWN/DISCONNECT/MEMORY, PREDICT/JVP/VJP dispatch, SAME_INPUTS and FIXED_HEIGHTS flags | **M**: the generic command server (accept, handshake, broadcast_command loop, SHUTDOWN, DISCONNECT, MEMORY) is A. The dispatch of operations, the shapes and `held_inputs` are C. |
| `fsdp_service.py:447-520` | `main`: plain process versus torchrun bootstrap (458-464), faulthandler with an opt-in periodic dump (485-492), gloo command group (495), failure print and teardown | **M**, mostly A |
| `ffno/service/fsdp_diagnostics.py` (241) | `RankDiagnostics`: per-rank logs, core dumps, version, NCCL, environment, library snapshot, memory, array statistics, module hooks | **M**: A, except `install_model_hooks`, which is model specific |
| `ffno/distributed_inference.py:103-117, 162-252` | `partition_range`/`partition_sizes`, `_p2p_exchange`, `_P2PAllToAll` (differentiable uneven all-to-all for gloo), `_all_to_all_tensor_list` (forward-mode dual handling, functional all_to_all on NCCL) | **B** |
| `distributed_inference.py:254-560` | `DistributedGroupNorm`, distributed spectral conv and height ops | D (uses B) |
| `ffno/service/fsdp_runtime.py:46-53, 107-115` | `service_device_type`, `_sum_over_ranks` | A/B. The rest is D. |

---

## 2. Environment variables for distribution, communication and timeouts

Cat column: **G** = generic (rename to a `DB_*` prefix in DistributedBridge), **A** = app-specific, **G/A** = mixed.

### 2.1 Julia side

| Variable | Default | Reader (file:line) | Cat |
|---|---|---|---|
| `FFNO_GPU_CONNECT_TIMEOUT` | `[parallel] gpu_connect_timeout_seconds` = 30 | `pkg/src/Parallel.jl:680` (parsed at 662-669); config at `pkg/src/IO.jl:696` | G |
| `FFNO_GPU_STATUS_TIMEOUT` | `[parallel] gpu_status_timeout_seconds` = **0 (disabled)** | `Parallel.jl:682`; `IO.jl:697` | G |
| `FFNO_GPU_DIAGNOSTIC_INTERVAL` | 30 s | `Parallel.jl:811`; `IO.jl:698` | G |
| `FFNO_GPU_DIAGNOSTICS_DIR` | config, else `gpu-control-diagnostics-slurm-$JOBID`, else none | `Parallel.jl:672`; `FSDPService.jl:273`; `DefaultModelFactory.jl:37` | G |
| `FFNO_GPU_CONTROL_HOST` | `getipaddr()` | `Parallel.jl:696`; `FSDPService.jl:269` | G |
| `FFNO_FSDP_SERVICE_HOST` | `FFNO_GPU_CONTROL_HOST`, else hostname | `FSDPService.jl:269` | G |
| `FFNO_FSDP_SERVICE_PORT` | a free port | `FSDPService.jl:270` | G |
| (service connect timeout) | `max(180, gpu_connect_timeout_seconds)`; 300 in the probe | `DefaultModelFactory.jl:55`; the kwarg at `FSDPService.jl:272` | G (not overridable through the environment) |
| `FFNO_FSDP_SHUTDOWN_TIMEOUT` | 60 | `FSDPService.jl:382` | G |
| `FFNO_FSDP_LAUNCHER` | `scripts/ffno_fsdp_service.sh` | `DefaultModelFactory.jl:56`; `scripts/ffno_population_tangents.jl:62` | G/A |
| `FFNO_THREADS_PER_RANK` | `Threads.nthreads()` | `IO.jl:683` | G |
| `FFNO_JOB_END_EPOCH` | none (sbatch derives it from `squeue %e`) | `pkg/src/Execution.jl:726`; set at `run_slurm_inversion.sbatch:78-84` | G |
| `FFNO_RESTART_FILE` | `<run>/outputs/RESTART` | `Execution.jl:738`; sbatch 92 | G/A |
| `FFNO_INITIAL_CONTROLS_CHECKPOINT` | none | `Execution.jl:739` | A |
| `FFNO_POPULATION_MODEL_ORDER` | alphabetical | `DistributedForward.jl:241` | A |
| `FFNO_CPUS_PER_NODE` | none | `pkg/scripts/preflight_inversion.jl:163` | G |
| `FFNO_SBATCH_ARGUMENTS` | "" | `preflight_inversion.jl:123` | G |
| `PMI_RANK`, `OMPI_COMM_WORLD_RANK`, `SLURM_PROCID` | "0" | `pkg/scripts/invert.jl:3` (rank before MPI init) | G |
| `PMI_SIZE`, `OMPI_COMM_WORLD_SIZE` | "1" | `pkg/test/mpi_camera_stokes_worker.jl:5` | G |
| `SLURM_JOB_ID`, `SLURM_STEP_ID`, `SLURM_NODEID`, `SLURM_LOCALID` | "" | `Diagnostics.jl:55,130`; `Parallel.jl:674` | G |
| `GPU_TIMEOUT_DIAGNOSTICS_DIR` | required | `mpi_gpu_status_timeout_worker.jl:3` | G (test) |
| `FFNO_GPU_PROBE_LAUNCHER` | `scripts/nested_gpu_step.sh` | `runtime_hybrid_gpu_probe.jl:30` | G (test) |
| `FFNO_RUNTIME_CASE_DIR` | pwd | the runtime probes (`runtime_mpi_probe.jl:8`, etc.) | G (test) |
| `LM_VALIDATION_LINEAR_SOLVER`, `LM_*` | dense | `validate_analytic_lm_mpi.jl:9-10,30` | A |
| `OMPI_MCA_pml=ob1`, `OMPI_MCA_btl=sm,self` | forced by the validate drivers | `validate_phase4_restart.jl:11-12` and the other drivers | G (test) |

### 2.2 Shell launchers and Slurm

| Variable | Default | Reader | Cat |
|---|---|---|---|
| `FFNO_SRUN_ARGS` | "" | `run_slurm_inversion.sbatch:130`; `initialize_environment.sh:55-57` (MPIPreferences mpiexec) | G |
| `FFNO_MPI_ABI` | "" (auto) | `initialize_environment.sh:55-59` | G |
| `FFNO_FSDP_SRUN_ARGS` | "" | `ffno_fsdp_service.sh:37,41` | G |
| `FFNO_FSDP_GPUS_PER_NODE` | `SLURM_GPUS_PER_NODE##*:` | `ffno_fsdp_service.sh:27`; `nested_gpu_step.sh:22`; sbatch 148 | G |
| `FFNO_FSDP_CPUS_PER_NODE` | 8 | `ffno_fsdp_service.sh:32`; `nested_gpu_step.sh:27` | G |
| `FFNO_FSDP_PYTHON` | python3 | all launchers (`ffno_fsdp_service.sh:33`, `_local.sh:16`, `_cpu_hosts.sh:19`, `run_gloo_control.sh:10`) | G |
| `FFNO_FSDP_NPROC` | 1 | `ffno_fsdp_service_local.sh:17` | G |
| `FFNO_FSDP_MASTER_PORT` | `29500 + $$ % 1000` (local, cpu_hosts); `26000 + JOBID % 20000` (Slurm, not overridable) | `_local.sh:18`; `_cpu_hosts.sh:23`; `ffno_fsdp_service.sh:35` | G |
| `FFNO_FSDP_CPU_HOSTS`, `FFNO_FSDP_NPROC_PER_NODE` (8), `FFNO_FSDP_IFACE` (required) | | `ffno_fsdp_service_cpu_hosts.sh:16,21,22` | G |
| `GLOO_SOCKET_IFNAME` | set from `FFNO_FSDP_IFACE` | `_cpu_hosts.sh:26` | G |
| `FFNO_FSDP_REMOTE_SETUP` | `true` | `_cpu_hosts.sh:20`; `_ssh.sh:22` | G |
| `FFNO_FSDP_CPU_THREADS` | cores / domains | `ffno_fsdp_cpu_rank.sh:11,14` | G |
| `FFNO_FSDP_DIAGNOSTICS` | 0 | `ffno_fsdp_service.sh:77` (per-rank torchrun logs); `fsdp_diagnostics.py:35` | G |
| `FFNO_GLOO_GPUS_PER_NODE` (1), `FFNO_GLOO_CPUS_PER_NODE` (2), `FFNO_GLOO_IDLE_SECONDS` (3) | | `run_gloo_control.sh:11-12`; `runtime_gloo_control_probe.py:25` | G (test) |
| `TORCH_NCCL_ASYNC_ERROR_HANDLING=1` | set **only** in probes and runtime tests | `nested_gpu_step.sh:39`; `run_gloo_control.sh:24`; `run_runtime_tests.sh:40`. **Not set in the production launcher `ffno_fsdp_service.sh`.** | G |
| `NCCL_DEBUG` | INFO in nested_gpu_step, WARN in gloo_control | `nested_gpu_step.sh:40`; `run_gloo_control.sh:25` | G |
| `NCCL_P2P_DISABLE=1` | bf16 part only | `run_regression.sh:100` | G |
| `NCCL_SOCKET_IFNAME`, `NCCL_CROSS_NIC`, `NCCL_NET_GDR_LEVEL`, `NCCL_PROTO`, `FI_PROVIDER`, `FI_MR_CACHE_MONITOR`, `FI_CXI_*`, `OMPI_MCA_pml/mtl/mtl_ofi_av` | site file | `site_environment.example.sh:36-37`; `docs/run-directory.md:382-400` (Olivia) | G (site) |
| `FFNO_SITE_ENV`, `FFNO_SITE_CONTEXT`, `FFNO_SBATCH_ARGS` | | `submit_slurm.sh:69-76`; `run_slurm_inversion.sbatch:37-42`; `run_login_preflight.sh:19-24` | G |
| `FFNO_JULIA`, `FFNO_JULIA_PROJECT`, `FFNO_JULIA_DEPOT`, `FFNO_PREFLIGHT_JULIA(_DEPOT/_PROJECT)` | | `initialize_environment.sh:13-24`; `run_login_preflight.sh:26-46` | G |
| `FFNO_SERVICE_REQUIRED` | asked of the configuration | sbatch 106-115 | A |
| `CUDA_DEVICE_ORDER` | PCI_BUS_ID | sbatch 123 | G |
| `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` | 1 | sbatch 125-127 | G |
| `RUNTIME_TESTS_{JULIA,PYTHON,GPU_SETUP,RANKS(2),THREADS(4),SUITE_SECONDS(3600)}`, `RUNTIME_TESTS_NODE_SETUP` | | `run_runtime_tests.sh:24-26,33,47,83`; `runtime_tests/srun:13` | G (test) |
| `REGRESSION_*` | see 1.1 | `run_regression.sh:40-50` | G (test) |

### 2.3 Python service

| Variable | Default | Reader | Cat |
|---|---|---|---|
| `FFNO_FSDP_COMMAND_TIMEOUT_SECONDS` | 7 days | `ffno/service/fsdp_service.py:35` (gloo command group timeout, 495) | G |
| `FFNO_SERVICE_P2P_BATCH` | 0 (all peers in one batch; k>0 is gloo only) | `fsdp_service.py:101` | G |
| `FFNO_SERVICE_COPY_THREADS` | 8 | `fsdp_service.py:81` | G |
| `FFNO_FSDP_TRACEBACK_INTERVAL` | 0 (off) | `fsdp_service.py:490` | G |
| `FFNO_FSDP_DEVICE` | cuda | `ffno/service/fsdp_runtime.py:49`; `distributed_inference.py:68` | G |
| `FFNO_FSDP_CPU_MEMORY_GB` | none | `distributed_inference.py:72` | G |
| `FFNO_FSDP_RANK_DIAGNOSTICS_DIR` | next to the manifest | `fsdp_diagnostics.py:53` | G |
| `FFNO_FSDP_CORE_DUMPS` | 0 | `fsdp_diagnostics.py:81` | G |
| `FFNO_BATCHED_CPU_THREADS` | 1 next to a GPU | `fsdp_service.py:470` | G/A |
| `RANK`, `WORLD_SIZE`, `LOCAL_RANK`, `LOCAL_WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT` | synthesised for a plain process | `fsdp_service.py:458-465`, 232, 249; `fsdp_runtime.py:141`; `batched_backend.py:238` | G |
| `FFNO_FSDP_PRECISION`, `FFNO_FSDP_RELEASE_CACHE`, `FFNO_FSDP_UNCHECKPOINTED_BLOCKS`, `FFNO_FSDP_PASS_COPIES`, `FFNO_SERVICE_MODE`, `FFNO_BATCHED_*`, `FFNO_LINEARISATION(_LOG)` | see `docs/runtime.md:204-229` | `fsdp_service.py:208`; `fsdp_runtime.py:96,101,212,218,425`; `service_model.py:38,67,75,76,147`; `batched_backend.py:226,237,473`; `batched_derivatives.py:308` | A |

Not documented in `docs/runtime.md`: `FFNO_GPU_CONNECT_TIMEOUT`, `FFNO_GPU_STATUS_TIMEOUT`, `FFNO_GPU_DIAGNOSTIC_INTERVAL`, `FFNO_SERVICE_COPY_THREADS`, `FFNO_FSDP_TRACEBACK_INTERVAL`, `FFNO_FSDP_RANK_DIAGNOSTICS_DIR`, `FFNO_FSDP_PASS_COPIES`, `FFNO_SRUN_ARGS` and `FFNO_MPI_ABI` (the last two are in `run-directory.md`), and `FFNO_RESTART_FILE`.

---

## 3. Launch topology, cluster settings and MPIPreferences

### 3.1 Independent topologies

| Mode | Julia ranks | Python ranks | Link |
|---|---|---|---|
| **Slurm production** (`run_slurm_inversion.sbatch` plus `ffno_fsdp_service.sh`) | Step 1: `srun --kill-on-bad-exit=1 $FFNO_SRUN_ARGS --gres=none --nodes=N --ntasks=T --ntasks-per-node=T/N --cpu-bind=cores --cpus-per-task=C`, with `CUDA_VISIBLE_DEVICES=-1` (sbatch 161-168) | Step 2, started by **Julia rank 0** as a child process: `srun --overlap --exact --kill-on-bad-exit=1 --mpi=none $FFNO_FSDP_SRUN_ARGS --cpu-bind=none --ntasks=N --ntasks-per-node=1 --gpus-per-node=G --cpus-per-task=8`, then one `torchrun` per node with `--nproc_per_node=G --rdzv_backend=static`, NCCL (`ffno_fsdp_service.sh:41-90`) | TCP from rank 0 to service rank 0 on the first host in the nodelist; host from `FFNO_GPU_CONTROL_HOST`/hostname |
| Same allocation, separate GRES | Julia: `--gres=none` | Service: `--gpus-per-node` | Same nodes; `--overlap` shares the CPUs |
| **Local** | `mpiexec -n R` or one process | `ffno_fsdp_service_local.sh`: one process with all visible GPUs, or `torchrun --standalone` | 127.0.0.1 |
| **Remote GPU host** | MPI on CPU nodes | `ffno_fsdp_service_ssh.sh` (`ssh -tt`) | `FFNO_FSDP_SERVICE_HOST:PORT` |
| **CPU hosts with gloo** | any | `ffno_fsdp_service_cpu_hosts.sh`: `ssh -tt` to every host, one torchrun per host, static rendezvous, `GLOO_SOCKET_IFNAME`, NUMA-bound ranks (`ffno_fsdp_cpu_rank.sh`), all CPU (`FFNO_FSDP_DEVICE=cpu`, gloo with `_P2PAllToAll` for uneven pieces, `distributed_inference.py:176-196,237-238`) | `FFNO_FSDP_SERVICE_HOST` must equal the first CPU host |
| **Runtime tests** (`run_runtime_tests.sh`) | MPI.jl `mpiexec -n 2` on the GPU host | GPU steps through the stand-ins `runtime_tests/srun` (ssh per node) and `scontrol` | localhost |

Within the service there are always two process groups: the default group (NCCL on GPU or gloo on CPU, `fsdp_service.py:115-130`) and a **gloo command group** (`fsdp_service.py:495`). Idle workers block on a socket wait instead of spinning a core inside an NCCL object broadcast (`fsdp_service.py:59-65`). `runtime_gloo_control_probe.py` validates exactly this.

The two topologies are independent: the Julia rank count (`--ntasks`) and the service world (nodes × GPUs) are chosen separately, and both are bounded by the data split (`nx ≥ world`, `fsdp_service.py:344-347`; and `nx/ranks ≥ min_columns_per_rank`).

### 3.2 Cluster-specific settings

- **Olivia (Sigma2; GH200; HPE Slingshot):** `docs/run-directory.md:351-460`. The job uses `--network=job_vni`, and the nested service step needs `FFNO_FSDP_SRUN_ARGS="--network=no_vni"`; without it the step fails to start (`run-directory.md:447`). Other settings: `FFNO_SRUN_ARGS=--mpi=pmix` and `FFNO_MPI_ABI=OpenMPI`; `FI_PROVIDER=cxi`, `FI_MR_CACHE_MONITOR=userfaultfd` and `FI_CXI_*` (rendezvous alt_read, queue sizes, hybrid matching); `NCCL_SOCKET_IFNAME=hsn0..3`, `NCCL_CROSS_NIC=1`, `NCCL_NET_GDR_LEVEL=PHB` and `NCCL_PROTO=^LL128`; `OMPI_MCA_pml=cm` and `mtl=ofi`. The login and compute nodes have different CPU architectures (x86 versus ARM), hence the separate depots (`run_login_preflight.sh`).
- **Hard-coded `--network=no_vni`** in `nested_gpu_step.sh:44` and `run_gloo_control.sh:29`. These probes are therefore Slingshot-only on a real cluster; they work in the stand-in mode only because the srun stand-in drops options. They should use `$FFNO_FSDP_SRUN_ARGS`.
- Olivia history recorded in the code: a schedule of one P2P batch per peer hung job 3461716 (`fsdp_service.py:92-99`; `tests/test_fsdp_service_slabs.py:4-5`). A nested srun's PROCID order did not follow the nodelist, which led to static rendezvous (`ffno_fsdp_service.sh:53-58`). A logical `../..` through a symlink broke the repository path in job 3399338 (`ffno_fsdp_service.sh:10-12`). A periodic faulthandler dump caused a SIGSEGV in job 2622023 (`fsdp_service.py:486-489`). OFI teardown masked errors at finalize (`runtime_hybrid_gpu_probe.jl:70-75`).
- **Betzy:** mentioned only in a bandwidth comment (`ffno/service/batched_backend.py:209`, A100 staging rates). No Betzy site file or setting exists in this repository.
- **eagle7:** not referenced anywhere in the repository. Regression hosts are injected only through `REGRESSION_*_HOST`.
- **Heterogeneous jobs:** none (no `hetjob`, `--het-group` or `packjob` anywhere).

### 3.3 MPI.jl and MPIPreferences

- `pkg/Project.toml:16-17,42-43` lists MPI 0.20 and MPIPreferences 0.1. The repository has no `LocalPreferences.toml`, so locally MPI.jl uses its default JLL MPI, and `run_regression.sh:70` and `run_runtime_tests.sh:46` take `mpiexec` from `MPI.mpiexec()`.
- In a job, `initialize_environment.sh:55-60` calls `MPIPreferences.use_system_binary(mpiexec=\`srun $FFNO_SRUN_ARGS --exact --cpu-bind=cores\`, abi=$FFNO_MPI_ABI)`. It then re-instantiates and precompiles in a fresh process (64-69), because the preference changes artifact selection. Each job writes the preference into a disposable per-run project (`prepare_environment.jl`; `FFNO_JULIA_PROJECT` defaults to `<run>/julia-environment`).
- `docs/runtime.md:35-36,135-136` documents a manual `MPIPreferences.use_system_binary()` call for non-Slurm MPI.
- There is no test of the MPIPreferences step itself. `slurm_environment_setup.jl` checks only by string matching that the initializer runs before srun.

---

## 4. Failure and timeout mechanisms

| Mechanism | Where | Behaviour | Tested by |
|---|---|---|---|
| **MPI.Abort on rank failure** | `Parallel.jl:44-51`; call sites `Execution.jl:575,660` and `DefaultModelFactory.jl:48,58,74` | Prints `FFNO_RANK_FAILURE rank=` and calls `MPI.Abort(comm,1)` when size>1, so the peers do not hang in their next collective | **Nothing** (no multi-rank test triggers it) |
| **Thread guard** | `Parallel.jl:105-109` | Any MPI call from a non-initialising thread throws. Raw MPI calls in `Gradients.jl:104` and `MultiCameraRuntime.jl:289` skip it. | `parallel_runtime.jl` (serial only) |
| **Refusal of `enabled=false` under a multi-rank launch** | `Parallel.jl:86-89` | Avoids colliding serial runs | none |
| **Rank-0 GPU control plane** | `Parallel.jl:678-801` | Root listens on an ephemeral TCP port, broadcasts the endpoint, then a barrier. The root accept loop has a **connect timeout** (Timer closes the server, 707-725). Non-root ranks retry connect until the deadline (727-737). A pre-launch barrier follows. The root runs the launcher and catches its exception (750-754), then **fans out success or failure** to every peer over the sockets (757-767). Non-root ranks wait with a **status timeout** (Timer closes the socket, 770-788), followed by a post-launch barrier and a rethrow on every rank (797). Long launches never sit inside an MPI collective. | `mpi_gpu_status_timeout_worker.jl` (status timeout and recovery); `runtime_hybrid_gpu_probe.jl failure` (failure fan-out and recovery); `mpi_hybrid_worker.jl` (runs exactly once). **The accept/connect timeout is untested.** `mpi_phase4_failure_worker.jl` is orphaned. |
| **Per-rank control-plane diagnostics** | `Diagnostics.jl:110-151`; `Parallel.jl:803-824` | Event log, resource CSV (RSS, HWM, GC, load, Slurm ids) and failure log per rank. A periodic monitor task with a wakeable timer (132-148). `diagnostic_location` is appended to errors. | `mpi_gpu_status_timeout_worker.jl:27-31` |
| **Service connect** | `FSDPService.jl:235-259, 287-293` | Retries until a deadline (180 s, or more); fails early if the launcher process exits; kills the launcher on failure | none directly (the runtime FSDP probe covers the success path) |
| **Service response check** | `FSDPService.jl:112-121` | An empty or short line raises "truncated FSDP service response" (the service died mid-request) | `phase6_fsdp_protocol.jl:97-146` |
| **Julia client socket read** | `FSDPService.jl:100-121` | **No timeout and no heartbeat.** It blocks in `readline` or `unsafe_read` until the service closes the socket. | none |
| **Graceful shutdown escalation** | `FSDPService.jl:381-420` | SHUTDOWN, then BYE, then wait `FFNO_FSDP_SHUTDOWN_TIMEOUT` (60 s), then SIGTERM, 10 s, SIGKILL. Problems are returned, not thrown. Idempotent. | `phase6_fsdp_protocol.jl:126-145` (dead-service path only) |
| **Collective close of services** | `FSDPService.jl:454-463` | Through `launch_gpu!`, so non-root ranks are not left waiting | runtime FSDP probe |
| **`close_model_resources!`** | `Execution.jl:665+` | Always attempts both closes and logs rather than throws. Runs after `abort_on_rank_failure` in the catch path. | `phase6_fsdp_protocol.jl` |
| **Soft stop** | `ScalableSolvers.jl:86-100` (L-BFGS), `LevenbergMarquardt.jl:38-56`, `MatrixFreeLM.jl:340` | Rank 0 decides `:stop_requested` (stop file) or `:walltime` (`deadline` from `FFNO_JOB_END_EPOCH`, compared with margin × longest iteration + reserve) and **broadcasts** the verdict. A checkpoint is saved and the outputs written. | `soft_stop_resume.jl` (serial) |
| **In-allocation restart** | sbatch 92-96, 158-183; `Execution.jl:734-750` | Touching `FFNO_RESTART_FILE` makes LM stop after its checkpoint; the sbatch loop then copies the checkpoint, re-initialises the environment and starts the next segment | `slurm_environment_setup.jl:126-173` (stand-ins) |
| **Slurm step kill** | `--kill-on-bad-exit=1` on both steps (sbatch 161; `ffno_fsdp_service.sh:41`) | One dead task kills the step | not testable locally |
| **ssh teardown** | `ssh -tt` (SIGHUP to the remote side) in `_ssh.sh:24-25`, `_cpu_hosts.sh:39-40` and `runtime_tests/srun:16-17`; `wait -n` plus a kill trap | The first host exit ends all hosts; a dead client hangs up the remote side | none (`cpu_hosts` and `ssh` launchers untested) |
| **Python service command wait** | `fsdp_service.py:35,495` | gloo command-group timeout of 7 days. A dead client ends the service through rank 0's socket returning EOF, which becomes DISCONNECT (306-308). | `test_ffno_service.py` (normal shutdown) |
| **Python array receive** | `fsdp_service.py:38-48` | Raises `EOFError` if the client disconnects mid-array | none |
| **Service failure report** | `fsdp_service.py:503-515` | Prints `FFNO_FSDP_SERVICE_FAILURE rank=` with the traceback, records it in diagnostics, destroys the process groups | none |
| **NCCL timeouts** | `start_process_group` (`fsdp_service.py:115-130`) passes **no timeout** (torch default). Probes: 120 s (`runtime_gpu_collective_probe.py:74`), 60 s (`runtime_gloo_control_probe.py:15-16`). | `TORCH_NCCL_ASYNC_ERROR_HANDLING=1` is set only in probes and tests, **not in production** `ffno_fsdp_service.sh` | probes |
| **faulthandler** | `fsdp_service.py:485-492` | Always on for fatal signals; periodic dump opt-in (`FFNO_FSDP_TRACEBACK_INTERVAL`) | none |
| **Core dumps** | `fsdp_diagnostics.py:79-95` | Opt-in `FFNO_FSDP_CORE_DUMPS=1` | none |
| **NCCL first-op warm-up** | `fsdp_service.py:130` | An `all_reduce` before the first P2P batch, so the first scatter is not the communicator's first operation | `test_fsdp_service_slabs.py:217-223` |
| **P2P schedule guard** | `fsdp_service.py:92-112` | Bounded batches refused over NCCL, validated before any communication | `test_fsdp_service_slabs.py:204-215` |
| **Heartbeats** | Only in the probes: `runtime_mpi_probe.jl:19-25`, `runtime_hybrid_gpu_probe.jl:20-26`, `runtime_fsdp_service_probe.jl:15-21`, `runtime_phase6_memory_probe.jl`, `runtime_gpu_collective_probe.py:43-52` (5 s "watchdog_alive" log lines) | Evidence only; nothing acts on them | n/a |
| **Runtime-test watchdog** | `run_runtime_tests.sh:63-71` | `timeout --signal=TERM --kill-after=15s`. A timeout case expects exit 124 or 137 plus a marker. `pkill -f case_dir` clears stragglers. | itself |
| **Finalize skipped after an exception** | `runtime_hybrid_gpu_probe.jl:70-75`, `runtime_fsdp_service_probe.jl:91-96` | Avoids OFI teardown aborts masking the error | n/a |
| **Thread-pool failure** | `ProductionGradients.jl:543` `_wait_all_rethrow`; `batched_backend.py` worker exception ends the pass | Local, not distributed | `test_batched_backend.py:103` |

**Memory diagnostics:**
- Julia: `Diagnostics.jl` resource snapshots (VmRSS/VmHWM from `/proc/self/status`, 27-56); `FSDPService.jl:329-378` `log_memory` (a collective gather of each rank's RSS/HWM and the node's MemAvailable, plus the service's MEMORY GPU peaks); `DistributedForward.jl:354-358` alloc/GC churn with allreduce_max per phase; `distributed_memory_report` (`DistributedForward.jl:480`).
- Python: `fsdp_diagnostics.record_memory` (140) and the MEMORY command (`fsdp_service.py:216-245, 315-329`). CPU ranks read `/proc/self/statm` and `ru_maxrss`.
- Tests: `runtime_phase6_memory_probe.jl` (RSS budget), `test_fsdp_service_memory.py`, and the peak-device-memory assertions in `test_fsdp_service_slabs.py`.

---

## 5. Gaps: communication behaviour with no existing test

1. **`abort_on_rank_failure` and `MPI.Abort`** (`Parallel.jl:44-51`): no test checks that one rank's exception terminates every rank within a bounded time. Needed in DistributedBridge: a worker where rank k throws, run under the `run_case`-style timeout, expecting a non-zero exit, the `RANK_FAILURE` marker and no hang.
2. **GPU control-plane connect and accept timeout** (`Parallel.jl:707-737`): only the status timeout is tested. Needed: a peer that never connects, or a blocked endpoint.
3. **`mpi_phase4_failure_worker.jl` is orphaned.** Launcher-failure fan-out is covered only by the GPU runtime probe, so it is never checked on the CPU-only `mpi` part.
4. **The rank-0 launcher hanging forever with the production default `gpu_status_timeout_seconds=0`** (`IO.jl:697`): non-root ranks wait indefinitely. There is no test or guard, and the default may deserve a non-zero value.
5. **No client-side timeout or heartbeat on the Julia-to-service socket** (`FSDPService.jl:100-121`). A service that hangs without closing the socket (for example NCCL stuck before the watchdog fires, or with async error handling off in production) blocks rank 0 and therefore every rank. Untested. The service-side half-open connection (`fsdp_service.py:38-48` EOF mid-array) is also untested.
6. **`TORCH_NCCL_ASYNC_ERROR_HANDLING` and NCCL timeout in production:** not set by `ffno_fsdp_service.sh`, and `start_process_group` uses torch's default timeout. No test checks that the production launcher turns an NCCL stall into an exit.
7. **The runtime suite has no hybrid GPU stall case**, although `runtime_hybrid_gpu_probe.jl` and `nested_gpu_step.sh` support `stall`. `run_runtime_tests.sh:99-110` runs success, failure, vjp and ffno_vjp only, so a stall in a nested GPU step propagating to the MPI ranks through the status timeout is untested.
8. **Launchers with no test:** `ffno_fsdp_service_cpu_hosts.sh` (multi-host gloo: IP discovery, `GLOO_SOCKET_IFNAME`, first-exit teardown), `ffno_fsdp_service_ssh.sh`, `ffno_fsdp_cpu_rank.sh` (NUMA binding), and the `ssh -tt` SIGHUP teardown. Only `ffno_fsdp_service.sh` (rendezvous order, `test_fsdp_service_launcher.py`) and `_local.sh` (`test_ffno_service.py`) are exercised.
9. **Multi-node MPI or NCCL in any automated suite:** everything runs on one host (stand-in srun). There is no test for a nodelist with ranges, because the `scontrol` stand-in handles only comma lists (`runtime_tests/scontrol:2`). There is also no test that `--network=no_vni`/`FFNO_FSDP_SRUN_ARGS` reaches the step.
10. **MPIPreferences binding** (`initialize_environment.sh:55-69`): no execution test, only string checks. There is no test that `MPI.mpiexec()` resolves to srun or to the system ABI.
11. **Multi-rank soft stop and restart:** `soft_stop_resume.jl` is serial. The root-broadcast verdict (`ScalableSolvers.jl:86-100`) is never run on several ranks; the phase5/6 validators cover restart across topologies but not the stop-file or deadline stop.
12. **`exchange_halos_vjp[!]` adjointness across ranks:** `mpi_hybrid_worker.jl` checks the forward halo only. The adjoint is covered indirectly by equilibrium and regularisation parity. A synthetic test of the dot product <H x, y> = <x, Hᵀ y> on 1-4 ranks, with both decompositions, uneven tiles and width>1, is missing. The duplicate halo adjoint in `ProductionGradients.jl:190-225` has no direct test either.
13. **`exchange_halos` on `:cartesian_2d` with corners:** the hybrid worker uses the default decomposition with 4 ranks on a small grid. No test combines widths >1, 2-D grids with every tile neighbour, and uneven splits.
14. **`gather_field!`/`distribute_field!` with a scratch buffer shorter than a tile, and tag collisions** between concurrent level transfers: not tested.
15. **`column_response.jl` MPI work queue** (`ANY_SOURCE` master/worker): no test.
16. **`SphericalViews.jl` point-to-point patterns** (sparse all-to-all of cells at 684-691, ring accumulation at 997-1011): tested only through bit-identity of spectra. No synthetic test.
17. **`_P2PAllToAll` and `_all_to_all_tensor_list` backward and forward-mode duals over gloo with uneven pieces:** covered only through FFNO model tests that need a checkpoint (`test_fsdp_cpu_gloo.py`). A synthetic gradcheck is missing.
18. **gloo command group timeout:** with the 7-day default, a worker blocked in `broadcast_command` after rank 0 dies is ended only by torchrun or Slurm. No test checks service teardown when rank 0 fails, or when a non-zero rank dies mid-request; the probes inject failures only in the probe script, not in the real `serve` loop.
19. **`log_memory` / MEMORY failure tolerance** ("a report only", `FSDPService.jl:360-365`): no test where the service cannot answer.
20. **The `run_regression.sh` driver itself:** no per-part timeout, no test, and the `mpi` part stops at the first failure under `set -e`.

### Re-express in DistributedBridge with synthetic data
`mpi_hybrid_worker.jl` (minus the forward parity at 36-60), `mpi_gpu_status_timeout_worker.jl`, `mpi_phase4_failure_worker.jl`, `mpi_coordinates_worker.jl` (generic round trip), `parallel_runtime.jl`, `runtime_mpi_probe.jl`, `runtime_hybrid_gpu_probe.jl` (success, failure, stall), `runtime_gpu_collective_probe.py` (success, failure, stall, vjp), `runtime_gloo_control_probe.py`, the framing and dead-service parts of `phase6_fsdp_protocol.jl` plus `fake_fsdp_backend.jl`, `tests/test_fsdp_service_slabs.py`, `tests/test_fsdp_service_launcher.py`, the generic half of `tests/test_fsdp_service_memory.py`, a synthetic version of `tests/test_ffno_service.py` (an echo/linear-operator backend through the local launcher), the topology-independent checkpoint half of `mpi_phase4_restart_worker.jl`, the `run_case` harness and stand-ins of `run_runtime_tests.sh`, the PATH-stand-in sbatch technique of `slurm_environment_setup.jl`, and the generic parts of `submission_preflight.jl` (layout parsing and CPU budget).

### Must stay in FFNOML
The camera, equilibrium, rank_mesh, spherical, spherical_inversion, analytic_lm and phase4/5/6 workers and their validators; `runtime_fsdp_service_probe.jl`; `runtime_phase6_{solver,memory}_probe.jl` (the RSS-budget idea can be generalised); `runtime_phase1_to_phase6_regression.jl`; the `ffno_vjp` modes; `validate_muspel_reference.jl`; `test_fsdp_cpu_gloo.py`; `test_fsdp_vjp_fixed_heights.py`; `test_batched_backend.py`, `test_bf16_model.py` and `test_ffno_passes.py`; `batched_service.jl`; `fsdp_only_architecture.jl`; and the FFNO-specific asserts of `slurm_environment_setup.jl`, `submission_preflight.jl` and `soft_stop_resume.jl`. After extraction, FFNOML should keep thin integration tests that run its PREDICT/JVP/VJP dispatch over the DistributedBridge server and client.
