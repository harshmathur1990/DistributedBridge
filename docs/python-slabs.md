# Slab scatter and gather (Python)

`distributed_bridge.torch` moves a large array held by one process to many processes and back: rank 0 holds the whole
array on its host, cuts it into slabs along one axis, and sends each rank its slab; afterwards it gathers the slabs back
into one array. This is the pattern of a root process that receives work from another application (for example a Julia
MPI program, over a socket) and spreads it over GPU workers.

```python
import numpy as np
import torch
from distributed_bridge.torch import start_process_group, scatter_slabs, gather_slabs

device = torch.device("cuda", local_rank)          # or torch.device("cpu") for gloo
start_process_group(device)                        # torchrun's environment, or init_method=..., rank=..., world_size=...

shape, axis = (6, 64, 512, 512), 2                 # the global array and the axis cut into slabs
whole = np.asfortranarray(...) if rank == 0 else None
local = scatter_slabs(whole, shape, axis, device)  # this rank's slab: a C-contiguous host tensor
result = compute(local)                            # the application's work, same shape as `local` here
gathered = gather_slabs(result, shape, axis, device)   # rank 0: an array of `shape` in Fortran order; others: None
```

## Layout and ownership

| | Rank 0 | Other ranks |
|---|---|---|
| `scatter_slabs` input | array of the global shape, Fortran (column-major) order, on the host | ignored (pass `None`) |
| `scatter_slabs` result | its own slab, C-contiguous host tensor with its own storage (a copy) | its own slab, C-contiguous host tensor |
| `gather_slabs` input | its own slab (any array of the slab's shape) | its own slab |
| `gather_slabs` result | new host array of the global shape, Fortran order | `None` |

Fortran order on rank 0 matches what a Julia or Fortran program sends, so the array goes out or comes in without a
transposing copy. Slabs are balanced: along an axis of length n over p ranks, the first n mod p ranks own one element
more (`distributed_bridge.partition_range`). A rank may own an empty slab; it still takes part in every transfer.

Rank 0's slab never shares memory with its input array: the application may overwrite or free the array after the
scatter.

Arrays are converted to `dtype` (default `float32`) if they are not already. The `device` is the one the transfers go
through: with NCCL each slab is staged on the GPU for the transfer, and copied back to the host. No device memory is
held after a call returns.

## Communication schedule

Transfers are point-to-point operations on the default process group:

- rank 0 posts the transfers to **all** other ranks in one `batch_isend_irecv` call, and waits for it;
- every other rank posts one transfer, to or from rank 0.

During a transfer, rank 0's device therefore holds the slabs of all other ranks at once. Posting one batch per peer
instead uses less device memory, but it hung the first scatter of an 8-node job over NCCL (HPE Slingshot, Libfabric
CXI provider): every rank waited in its receive until the NCCL watchdog ended the job. The tests record the actual
`batch_isend_irecv` calls and check this schedule on four ranks.

Over gloo, a bounded batch can be chosen with `start_process_group(device, p2p_batch=k)`: rank 0 then posts batches of
k peers. Over NCCL any k > 0 is rejected before the process group is created, since bounded batches have not been
validated across nodes.

## Starting the process group

`start_process_group(device, p2p_batch=0, **init)` chooses gloo for a CPU device and NCCL for a GPU, and passes `init`
to `torch.distributed.init_process_group`. Over NCCL it also sets the current device, passes `device_id` (on PyTorch
versions that accept it), and performs one all-reduce of a single element. PyTorch requires every rank of a group to
take part when a `batch_isend_irecv` is the group's first operation; the all-reduce makes sure that a later scatter, in
which a rank may have nothing to do with some peers, is never the first.

The P2P batch setting takes effect only once the group is up, after the warm-up: a start that fails leaves the previous
setting in place. If the warm-up fails, the group just created is destroyed and the error raised. Do not retry the start
in the same job: PyTorch does not support reinitialising a process group without synchronisation across all ranks.
Restart the distributed job instead.

## API

| Function | |
|---|---|
| `partition_range(n, rank, world_size)` | the half-open range of `n` elements owned by `rank` |
| `partition_sizes(n, world_size)` | every rank's number of elements |
| `start_process_group(device, p2p_batch=0, **init)` | default process group, P2P batch setting checked first |
| `check_p2p_batch(size, backend)` | the check used by `start_process_group` |
| `scatter_slabs(global_value, global_shape, axis, device, dtype=float32, copy_threads=None)` | this rank's slab |
| `gather_slabs(local_value, global_shape, axis, device, dtype=float32, copy_threads=None)` | the whole array on rank 0 |
| `run_p2p(operations)` | one matched batch of `P2POp`s, waited for |

`copy_threads` raises PyTorch's CPU thread count on rank 0 while it cuts or assembles the whole array.

## Limitations

- Slabs are balanced; caller-chosen slab sizes are not supported yet.
- Only the default process group is used.
- One array per call; several arrays are transferred one after the other.
- No agreement on errors: an argument rejected on one rank raises there, while its peers wait in their transfers until
  the process group times out or the job is ended. Check arguments collectively first, or end the job on failure.
