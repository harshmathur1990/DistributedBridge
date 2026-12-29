"""Slabs of a root-held array: rank 0 cuts an array into balanced slabs along one axis and sends each rank its own, and
gathers the slabs back into one array. The global array is on the host of rank 0 in Fortran (column-major) order, as an
application written in Julia or Fortran hands it over; the slabs are C-contiguous host tensors on every rank.

Transfers are point-to-point over the default process group (NCCL between GPUs, gloo between CPU processes). Rank 0
posts its transfers to all peers in one batch (`dist.batch_isend_irecv`) and every other rank one matching transfer.
Posting one batch per peer instead hung the first scatter of an 8-node job over NCCL (Libfabric/CXI), every rank waiting
in its receive until the NCCL watchdog fired; that schedule is tested (tests/test_slabs.py). During a transfer rank 0's
device holds the slabs of every other rank at once, and no device holds any of it after the call.

Failures: the functions add no communication of their own to agree on errors. An argument rejected on one rank (wrong
shape, bad element type) raises there before that rank communicates, but its peers still enter their transfers and wait
until the process group's timeout or until the job is ended. Check arguments collectively before calling, or end the job
when one rank fails (as an MPI_Abort would).
"""
from contextlib import contextmanager

import numpy as np
import torch
import torch.distributed as dist

from distributed_bridge.partition import partition_range

# rank 0's peers per P2P batch of scatter_slabs and gather_slabs, 0 for all of them (start_process_group)
_P2P_BATCH = 0


def check_p2p_batch(size, backend):
    """Checks a P2P batch setting for `backend` and returns it: 0 (every peer in one batch) or k > 0 peers per batch,
    which is allowed only over gloo, since bounded batches are not validated over NCCL across nodes (k = 1 is the
    schedule that hung)."""
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ValueError(f"P2P batch {size!r}: give 0 (every peer in one batch) or a positive peer count")
    if size > 0 and backend != "gloo":
        raise ValueError(f"P2P batch {size}: bounded P2P batches are only allowed over gloo; over {backend} rank 0 "
                         "sends to every peer in one batch (give 0)")
    return size


def start_process_group(device, p2p_batch=0, **init):
    """The default process group for ranks on `device` (gloo on the CPU, NCCL on a GPU). `p2p_batch` is checked first
    (check_p2p_batch), before any communication, so that a bad value stops every rank alike, and takes effect only once
    the group is up: a failed start leaves the setting as it was. Over NCCL every rank joins the group's first operation
    here (an all-reduce of one element), so that it is not the first scatter's batch_isend_irecv, which as a group's
    first operation needs every rank of the group; if it fails, the group just created is destroyed again and its
    error raised, or, if destroying the group fails too, that error, with the warm-up's as its context. A failed start
    is not meant to be retried in the same job: PyTorch does not support reinitialising a process group without
    synchronisation across all ranks, so restart the distributed job. `init` goes to init_process_group (torchrun's
    environment when empty). Returns the P2P batch setting."""
    global _P2P_BATCH
    backend = "gloo" if device.type == "cpu" else "nccl"
    size = check_p2p_batch(p2p_batch, backend)
    if backend == "gloo":
        dist.init_process_group("gloo", **init)
    else:
        torch.cuda.set_device(device)
        try:
            dist.init_process_group("nccl", device_id=device, **init)
        except TypeError:       # PyTorch versions without device_id
            dist.init_process_group("nccl", **init)
        try:
            dist.all_reduce(torch.zeros(1, device=device))
        except BaseException:
            dist.destroy_process_group()        # an error here propagates, the warm-up's as its __context__
            raise
    _P2P_BATCH = size
    return _P2P_BATCH


def run_p2p(operations):
    """Runs one matched P2P batch and waits for it (nothing for an empty list, as on a single rank)."""
    if not operations:
        return
    for request in dist.batch_isend_irecv(operations):
        request.wait()


def p2p_groups(peers):
    """rank 0's peers in the groups whose transfers go in one P2P batch (start_process_group's p2p_batch)."""
    size = _P2P_BATCH or max(len(peers), 1)
    return [peers[i:i + size] for i in range(0, len(peers), size)]


@contextmanager
def _threads(count):
    """At least `count` torch CPU threads for rank 0's rearranging of whole arrays (unchanged when None)."""
    if count is None:
        yield
        return
    previous = torch.get_num_threads()
    torch.set_num_threads(max(previous, count))
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _dtypes(dtype):
    """The numpy and torch element types of a transfer, the same on every rank (None is not an element type here: numpy
    would read it as float64 for new buffers but keep an array's own type when converting)."""
    if dtype is None:
        raise ValueError("dtype must be an element type (default float32), not None")
    numpy_dtype = np.dtype(dtype)
    return numpy_dtype, torch.from_numpy(np.empty(0, dtype=numpy_dtype)).dtype


def _host_array(value, dtype, shape):
    """`value` as a numpy array of `dtype`, checked against `shape`, in a layout torch.from_numpy accepts: an array with
    negative strides (a reversed view) or strides that are not whole elements (a field of a packed record) is copied,
    any other is used as it is. The check raises on this rank before it communicates; its peers are not told (see the
    module's notes on failures)."""
    array = np.asarray(value, dtype=dtype)
    if array.shape != tuple(shape):
        raise ValueError(f"array of shape {array.shape}, expected {tuple(shape)}")
    if any(stride < 0 or stride % array.itemsize for stride in array.strides):
        array = array.copy(order="K")
    return array


def scatter_slabs(global_value, global_shape, axis, device, dtype=np.float32, copy_threads=None):
    """This rank's slab along `axis` of rank 0's array, as a C-contiguous host tensor on every rank.

    `global_value` (rank 0 only; ignored elsewhere) is an array of `global_shape`, ideally in Fortran order (then no copy
    is made), converted to `dtype` if it is not. Rank 0 cuts every destination's slab on the host and sends them in
    matched P2P batches through `device` (p2p_groups); no device holds any of it after the call. Every rank's slab has
    storage of its own: rank 0's is a copy, never a view of `global_value`, which may be reused or freed afterwards.
    Slabs are balanced (partition_range). `copy_threads` raises torch's CPU threads on rank 0 while it cuts the
    slabs."""
    dtype, torch_dtype = _dtypes(dtype)
    rank = dist.get_rank()
    world = dist.get_world_size()
    h_global = global_shape[axis]
    h0, h1 = partition_range(h_global, rank, world)
    if rank != 0:
        local_shape = list(global_shape)
        local_shape[axis] = h1 - h0
        local = torch.empty(tuple(local_shape), dtype=torch_dtype, device=device)
        run_p2p([dist.P2POp(dist.irecv, local, 0)])
        return local.cpu()
    # the Fortran-ordered array is the C-ordered transpose: a view in the global shape, cut into slabs without copying
    reverse = tuple(reversed(range(len(global_shape))))
    whole = torch.from_numpy(_host_array(global_value, dtype, global_shape).T).permute(reverse)

    def slab(destination):
        d0, d1 = partition_range(h_global, destination, world)
        return whole.narrow(axis, d0, d1 - d0)

    with _threads(copy_threads):
        # contiguous() returns a contiguous view itself (a 1-D array, a C-ordered one cut along its first axis)
        local = slab(0).clone(memory_format=torch.contiguous_format)
        for group in p2p_groups(list(range(1, world))):
            parts = [slab(destination).contiguous().to(device) for destination in group]
            run_p2p([dist.P2POp(dist.isend, part, destination) for part, destination in zip(parts, group)])
            del parts
    return local


def gather_slabs(local_value, global_shape, axis, device, dtype=np.float32, copy_threads=None):
    """Every rank's slab along `axis` assembled on rank 0 as an array of `global_shape` in Fortran order on the host
    (None on the other ranks).

    `local_value` is this rank's slab (any array convertible to `dtype`, shaped as partition_range gives; a wrong shape
    raises ValueError on that rank before it communicates). Rank 0
    receives the slabs through `device` in matched P2P batches (p2p_groups), releasing each slab's device buffer once it
    is placed; no device holds any of it after the call."""
    dtype, torch_dtype = _dtypes(dtype)
    rank = dist.get_rank()
    world = dist.get_world_size()
    h_global = global_shape[axis]
    h0, h1 = partition_range(h_global, rank, world)
    local_shape = list(global_shape)
    local_shape[axis] = h1 - h0
    local_value = _host_array(local_value, dtype, local_shape)
    if rank != 0:
        local = torch.from_numpy(np.ascontiguousarray(local_value)).to(device)
        run_p2p([dist.P2POp(dist.isend, local, 0)])
        return None
    reverse = tuple(reversed(range(len(global_shape))))
    buffer = np.empty(tuple(reversed(global_shape)), dtype=dtype)      # C order of the transpose: Fortran order
    whole = torch.from_numpy(buffer).permute(reverse)

    def place(source, part):
        h0, h1 = partition_range(h_global, source, world)
        whole.narrow(axis, h0, h1 - h0).copy_(part)

    with _threads(copy_threads):
        place(0, torch.from_numpy(local_value))
        for group in p2p_groups(list(range(1, world))):
            parts = []
            for source in group:
                h0, h1 = partition_range(h_global, source, world)
                local_shape = list(global_shape)
                local_shape[axis] = h1 - h0
                parts.append(torch.empty(tuple(local_shape), dtype=torch_dtype, device=device))
            run_p2p([dist.P2POp(dist.irecv, part, source) for part, source in zip(parts, group)])
            parts.reverse()                     # each slab's device buffer is released once it is placed
            for source in group:
                place(source, parts.pop().cpu())
    return buffer.T
